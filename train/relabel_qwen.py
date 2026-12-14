"""Re-label unverified repair orders using DashScope multimodal `qwen4-max`
directly from upright original photos + PP-OCRv5 layout text under the 9-field schema.

Never touches records where `verified == True`, and never prints API keys.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from ocr_layout import prepare_vlm_jpeg
from schema import COMPACT_JSON_SCHEMA, compact_to_full, full_to_compact, norm_plate

DASHSCOPE_SCHEMA = json.loads(json.dumps(COMPACT_JSON_SCHEMA))
DASHSCOPE_SCHEMA["properties"]["invalid"] = {"type": "boolean"}

DASHSCOPE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"

QWEN_VISION_PROMPT = """你是车辆维修结算单精准录入专家。请直接对照维修单原图（辅助OCR文本仅作参考），提取严格符合以下结构的精简JSON（只返回JSON对象）：

{
  "plate": "车牌号，保留挂/学/警等后缀（如 沪FP9109、京AH741挂）",
  "shop": "维修企业/承修方/修理厂名称（注意不要错看成托修方/客户单位）",
  "d_in": "进厂日期 YYYY-MM-DD（兼容：进厂日期/进厂时间/报修时间/接车日期/送修日期/开单日期/维修日期/日期）",
  "d_out": "出厂日期 YYYY-MM-DD（兼容：出厂日期/出厂时间/完工时间/完工日期/交车日期/提车日期/结算日期）",
  "rtype": "维修类型：含保养/机油/滤清/换油/打黄油填'保养'，否则填'维修'",
  "km": 进厂维修里程整数或null,
  "f_lab": 工时费合计纯数字或null,
  "f_prt": 配件费/材料费合计纯数字或null,
  "f_tot": 总维修费/合计金额/应付合计纯数字或null,
  "lab": [
    {"n": "纯工时项目名称", "q": 工时数量或null, "p": 工时单价或null, "a": 工时金额}
  ],
  "prt": [
    {"n": "纯配件名称", "u": "单位或null", "q": 数量或null, "p": 单价或null, "a": 配件金额}
  ],
  "invalid": false
}

重要规则：
1. 以原图清晰文字为准，修正辅助OCR错别字（如"汇超"实为"汇滔"、"调整臀"实为"调整臂"、"西轮轴"看原图修正）。
2. 若单据只有1个日期，d_in 与 d_out 填同一天。
3. 忽略车型、单号、车架号VIN、发动机号、底盘号、客户/送修单位、送修人、电话、制单人、服务顾问、结算方式。
4. 明细项只要原图表格里有数量/工时(q)、单价(p)、单位(u)，就必须填入；n 只写干净的项目或配件名，不要把数字、单位、班组、客账等拼进 n 里。
5. 若遇到左右双栏并排表，务必把左右两栏的所有行全部拆出来；若大表用合并单元格写"材料费"/"人工费"，注意区分放进 prt 还是 lab。
6. 仔细核对算术：数量 × 单价 = 金额，sum(lab.a) = f_lab，sum(prt.a) = f_prt，f_lab + f_prt = f_tot；若图片根本不是维修单或糊到完全无法辨认，设 "invalid": true。"""


def load_api_key() -> str:
    if os.environ.get("DASHSCOPE_API_KEY", "").strip():
        return os.environ["DASHSCOPE_API_KEY"].strip()
    for fname in (".env", "1.env"):
        p = ROOT / fname
        if not p.is_file():
            continue
        for raw in p.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                if k.strip() == "DASHSCOPE_API_KEY" and v.strip():
                    return v.strip().strip('"').strip("'")
            elif line.startswith("sk-"):
                return line
    raise RuntimeError("未找到 DASHSCOPE_API_KEY（请检查 .env 或 1.env）")


def detect_proxies() -> dict[str, str] | None:
    for env_key in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy", "WSS_PROXY", "WS_PROXY"):
        val = os.environ.get(env_key, "").strip()
        if val.startswith("http"):
            return {"http": val, "https": val}
    return None


def deduplicate_labeled(labeled_dir: Path, dup_dir: Path) -> int:
    moved = 0
    dup_re = re.compile(r"^(.+)\s+\(\d+\)\.json$")
    for p in sorted(labeled_dir.glob("*.json")):
        m = dup_re.match(p.name)
        if not m:
            continue
        base_file = labeled_dir / f"{m.group(1)}.json"
        if not base_file.is_file():
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("verified"):
            continue
        dup_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(dup_dir / p.name))
        moved += 1
        print(f"Moved duplicate: {p.name} -> {dup_dir.name}/")
    return moved


def _clean_label(order: dict[str, Any]) -> dict[str, Any]:
    fields = {}
    for k, v in (order.get("fields") or {}).items():
        val = v["value"] if isinstance(v, dict) else v
        if val not in (None, ""):
            fields[k] = val
    labor = []
    for it in order.get("labor") or []:
        row = {k: it.get(k) for k in ("名称", "工时数量", "工时单价", "金额") if it.get(k) not in (None, "")}
        if row:
            labor.append(row)
    parts = []
    for it in order.get("parts") or []:
        row = {k: it.get(k) for k in ("名称", "单位", "数量", "单价", "金额") if it.get(k) not in (None, "")}
        if row:
            parts.append(row)
    return {"fields": fields, "labor": labor, "parts": parts}


def _has_required(order: dict[str, Any]) -> bool:
    f = {k: (v["value"] if isinstance(v, dict) else v) for k, v in (order.get("fields") or {}).items()}
    has_items = bool(order.get("labor") or order.get("parts"))
    return bool(f.get("车牌号") and f.get("进厂日期") and f.get("维修总金额") is not None and has_items)


class ListResponseError(ValueError):
    pass


def _call_qwen(
    messages: list[dict[str, Any]],
    api_key: str,
    model: str,
    proxies: dict[str, str] | None,
    token_acc: dict[str, int],
    lock: threading.Lock,
) -> tuple[str, dict[str, Any]]:
    last_exc = None
    for attempt in range(6):
        try:
            resp = requests.post(
                DASHSCOPE_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "Connection": "close",
                },
                json={
                    "model": model,
                    "messages": messages,
                    "enable_thinking": False,
                    "temperature": 0.0,
                    "max_tokens": 2048,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "repair_order", "schema": DASHSCOPE_SCHEMA},
                    },
                },
                proxies=proxies,
                timeout=90,
            )
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(2.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            with lock:
                token_acc["prompt"] += int(usage.get("prompt_tokens") or 0)
                token_acc["completion"] += int(usage.get("completion_tokens") or 0)
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            if isinstance(parsed, list):
                if len(parsed) == 1 and isinstance(parsed[0], dict):
                    parsed = parsed[0]
                else:
                    raise ListResponseError(f"Expected JSON object, got list of len {len(parsed)}")
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
            if (not parsed.get("invalid")) and (
                not parsed.get("lab") and not parsed.get("prt") and not parsed.get("plate") and parsed.get("f_tot") is None
            ):
                raise ValueError("Empty JSON extraction returned by model")
            return content, parsed
        except ListResponseError:
            raise
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"DashScope API failed: {last_exc}")


def _extract_one(
    p: Path,
    api_key: str,
    model: str,
    proxies: dict[str, str] | None,
    token_acc: dict[str, int],
    lock: threading.Lock,
    skip_qwen_ok: bool = False,
    skip_qwen_done: bool = False,
) -> tuple[str, str]:
    rec = json.loads(p.read_text(encoding="utf-8"))
    if rec.get("verified"):
        return p.name, "verified"
    if skip_qwen_done and str(rec.get("draft_source", "")).startswith(model + "+"):
        return p.name, f"skipped_{rec.get('qa_tier', 'done')}"
    if skip_qwen_ok and rec.get("qa_tier") in ("auto_high", "qwen4_ok") and str(rec.get("draft_source", "")).startswith(model):
        return p.name, f"skipped_{rec['qa_tier']}"

    layout_text = rec.get("layout_text") or ""
    img_path = Path(rec["image_path"])
    img_bytes = img_path.read_bytes()
    upright_jpg = prepare_vlm_jpeg(img_bytes, rotated_deg=int(rec.get("rotated_deg") or 0), max_side=1280)
    b64 = base64.b64encode(upright_jpg).decode("ascii")

    # Normalize existing local 4B VLM draft under the new 9-field schema
    vlm_source = rec.get("vlm_backup") or rec.get("label") or {}
    vlm_compact = full_to_compact(vlm_source)
    vlm_norm = compact_to_full(vlm_compact, raw_ocr_text=layout_text)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": QWEN_VISION_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": "请只输出一个以 { 开头的JSON对象。辅助OCR排版文本（仅供参考，请以原图为准）：\n" + layout_text},
            ],
        },
    ]

    try:
        raw1, q_comp1 = _call_qwen(messages, api_key, model, proxies, token_acc, lock)
    except ListResponseError:
        fix_msgs = messages + [{"role": "user", "content": "不要返回JSON数组 [...]！请严格返回单个JSON对象 {...}，包含 plate/shop/d_in/d_out/rtype/km/f_lab/f_prt/f_tot/lab/prt 字段。"}]
        raw1, q_comp1 = _call_qwen(fix_msgs, api_key, model, proxies, token_acc, lock)
    is_invalid = bool(q_comp1.get("invalid"))
    q_best = compact_to_full(q_comp1, raw_ocr_text=layout_text)

    # Self-correction retry once if checks failed or required fields are incomplete
    if (not is_invalid) and (not q_best["checks"]["ok"] or not _has_required(q_best)):
        warns = list(q_best["checks"]["warnings"])
        qf0 = {k: v["value"] for k, v in q_best["fields"].items()}
        if not qf0.get("车牌号"):
            warns.append("未提取到车牌号，请再仔细看原图核对")
        if not qf0.get("进厂日期"):
            warns.append("未提取到日期，请再仔细看原图核对")
        if warns:
            retry_msgs = messages + [
                {"role": "assistant", "content": raw1},
                {
                    "role": "user",
                    "content": (
                        "上述结果存在以下核对问题，请重新看原图仔细核对"
                        "（是否漏行、漏栏、看错数字或漏了手写字），输出修正后的完整JSON：\n"
                        + "\n".join(f"- {w}" for w in warns)
                    ),
                },
            ]
            try:
                _raw2, q_comp2 = _call_qwen(retry_msgs, api_key, model, proxies, token_acc, lock)
                cand2 = compact_to_full(q_comp2, raw_ocr_text=layout_text)
                if cand2["checks"]["ok"] and _has_required(cand2):
                    q_best = cand2
                    is_invalid = bool(q_comp2.get("invalid"))
                elif len(cand2["checks"]["warnings"]) < len(q_best["checks"]["warnings"]):
                    q_best = cand2
                    is_invalid = bool(q_comp2.get("invalid"))
            except Exception:
                pass

    q_ok = (not is_invalid) and q_best["checks"]["ok"] and _has_required(q_best)
    vlm_ok = vlm_norm["checks"]["ok"] and _has_required(vlm_norm)

    qf = {k: v["value"] for k, v in q_best["fields"].items()}
    vf = {k: v["value"] for k, v in vlm_norm["fields"].items()}

    if q_ok and vlm_ok:
        same_plate = norm_plate(qf.get("车牌号")) == norm_plate(vf.get("车牌号"))
        t1, t2 = qf.get("维修总金额"), vf.get("维修总金额")
        same_tot = (t1 is not None and t2 is not None and abs(float(t1) - float(t2)) <= 0.05)
        same_cnt = (len(q_best["labor"]) == len(vlm_norm["labor"]) and len(q_best["parts"]) == len(vlm_norm["parts"]))
        tier = "auto_high" if (same_plate and same_tot and same_cnt) else "qwen4_ok"
    elif q_ok:
        tier = "qwen4_ok"
    else:
        tier = "need_review"

    rec["vlm_backup"] = _clean_label(vlm_norm)
    rec["label"] = _clean_label(q_best)
    rec["checks"] = q_best["checks"]
    rec["qa_tier"] = tier
    rec["draft_source"] = f"{model}+{tier}"
    if is_invalid:
        rec["invalid_flag"] = True
    else:
        rec.pop("invalid_flag", None)

    p.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return p.name, tier


def process_dir(
    target_dir: Path,
    api_key: str,
    model: str,
    proxies: dict[str, str] | None,
    workers: int,
    dedup: bool,
    skip_qwen_ok: bool = False,
    skip_qwen_done: bool = False,
) -> None:
    if dedup:
        deduplicate_labeled(target_dir, ROOT / "data" / "labeled_dups")

    files = sorted(target_dir.glob("*.json"))
    print(f"Processing {len(files)} JSON files in {target_dir} with {model} (workers={workers}) ...")
    token_acc = {"prompt": 0, "completion": 0}
    lock = threading.Lock()
    counts: Counter[str] = Counter()

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_extract_one, p, api_key, model, proxies, token_acc, lock, skip_qwen_ok, skip_qwen_done): p for p in files}
        for idx, fut in enumerate(as_completed(futs), start=1):
            p = futs[fut]
            try:
                name, tier = fut.result()
            except Exception as exc:
                name, tier = p.name, "error"
                print(f"  [ERR] {name}: {exc}")
            counts[tier] += 1
            if idx % 15 == 0 or idx == len(files) or len(files) <= 10:
                print(f"  [{idx}/{len(files)}] {name} -> {tier}")

    dt = time.time() - t0
    print(
        f"Done {target_dir.name} in {dt:.1f}s | counts={dict(counts)} | "
        f"tokens(prompt={token_acc['prompt']}, completion={token_acc['completion']})"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labeled-dir", default=str(ROOT / "data" / "labeled"))
    parser.add_argument("--model", default="qwen4-max")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--skip-qwen-ok", action="store_true")
    parser.add_argument("--skip-qwen-done", action="store_true")
    args = parser.parse_args()

    api_key = load_api_key()
    proxies = detect_proxies()
    print(f"Loaded DASHSCOPE_API_KEY | model={args.model} | proxy={'yes' if proxies else 'direct'}")

    process_dir(
        Path(args.labeled_dir), api_key, args.model, proxies, args.workers,
        dedup=not args.no_dedup, skip_qwen_ok=args.skip_qwen_ok, skip_qwen_done=args.skip_qwen_done,
    )


if __name__ == "__main__":
    main()
