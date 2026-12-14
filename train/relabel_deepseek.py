"""Re-extract unverified repair order drafts with DeepSeek (`deepseek-chat`) and
cross-check against existing Qwen3-VL-4B vision labels under the 9-field schema.

Never touches records where `verified == True`, and never prints API keys.
"""
from __future__ import annotations

import argparse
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
from schema import compact_to_full, full_to_compact, norm_plate

DEEPSEEK_PROMPT = """你是车辆维修结算单精准数据抽取专家。请根据输入的OCR排版文本（每行以行号开头，空格表示表格列对齐），严格按以下JSON格式返回结果（只输出JSON，不要Markdown代码块）。

输出JSON结构（缺失字段省略或填null，严禁编造）：
{
  "plate": "车牌号，如 沪FP9109、京AH741挂",
  "shop": "维修企业/承修方/修理厂名称（注意不要错填成托修方/客户名称）",
  "d_in": "进厂日期 YYYY-MM-DD（兼容：进厂日期/进厂时间/报修时间/接车日期/送修日期/开单日期/维修日期/日期）",
  "d_out": "出厂日期 YYYY-MM-DD（兼容：出厂日期/出厂时间/完工时间/完工日期/交车日期/提车日期/结算日期）",
  "rtype": "维修类型：含保养/机油/滤清/换油/打黄油填'保养'，否则填'维修'",
  "km": 进厂维修里程整数或null,
  "f_lab": 工时费合计数字或null,
  "f_prt": 配件费/材料费合计数字或null,
  "f_tot": 总维修费/合计金额/应付合计数字或null,
  "lab": [
    {"n": "纯工时项目名称", "q": 工时数量或null, "p": 工时单价或null, "a": 工时金额}
  ],
  "prt": [
    {"n": "纯配件名称", "u": "单位或null", "q": 数量或null, "p": 单价或null, "a": 配件金额}
  ],
  "invalid": false
}

重要规则：
1. 若单据只有1个日期，d_in 与 d_out 填同一天。
2. 忽略车型、单号、车架号VIN、发动机号、底盘号、客户/送修单位、送修人、电话、制单人、服务顾问、结算方式。
3. 明细名称 n 只保留干净的项目/配件名，绝不把后面的数字、单位、班组、客账等拼进 n 里；表格列序中注意「单价」可能在「数量」前，不要把单价和数量填反。
4. 若单据存在折扣、优惠、折后金额或「实收金额」列：
   - 明细单价 p 一律填原价（折扣前单价）；
   - 明细金额 a 一律填折后实收金额（有「实收金额/折后金额/实付金额」列时取该列，不取折前「总金额」）；
   - 工时费合计 f_lab 和材料费合计 f_prt 一律填折后实收合计（例如底部印着原价工时费合计120、材料费合计168、优惠合计23.04、总计264.96，而工时实收合计110.40、配件实收合计154.56，则必须填 f_lab=110.40, f_prt=154.56, f_tot=264.96）；
   - 维修总金额 f_tot 填折后实收/实付总金额，严格满足 sum(lab.a)=f_lab、sum(prt.a)=f_prt、f_lab+f_prt=f_tot。
5. 其他费用/杂费归入材料费规则：本系统只有「工时费」和「材料/配件费」两类，没有单独的「其他费用」字段。若单据中存在非零的其他费用、外出服务费、施救/拖车费、外加工费、辅料费、配件管理费、过路费、检测/诊断费、油漆费、代办费、税金等独立费用项：
   - 请将其明细行全部并入 prt（配件明细，例如【其他费用】1 外出服务费用 280.00 写入 prt 为 {"n": "外出服务费用", "q": 1, "p": 280.0, "a": 280.0}；若单据只有汇总栏写了如 其他费用: 50.00 无子表，则在 prt 中补一条 {"n": "其他费用", "q": 1, "p": 50.0, "a": 50.0}）；
   - 并将对应金额一并加进 f_prt（材料费合计），确保 sum(prt.a) = f_prt 且 f_lab + f_prt = f_tot；
   - 注意：金额为 0 或 0.00 的其他费用不要写入 prt。
6. 无折扣时每行满足 q * p = a；若原图单表合并（用「材料费」/「人工费」区分），按类分流进 prt / lab；双栏并排表（同一行左右各一条明细）务必全部拆出。
7. 修正明显OCR错别字（如"更视"->"更换"、"救授/数播"->"救援"、"涂车"->"刹车"、"调整臀"->"调整臂"、"进广"->"进厂"、"结量"->"结算"）；遇到数字粘连（如"1150.00"实为数量1+单价150.00）或印章干扰字符，结合算术还原。若原文非维修单或完全无法辨认，设 "invalid": true。"""


def load_api_key() -> str:
    if os.environ.get("DEEPSEEK_API_KEY", "").strip():
        return os.environ["DEEPSEEK_API_KEY"].strip()
    for fname in ("2.env", ".env", "1.env"):
        p = ROOT / fname
        if not p.is_file():
            continue
        for raw in p.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                if k.strip() == "DEEPSEEK_API_KEY" and v.strip():
                    return v.strip().strip('"').strip("'")
            elif line.startswith("sk-"):
                return line
    raise RuntimeError("未找到 DEEPSEEK_API_KEY（请检查 2.env / .env / 1.env）")


def detect_proxies() -> dict[str, str] | None:
    for env_key in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy", "WSS_PROXY", "WS_PROXY"):
        val = os.environ.get(env_key, "").strip()
        if val.startswith("http"):
            return {"http": val, "https": val}
    return None


def preflight_check(api_key: str) -> dict[str, str] | None:
    candidates: list[dict[str, str] | None] = []
    det = detect_proxies()
    if det is not None:
        candidates.append(det)
    candidates.append(None)

    last_exc: Exception | None = None
    for proxies in candidates:
        try:
            r = requests.get(
                "https://api.deepseek.com/models",
                headers={"Authorization": f"Bearer {api_key}", "Connection": "close"},
                proxies=proxies,
                timeout=15,
            )
        except Exception as exc:
            last_exc = exc
            continue
        if r.status_code in (401, 402, 403):
            raise PermissionError(
                f"DeepSeek API Key 被拒绝或余额不足 (HTTP {r.status_code})，请检查 2.env 中的 Key。"
            )
        r.raise_for_status()
        return proxies
    raise RuntimeError(f"无法连接 DeepSeek API: {last_exc}") from last_exc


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


def _call_deepseek(
    messages: list[dict[str, Any]],
    api_key: str,
    proxies: dict[str, str] | None,
    token_acc: dict[str, int],
    lock: threading.Lock,
) -> tuple[str, dict[str, Any]]:
    last_exc = None
    for attempt in range(4):
        try:
            resp = requests.post(
                "https://api.deepseek.com/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "Connection": "close",
                },
                json={
                    "model": "deepseek-chat",
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": 2048,
                    "response_format": {"type": "json_object"},
                },
                proxies=proxies,
                timeout=60,
            )
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            with lock:
                token_acc["prompt"] += int(usage.get("prompt_tokens") or 0)
                token_acc["completion"] += int(usage.get("completion_tokens") or 0)
            content = data["choices"][0]["message"]["content"]
            return content, json.loads(content)
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"DeepSeek API failed: {last_exc}")


def _same_num(a: Any, b: Any, tol: float = 0.05) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= tol


def _extract_one(
    p: Path,
    api_key: str,
    proxies: dict[str, str] | None,
    token_acc: dict[str, int],
    lock: threading.Lock,
) -> tuple[str, str]:
    rec = json.loads(p.read_text(encoding="utf-8"))
    if rec.get("verified"):
        return p.name, "verified"

    layout_text = rec.get("layout_text") or ""
    if not layout_text.strip():
        rec["qa_tier"] = "need_review"
        p.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        return p.name, "need_review"

    # Snapshot previous qwen4-max label under the 9-field schema (keep vlm_backup untouched)
    prev_source = rec.get("qwen4_backup") or rec.get("label") or {}
    prev_compact = full_to_compact(prev_source)
    prev_norm = compact_to_full(prev_compact, raw_ocr_text=layout_text)
    if "qwen4_backup" not in rec:
        rec["qwen4_backup"] = _clean_label(prev_norm)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": DEEPSEEK_PROMPT},
        {"role": "user", "content": layout_text},
    ]
    raw1, ds_comp1 = _call_deepseek(messages, api_key, proxies, token_acc, lock)
    is_invalid = bool(ds_comp1.get("invalid"))
    ds_best = compact_to_full(ds_comp1, raw_ocr_text=layout_text)

    if (not is_invalid) and (not ds_best["checks"]["ok"]) and ds_best["checks"]["warnings"]:
        warn_text = "\n".join(f"- {w}" for w in ds_best["checks"]["warnings"])
        retry_msgs = messages + [
            {"role": "assistant", "content": raw1},
            {
                "role": "user",
                "content": (
                    "上述抽取结果存在以下算术或核对问题，请重新检查OCR排版文本"
                    "（是否漏行、串列、把双栏漏了一边；若 f_lab + f_prt != f_tot，检查是否存在非零的其他费用/外加工费/辅料费/外出服务费应并入 prt 与 f_prt；若存在折扣/「实收金额」注意：单价=原价，金额与合计=折后实收金额），输出修正后的完整JSON：\n"
                    + warn_text
                ),
            },
        ]
        try:
            _raw2, ds_comp2 = _call_deepseek(retry_msgs, api_key, proxies, token_acc, lock)
            cand2 = compact_to_full(ds_comp2, raw_ocr_text=layout_text)
            if cand2["checks"]["ok"] or len(cand2["checks"]["warnings"]) < len(ds_best["checks"]["warnings"]):
                ds_best = cand2
                is_invalid = bool(ds_comp2.get("invalid"))
        except Exception:
            pass

    ds_ok = (not is_invalid) and ds_best["checks"]["ok"] and _has_required(ds_best)
    prev_ok = prev_norm["checks"]["ok"] and _has_required(prev_norm)

    ds_f = {k: v["value"] for k, v in ds_best["fields"].items()}
    prev_f = {k: v["value"] for k, v in prev_norm["fields"].items()}

    if ds_ok:
        chosen = ds_best
        if not ds_f.get("维修企业") and prev_f.get("维修企业"):
            chosen["fields"]["维修企业"] = prev_norm["fields"]["维修企业"]
        if ds_f.get("行驶里程") is None and prev_f.get("行驶里程") is not None:
            chosen["fields"]["行驶里程"] = prev_norm["fields"]["行驶里程"]
        if prev_ok:
            same_plate = norm_plate(ds_f.get("车牌号")) == norm_plate(prev_f.get("车牌号"))
            t1, t2 = ds_f.get("维修总金额"), prev_f.get("维修总金额")
            same_tot = (t1 is not None and t2 is not None and abs(float(t1) - float(t2)) <= 0.05)
            same_lab_tot = _same_num(ds_f.get("工时费合计"), prev_f.get("工时费合计"))
            same_prt_tot = _same_num(ds_f.get("材料费合计"), prev_f.get("材料费合计"))
            same_cnt = (len(ds_best["labor"]) == len(prev_norm["labor"]) and len(ds_best["parts"]) == len(prev_norm["parts"]))
            tier = "auto_high" if (same_plate and same_tot and same_lab_tot and same_prt_tot and same_cnt) else "deepseek_ok"
        else:
            tier = "deepseek_ok"
    else:
        tier = "need_review"
        has_ds_items = bool(ds_best["labor"] or ds_best["parts"])
        has_prev_items = bool(prev_norm["labor"] or prev_norm["parts"])
        prev_has_discount_mismatch = any("不一致" in w for w in prev_norm["checks"]["warnings"])
        if is_invalid and not has_prev_items:
            chosen = ds_best
        elif has_ds_items and (
            len(ds_best["checks"]["warnings"]) <= len(prev_norm["checks"]["warnings"])
            or prev_has_discount_mismatch
        ):
            chosen = ds_best
        elif has_prev_items:
            chosen = prev_norm
        else:
            chosen = ds_best

    rec["label"] = _clean_label(chosen)
    rec["checks"] = chosen["checks"]
    rec["deepseek_checks"] = ds_best["checks"]
    rec["qa_tier"] = tier
    rec["draft_source"] = f"deepseek+{tier}"
    if is_invalid:
        rec["invalid_flag"] = True
    else:
        rec.pop("invalid_flag", None)

    p.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return p.name, tier


def process_dir(target_dir: Path, api_key: str, proxies: dict[str, str] | None, workers: int, dedup: bool) -> None:
    if dedup:
        deduplicate_labeled(target_dir, ROOT / "data" / "labeled_dups")

    files = sorted(target_dir.glob("*.json"))
    print(f"Processing {len(files)} JSON files in {target_dir} (workers={workers}) ...")
    token_acc = {"prompt": 0, "completion": 0}
    lock = threading.Lock()
    counts: Counter[str] = Counter()

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_extract_one, p, api_key, proxies, token_acc, lock): p for p in files}
        for idx, fut in enumerate(as_completed(futs), start=1):
            name, tier = fut.result()
            counts[tier] += 1
            if idx % 20 == 0 or idx == len(files):
                print(f"  [{idx}/{len(files)}] latest={name} -> {tier}")

    dt = time.time() - t0
    print(
        f"Done {target_dir.name} in {dt:.1f}s | counts={dict(counts)} | "
        f"tokens(prompt={token_acc['prompt']}, completion={token_acc['completion']})"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labeled-dir", default=str(ROOT / "data" / "labeled"))
    parser.add_argument("--hard-dir", default=str(ROOT / "data" / "labeled_hard"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--no-dedup", action="store_true")
    args = parser.parse_args()

    api_key = load_api_key()
    proxies = preflight_check(api_key)
    print(f"DeepSeek API pre-flight check OK (proxy={'yes' if proxies else 'direct'}).")

    process_dir(Path(args.labeled_dir), api_key, proxies, args.workers, dedup=not args.no_dedup)
    hard_p = Path(args.hard_dir)
    if hard_p.is_dir():
        process_dir(hard_p, api_key, proxies, args.workers, dedup=False)


if __name__ == "__main__":
    main()
