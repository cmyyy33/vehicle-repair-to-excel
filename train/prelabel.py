"""Batch OCR + auto-prelabeling + shop-grouped train/val/test splitter.

Usage:
  1) Prelabel all images in data/raw/ using upgraded PP-OCRv5 + optional teacher LLM/VLM:
     python train/prelabel.py run --raw-dir data/raw --out-dir data/labeled [--teacher-url http://127.0.0.1:8789] [--teacher-vision]

  2) Split verified labels by unseen repair shop & build augmented SFT dataset:
     python train/prelabel.py split --labeled-dir data/labeled --splits-dir data/splits --test-ratio 0.2
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.join(ROOT, "app"))

from augment import build_training_jsonl
from ocr_layout import prepare_vlm_jpeg, run_ocr_pipeline
from schema import COMPACT_JSON_SCHEMA, SYSTEM_PROMPT, compact_to_full, full_to_compact

IMG_EXTS = {".jpg", ".jpeg", ".png", ".jfif", ".bmp", ".webp"}

TEACHER_VISION_PROMPT = """你是车辆维修结算单精准录入专家。请仔细对照维修单原图，结合辅助OCR文本，提取精简JSON。
字段说明（不存在的字段填 null 或省略，严禁编造）：
- plate: 车牌号（如 沪FP9109、京AH741挂）
- vin: 17位车架号VIN
- model: 车辆型号/厂牌型号/品牌（如 东风、江淮货车JAC、DFH4180）
- eng: 发动机号
- km: 进厂/本次行驶里程（整数）
- ord: 维修单号/工单号/编号
- shop: 维修企业/承修方/修理厂名称（注意不要错看成客户或托修方）
- d_set: 结算日期 YYYY-MM-DD
- d_in: 进厂日期/报修时间 YYYY-MM-DD
- d_out: 出厂日期/完工时间 YYYY-MM-DD
- d_rep: 维修日期 YYYY-MM-DD（优先取结算日期，其次出厂日期、进厂日期或开单日期）
- f_lab: 工时费合计（纯数字）
- f_prt: 材料费/配件费合计（纯数字）
- f_tot: 维修总金额/合计金额/总计（纯数字）
- f_pay: 实付/实收金额（纯数字）
- f_dis: 优惠金额（纯数字）
- f_oth: 其他费用（纯数字）
- f_ext: 外加工费（纯数字）
- pay_m: 结算方式（如 授信、现金、挂账、月结）
- rtype: 维修类型（含保养/机油/滤清/换油/打黄油填"保养"，否则填"维修"）
- lab: 工时/维修项目明细数组，每项 {n:纯项目名称, q:工时数量或null, p:工时单价或null, a:金额}
- prt: 配件/材料/杂费明细数组，每项 {n:纯配件名称, u:单位或null, q:数量或null, p:单价或null, a:金额}
  示例：{"n":"刹车蹄总成","u":"套","q":3,"p":340,"a":1020}、{"n":"外出救援","q":4,"p":50,"a":200}

重要规则：
1. 必须以原图文字为准！辅助OCR文本常有错字（如把"汇滔"认成"汇超"、把"调整臂"认成"调整臀"、把"凸轮轴"认成"西轮轴"），请直接看原图纠正。
2. 车牌号若有"挂"字等后缀必须保留（如"京AH741挂"）。不要输出送修单位、送修人、联系电话、制单人、服务顾问。
3. 明细行只要原图上印有数量/工时、单价、单位，就必须填入 q、p、u，不要留空或省略；n 只保留纯名称，绝不把数字拼进 n 里。
4. 若同一行左右两栏并排写了两项明细（双栏表格），必须把左边和右边的所有项目全部逐条拆出来。
5. 若大表格用"材料费""人工费"合并单元格区分，注意归类：工时/人工费项目放 lab，配件/材料/油品/过路费放 prt。
6. 仔细核对原图所有基础字段（plate/shop/d_rep/km/model）和金额算术：数量 × 单价 = 金额，sum(lab.a) = f_lab，sum(prt.a) = f_prt，f_lab + f_prt + 其他 + 外加工 - 优惠 = f_tot。"""


def _call_teacher(messages: list[dict[str, Any]], teacher_url: str) -> tuple[str, dict[str, Any]]:
    import requests

    resp = requests.post(
        f"{teacher_url.rstrip('/')}/v1/chat/completions",
        json={
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 2048,
            "response_format": {"type": "json_object", "schema": COMPACT_JSON_SCHEMA},
        },
        timeout=180,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return content, json.loads(content)


def _teacher_extract(
    layout_text: str,
    image_bytes: bytes,
    teacher_url: str,
    vision: bool = False,
    rotated_deg: int = 0,
) -> dict[str, Any]:
    if vision:
        upright_jpg = prepare_vlm_jpeg(image_bytes, rotated_deg=rotated_deg, max_side=1568)
        b64 = base64.b64encode(upright_jpg).decode("ascii")
        user_content: Any = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            {"type": "text", "text": "辅助OCR排版文本如下（仅供参考，请以原图为准）：\n" + layout_text},
        ]
        sys_prompt = TEACHER_VISION_PROMPT
    else:
        user_content = layout_text
        sys_prompt = SYSTEM_PROMPT

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]
    raw_json, compact = _call_teacher(messages, teacher_url)
    best = compact_to_full(compact, raw_ocr_text=layout_text)

    # Self-correction retry once if arithmetic or required checks failed
    if not best["checks"]["ok"] and best["checks"]["warnings"]:
        warn_text = "\n".join(f"- {w}" for w in best["checks"]["warnings"])
        retry_msgs = messages + [
            {"role": "assistant", "content": raw_json},
            {
                "role": "user",
                "content": (
                    "上述抽取结果存在以下核对问题，请重新对照原图逐项检查"
                    "（是否漏行、串行、读错数字或把双栏看漏），并保留所有已识别的车辆/日期/修理厂等基础字段，输出修正后的完整JSON：\n"
                    + warn_text
                ),
            },
        ]
        try:
            _raw2, compact2 = _call_teacher(retry_msgs, teacher_url)
            cand2 = compact_to_full(compact2, raw_ocr_text=layout_text)
            if cand2["checks"]["ok"] or len(cand2["checks"]["warnings"]) < len(best["checks"]["warnings"]):
                best = cand2
        except Exception:
            pass

    return best


def _rule_extract(image_bytes: bytes) -> dict[str, Any]:
    from extract import extract_document

    res = extract_document(image_bytes)
    return {
        "fields": res["fields"],
        "labor": res["labor"],
        "parts": res["parts"],
        "checks": res["checks"],
    }


def _clean_label(order: dict[str, Any]) -> dict[str, Any]:
    """Strip confidence wrappers so human verification JSON is clean and readable."""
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


def cmd_run(args: argparse.Namespace) -> None:
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    print(f"Found {len(images)} images in {raw_dir}")

    ok_count = 0
    done_count = 0
    fallback_count = 0
    t_all = time.time()

    for idx, img_path in enumerate(images, start=1):
        out_path = out_dir / f"{img_path.stem}.json"
        if out_path.exists() and not args.overwrite:
            print(f"[{idx}/{len(images)}] skip existing {out_path.name}")
            continue
        t0 = time.time()
        img_bytes = img_path.read_bytes()
        ocr = run_ocr_pipeline(img_bytes, prefer_v5=not args.v4_only, model_dir=args.ocr_model_dir)
        try:
            if args.teacher_url:
                draft = _teacher_extract(
                    ocr["layout_text"],
                    img_bytes,
                    args.teacher_url,
                    vision=args.teacher_vision,
                    rotated_deg=ocr.get("rotated_deg", 0),
                )
                draft_src = "teacher_vision" if args.teacher_vision else "teacher_text"
            else:
                draft = _rule_extract(img_bytes)
                draft_src = "v1_rule"
        except Exception as exc:
            print(f"[{idx}/{len(images)}] {img_path.name} teacher failed ({exc}), falling back to v1_rule")
            draft = _rule_extract(img_bytes)
            draft_src = "v1_rule_fallback"
            fallback_count += 1

        clean = _clean_label(draft)
        record = {
            "image": img_path.name,
            "image_path": str(img_path.resolve()),
            "verified": False,
            "draft_source": draft_src,
            "ocr_backend": ocr["backend"],
            "rotated_deg": ocr.get("rotated_deg", 0),
            "skew_deg": ocr["skew_deg"],
            "layout_text": ocr["layout_text"],
            "label": clean,
            "checks": draft.get("checks") or {},
        }
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        dt = time.time() - t0
        done_count += 1
        is_ok = bool(record["checks"].get("ok"))
        if is_ok:
            ok_count += 1
        ok_tag = "OK" if is_ok else "CHECK"
        print(f"[{idx}/{len(images)}] {img_path.name} -> {out_path.name} ({draft_src}, {ok_tag}, {dt:.1f}s)")

    total_dt = time.time() - t_all
    if done_count:
        pct = 100.0 * ok_count / done_count
        print(
            f"Summary: processed={done_count}, checks_ok={ok_count}/{done_count} ({pct:.1f}%), "
            f"fallback={fallback_count}, total_time={total_dt:.1f}s, avg={total_dt / done_count:.2f}s/img"
        )


def _norm_shop(rec: dict[str, Any]) -> str:
    shop = (rec.get("label") or {}).get("fields", {}).get("维修企业") or ""
    shop = re.sub(r"[\s()（）]", "", str(shop))
    return shop or f"__unknown_{rec.get('image', '')}"


def cmd_split(args: argparse.Namespace) -> None:
    labeled_dir = Path(args.labeled_dir)
    splits_dir = Path(args.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for p in sorted(labeled_dir.glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if args.include_unverified or rec.get("verified"):
            rec["compact"] = full_to_compact(rec["label"])
            records.append(rec)

    if len(records) < 4:
        raise SystemExit(f"Not enough records ({len(records)}). Verify labels in {labeled_dir} first.")

    # Group by repair shop so test/val contain UNSEEN repair shops (true generalization test!)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[_norm_shop(rec)].append(rec)

    rng = random.Random(args.seed)
    shop_keys = list(groups.keys())
    rng.shuffle(shop_keys)

    target_test = max(1, int(round(len(records) * args.test_ratio)))
    target_val = max(1, int(round(len(records) * args.val_ratio)))

    test_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    train_recs: list[dict[str, Any]] = []

    for sk in shop_keys:
        bucket = groups[sk]
        if len(test_recs) < target_test:
            test_recs.extend(bucket)
        elif len(val_recs) < target_val:
            val_recs.extend(bucket)
        else:
            train_recs.extend(bucket)

    def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    write_jsonl(splits_dir / "train_raw.jsonl", train_recs)
    write_jsonl(splits_dir / "val.jsonl", val_recs)
    write_jsonl(splits_dir / "test.jsonl", test_recs)

    n_sft = build_training_jsonl(
        train_recs,
        str(splits_dir / "train_sft.jsonl"),
        real_repeats=args.real_repeats,
        perturb_per_real=args.perturb_per_real,
        synthetic_count=args.synthetic_count,
        seed=args.seed,
    )
    print(
        f"Split complete: total={len(records)} shops={len(shop_keys)} -> "
        f"train_raw={len(train_recs)}, val={len(val_recs)}, test={len(test_recs)}, "
        f"train_sft={n_sft}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run OCR + auto-prelabeling on raw images")
    p_run.add_argument("--raw-dir", default=os.path.join(ROOT, "data", "raw"))
    p_run.add_argument("--out-dir", default=os.path.join(ROOT, "data", "labeled"))
    p_run.add_argument("--teacher-url", default=None, help="Optional local llama-server URL (e.g. Qwen-VL)")
    p_run.add_argument("--teacher-vision", action="store_true", help="Send original image alongside OCR text")
    p_run.add_argument("--ocr-model-dir", default=os.path.join(ROOT, "models", "ocr"))
    p_run.add_argument("--v4-only", action="store_true")
    p_run.add_argument("--overwrite", action="store_true")

    p_sp = sub.add_parser("split", help="Group-split verified labels by shop and build augmented SFT data")
    p_sp.add_argument("--labeled-dir", default=os.path.join(ROOT, "data", "labeled"))
    p_sp.add_argument("--splits-dir", default=os.path.join(ROOT, "data", "splits"))
    p_sp.add_argument("--test-ratio", type=float, default=0.18)
    p_sp.add_argument("--val-ratio", type=float, default=0.12)
    p_sp.add_argument("--real-repeats", type=int, default=3)
    p_sp.add_argument("--perturb-per-real", type=int, default=5)
    p_sp.add_argument("--synthetic-count", type=int, default=1200)
    p_sp.add_argument("--include-unverified", action="store_true")
    p_sp.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    else:
        cmd_split(args)


if __name__ == "__main__":
    main()
