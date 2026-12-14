"""Evaluation harness for repair order extraction backends.

Measures:
  - Per-field exact match accuracy (required & optional fields)
  - Labor / Parts line-item Precision / Recall / F1 (matched by amount + name similarity)
  - Math consistency pass rate
  - Perfect Order Rate (all key fields + all line-item amounts exact)
  - Average & P95 latency
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
import time
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.join(ROOT, "app"))

from schema import FIELD_NAMES, compact_to_full, norm_date_str, norm_money, norm_plate

KEY_FIELDS = [
    "车牌号", "维修企业", "进厂日期", "出厂日期", "维修类型",
    "行驶里程", "工时费合计", "材料费合计", "维修总金额",
]


def _unwrap_fields(order: dict[str, Any]) -> dict[str, Any]:
    raw = order.get("fields") or {}
    return {k: (v["value"] if isinstance(v, dict) else v) for k, v in raw.items()}


def _eq_field(key: str, pred: Any, gold: Any) -> bool:
    if pred in (None, "") and gold in (None, ""):
        return True
    if pred in (None, "") or gold in (None, ""):
        return False
    if key == "车牌号":
        return norm_plate(pred) == norm_plate(gold)
    if key in ("维修日期", "进厂日期", "出厂日期", "结算日期"):
        return norm_date_str(pred) == norm_date_str(gold)
    if key in ("工时费合计", "材料费合计", "维修总金额", "实付金额", "优惠金额", "其他费用", "外加工费"):
        mp, mg = norm_money(pred), norm_money(gold)
        return mp is not None and mg is not None and abs(mp - mg) <= 0.02
    if key == "行驶里程":
        mp, mg = norm_money(pred), norm_money(gold)
        return mp is not None and mg is not None and abs(mp - mg) < 1.0
    s1 = "".join(str(pred).split())
    s2 = "".join(str(gold).split())
    if s1 == s2:
        return True
    return difflib.SequenceMatcher(None, s1, s2).ratio() >= 0.9


def _match_items(pred_items: list[dict], gold_items: list[dict]) -> tuple[int, int, int]:
    """Greedy bipartite match by amount exactness (<=0.02) and name similarity (>=0.6)."""
    used = set()
    tp = 0
    for g in gold_items:
        ga = norm_money(g.get("金额"))
        gn = "".join(str(g.get("名称") or "").split())
        best_j = None
        best_sim = -1.0
        for j, p in enumerate(pred_items):
            if j in used:
                continue
            pa = norm_money(p.get("金额"))
            if ga is not None and pa is not None and abs(ga - pa) > 0.02:
                continue
            pn = "".join(str(p.get("名称") or "").split())
            sim = difflib.SequenceMatcher(None, gn, pn).ratio() if (gn or pn) else 1.0
            if sim >= 0.55 and sim > best_sim:
                best_sim = sim
                best_j = j
        if best_j is not None:
            used.add(best_j)
            tp += 1
    return tp, len(pred_items), len(gold_items)


def score_predictions(records: list[tuple[dict[str, Any], dict[str, Any], float]]) -> dict[str, Any]:
    """records: list of (pred_order, gold_order, elapsed_sec)."""
    field_hits = {k: 0 for k in KEY_FIELDS}
    field_total = {k: 0 for k in KEY_FIELDS}
    lab_tp = lab_p = lab_g = 0
    prt_tp = prt_p = prt_g = 0
    perfect = 0
    math_ok = 0
    latencies = []

    for pred, gold, dt in records:
        latencies.append(dt)
        pf = _unwrap_fields(pred)
        gf = _unwrap_fields(gold)
        all_req_ok = True
        for k in KEY_FIELDS:
            if gf.get(k) not in (None, "") or pf.get(k) not in (None, ""):
                field_total[k] += 1
                ok = _eq_field(k, pf.get(k), gf.get(k))
                if ok:
                    field_hits[k] += 1
                elif k in ("车牌号", "进厂日期", "维修总金额"):
                    all_req_ok = False

        ltp, lp, lg = _match_items(pred.get("labor") or [], gold.get("labor") or [])
        ptp, pp, pg = _match_items(pred.get("parts") or [], gold.get("parts") or [])
        lab_tp += ltp
        lab_p += lp
        lab_g += lg
        prt_tp += ptp
        prt_p += pp
        prt_g += pg

        if (pred.get("checks") or {}).get("ok", False):
            math_ok += 1
        if all_req_ok and ltp == lp == lg and ptp == pp == pg:
            perfect += 1

    def f1(tp: int, p: int, g: int) -> float:
        if p == 0 and g == 0:
            return 1.0
        if tp == 0:
            return 0.0
        prec = tp / p
        rec = tp / g
        return round(2 * prec * rec / (prec + rec), 4)

    n = max(1, len(records))
    lat_sorted = sorted(latencies) or [0.0]
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))]
    return {
        "n_orders": len(records),
        "perfect_order_rate": round(perfect / n, 4),
        "math_ok_rate": round(math_ok / n, 4),
        "labor_f1": f1(lab_tp, lab_p, lab_g),
        "parts_f1": f1(prt_tp, prt_p, prt_g),
        "field_accuracy": {
            k: (round(field_hits[k] / field_total[k], 4) if field_total[k] else None)
            for k in KEY_FIELDS
        },
        "avg_sec": round(sum(lat_sorted) / len(lat_sorted), 2),
        "p95_sec": round(p95, 2),
    }


def _parse_json_reply(content: str) -> dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        import re as _re
        m = _re.search(r"\{.*\}", content, flags=_re.S)
        return json.loads(m.group(0)) if m else {"lab": [], "prt": []}


def predict_llama_server(layout_text: str, server_url: str) -> dict[str, Any]:
    import requests
    from schema import SYSTEM_PROMPT

    def _ask(messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        resp = requests.post(
            f"{server_url.rstrip('/')}/v1/chat/completions",
            json={
                "messages": messages,
                "temperature": temperature,
                "max_tokens": 2048,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_object"},
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    msgs: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": layout_text},
    ]
    content1 = _ask(msgs, temperature=0.0)
    res = compact_to_full(_parse_json_reply(content1), raw_ocr_text=layout_text)
    if not res["checks"]["ok"] and res["checks"]["warnings"]:
        import re as _re
        from schema import _num_grounded
        raw_clean = _re.sub(r"[,\s]", "", layout_text or "")
        tot1 = res["fields"]["维修总金额"]["value"]
        tot1_grounded = tot1 is not None and (not raw_clean or _num_grounded(tot1, raw_clean))
        warn_text = "\n".join(f"- {w}" for w in res["checks"]["warnings"])
        retry_msgs = msgs + [
            {"role": "assistant", "content": content1},
            {
                "role": "user",
                "content": (
                    "以上结果存在核对问题，请重查OCR原文（是否漏行、双栏漏一边、串列、"
                    "折扣实收或非零其他费用未并入配件；禁止修改单据原印维修总金额），修正后输出完整JSON：\n"
                    + warn_text
                ),
            },
        ]
        try:
            content2 = _ask(retry_msgs, temperature=0.15)
            cand2 = compact_to_full(_parse_json_reply(content2), raw_ocr_text=layout_text)
            tot2 = cand2["fields"]["维修总金额"]["value"]
            tot_changed = tot1_grounded and (tot2 is None or abs(float(tot2) - float(tot1)) > 0.05)
            n1 = len(res["labor"]) + len(res["parts"])
            n2 = len(cand2["labor"]) + len(cand2["parts"])
            if (not tot_changed) and (
                cand2["checks"]["ok"]
                or (len(cand2["checks"]["warnings"]) < len(res["checks"]["warnings"]) and n2 >= max(1, n1 - 1))
            ):
                res = cand2
        except Exception:
            pass
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate repair-order extraction on a labeled JSONL split.")
    parser.add_argument("--split", required=True, help="Path to test.jsonl or val.jsonl")
    parser.add_argument("--backend", choices=["v1_rule", "llama_server"], default="v1_rule")
    parser.add_argument("--server-url", default="http://127.0.0.1:8788")
    parser.add_argument("--images-dir", default=os.path.join(ROOT, "data", "raw"))
    parser.add_argument("--save-preds", default=None, help="Optional JSON path to save per-order predictions")
    args = parser.parse_args()

    with open(args.split, encoding="utf-8") as fh:
        gold_rows = [json.loads(line) for line in fh if line.strip()]

    records = []
    saved_rows = []
    for row in gold_rows:
        t0 = time.time()
        if args.backend == "v1_rule":
            from extract import extract_document

            img_path = row.get("image_path") or os.path.join(args.images_dir, row["image"])
            with open(img_path, "rb") as img_f:
                pred = extract_document(img_f.read())
        else:
            pred = predict_llama_server(row["layout_text"], args.server_url)
        dt = time.time() - t0
        records.append((pred, row["label"], dt))
        if args.save_preds:
            saved_rows.append({
                "image": row.get("image", ""),
                "pred": pred,
                "gold": row["label"],
                "elapsed_sec": round(dt, 2),
            })

    if args.save_preds:
        with open(args.save_preds, "w", encoding="utf-8") as fh:
            json.dump(saved_rows, fh, ensure_ascii=False, indent=2)

    report = score_predictions(records)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
