"""Unified schema, compact LLM wire format, and rule validation for repair orders.

Shared between training/evaluation scripts (`train/`) and the production server (`app/`)
so that training targets and runtime inference stay 100% identical.
"""
from __future__ import annotations

import json
import re
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

# Exact 9 order-level fields matching the 18-column SRM export (plus lab & prt rows)
FIELD_NAMES: list[str] = [
    "车牌号", "维修企业", "进厂日期", "出厂日期", "维修类型",
    "行驶里程", "工时费合计", "材料费合计", "维修总金额",
]

# Compact wire-format keys (saves tokens & speeds up CPU decoding on 0.6B)
FULL_TO_SHORT: dict[str, str] = {
    "车牌号": "plate",
    "维修企业": "shop",
    "进厂日期": "d_in",
    "出厂日期": "d_out",
    "维修类型": "rtype",
    "行驶里程": "km",
    "工时费合计": "f_lab",
    "材料费合计": "f_prt",
    "维修总金额": "f_tot",
}
SHORT_TO_FULL: dict[str, str] = {v: k for k, v in FULL_TO_SHORT.items()}

DATE_FIELDS = ("进厂日期", "出厂日期")
MONEY_FIELDS = ("工时费合计", "材料费合计", "维修总金额")
INT_FIELDS = ("行驶里程",)

PLATE_CHARS = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼使领"
PLATE_RE = re.compile(rf"([{PLATE_CHARS}][A-Z][A-HJ-NP-Z0-9]{{4,5}}[A-HJ-NP-Z0-9挂学警港澳]?)(?![A-Z0-9])")
DATE_RE = re.compile(r"(\d{4})\s*[-./年]\s*(\d{1,2})\s*[-./月]\s*(\d{1,2})")
CENT = Decimal("0.01")

# Compact system prompt used both in fine-tuning and inference
SYSTEM_PROMPT = (
    "从车辆维修结算单OCR文本抽取精简JSON。"
    "规则：仅抽plate(车牌)、shop(维修厂)、d_in(进厂/报修/送修/开单日期)、"
    "d_out(出厂/完工/交车/结算日期，单日期时与d_in同填)、rtype(维修或保养)、"
    "km(行驶里程)、f_lab(工时费)、f_prt(配件费)、f_tot(总维修费)、"
    "lab(工时明细:n,q,p,a)和prt(配件明细:n,u,q,p,a)；"
    "有折扣/优惠/实收金额时，明细单价p填原价，明细金额a及f_lab/f_prt/f_tot填折后实收金额；"
    "非零其他费用/外出服务费/外加工费/辅料费等并入prt与f_prt；"
    "忽略车型/单号/VIN/发动机号/客户/电话等其他字段；"
    "缺失字段省略，日期YYYY-MM-DD，金额纯数字，明显OCR错字按常识修正。"
)

# JSON Schema enforced by llama-server (GBNF grammar) at inference time
COMPACT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "plate": {"type": ["string", "null"]},
        "shop": {"type": ["string", "null"]},
        "d_in": {"type": ["string", "null"]},
        "d_out": {"type": ["string", "null"]},
        "rtype": {"type": ["string", "null"]},
        "km": {"type": ["integer", "number", "null"]},
        "f_lab": {"type": ["number", "null"]},
        "f_prt": {"type": ["number", "null"]},
        "f_tot": {"type": ["number", "null"]},
        "lab": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "string"},
                    "q": {"type": ["number", "null"]},
                    "p": {"type": ["number", "null"]},
                    "a": {"type": ["number", "null"]},
                },
                "required": ["n", "a"],
            },
        },
        "prt": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "string"},
                    "u": {"type": ["string", "null"]},
                    "q": {"type": ["number", "null"]},
                    "p": {"type": ["number", "null"]},
                    "a": {"type": ["number", "null"]},
                },
                "required": ["n", "a"],
            },
        },
    },
    "required": ["lab", "prt"],
}


def to_decimal(val: Any) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip().replace(",", "").replace("￥", "").replace("¥", "")
    if not s:
        return None
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", s):
        return None
    try:
        d = Decimal(s)
        return d if d.is_finite() and abs(d) <= 1_000_000_000_000 else None
    except InvalidOperation:
        return None


def norm_money(val: Any) -> float | None:
    d = to_decimal(val)
    if d is None:
        return None
    return float(d.quantize(CENT, rounding=ROUND_HALF_UP))


def norm_int(val: Any) -> int | None:
    d = to_decimal(val)
    if d is None:
        return None
    return int(d.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def norm_date_str(val: Any) -> str | None:
    if not val:
        return None
    s = str(val).strip()
    m = DATE_RE.search(s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m8 = re.search(r"(?<!\d)(20\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?!\d)", s)
        if not m8:
            return None
        y, mo, d = int(m8.group(1)), int(m8.group(2)), int(m8.group(3))
    try:
        parsed = date(y, mo, d)
        if 2000 <= parsed.year <= 2100:
            return parsed.isoformat()
    except ValueError:
        return None
    return None


def norm_plate(val: Any) -> str | None:
    if not val:
        return None
    s = re.sub(r"[\s·.\-]", "", str(val).upper())
    m = PLATE_RE.search(s)
    return m.group(1) if m else (s if len(s) >= 6 else None)


def vin_checksum_ok(vin: str) -> bool:
    """ISO-3779 17-character VIN check digit validation (position 9)."""
    if not vin or len(vin) != 17:
        return False
    vin = vin.upper()
    if any(c in "IOQ" for c in vin):
        return False
    trans = {
        "A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7, "H": 8,
        "J": 1, "K": 2, "L": 3, "M": 4, "N": 5, "P": 7, "R": 9,
        "S": 2, "T": 3, "U": 4, "V": 5, "W": 6, "X": 7, "Y": 8, "Z": 9,
    }
    weights = [8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2]
    total = 0
    for ch, w in zip(vin, weights):
        if ch.isdigit():
            v = int(ch)
        elif ch in trans:
            v = trans[ch]
        else:
            return False
        total += v * w
    rem = total % 11
    expected = "X" if rem == 10 else str(rem)
    return vin[8] == expected


def derive_repair_type(labor: list[dict], parts: list[dict]) -> str:
    text = " ".join([it.get("名称") or "" for it in labor] + [it.get("名称") or "" for it in parts])
    return "保养" if re.search(r"(保养|机油|滤清|换油|打黄油)", text) else "维修"


def full_to_compact(order: dict[str, Any]) -> dict[str, Any]:
    """Convert canonical label dict ({fields, labor, parts}) -> compact LLM target JSON."""
    raw_fields = order.get("fields") or {}
    out: dict[str, Any] = {}
    for full_k in FIELD_NAMES:
        val = raw_fields.get(full_k)
        if isinstance(val, dict):
            val = val.get("value")
        if val is None or (isinstance(val, str) and not val.strip()):
            continue
        short_k = FULL_TO_SHORT[full_k]
        if full_k in MONEY_FIELDS:
            v = norm_money(val)
            if v is not None:
                out[short_k] = v
        elif full_k in INT_FIELDS:
            v = norm_int(val)
            if v is not None:
                out[short_k] = v
        elif full_k in DATE_FIELDS:
            v = norm_date_str(val)
            if v is not None:
                out[short_k] = v
        else:
            out[short_k] = str(val).strip()

    # Date fallback migration for older verified labels that had 维修日期 / 结算日期
    def _raw_date(key: str) -> str | None:
        v = raw_fields.get(key)
        if isinstance(v, dict):
            v = v.get("value")
        return norm_date_str(v)

    d_rep_legacy = _raw_date("维修日期")
    d_set_legacy = _raw_date("结算日期")
    if "d_in" not in out:
        cand_in = d_rep_legacy or out.get("d_out") or d_set_legacy
        if cand_in:
            out["d_in"] = cand_in
    if "d_out" not in out:
        cand_out = d_set_legacy or d_rep_legacy or out.get("d_in")
        if cand_out:
            out["d_out"] = cand_out

    lab = []
    for it in order.get("labor") or []:
        name = (it.get("名称") or "").strip()
        amt = norm_money(it.get("金额"))
        if not name and amt is None:
            continue
        row: dict[str, Any] = {"n": name}
        q = to_decimal(it.get("工时数量", it.get("数量")))
        p = norm_money(it.get("工时单价", it.get("单价")))
        if q is not None:
            row["q"] = float(q)
        if p is not None:
            row["p"] = p
        row["a"] = amt
        lab.append(row)

    prt = []
    for it in order.get("parts") or []:
        name = (it.get("名称") or "").strip()
        amt = norm_money(it.get("金额"))
        if not name and amt is None:
            continue
        row = {"n": name}
        u = (it.get("单位") or "").strip()
        q = to_decimal(it.get("数量"))
        p = norm_money(it.get("单价"))
        if u:
            row["u"] = u
        if q is not None:
            row["q"] = float(q)
        if p is not None:
            row["p"] = p
        row["a"] = amt
        prt.append(row)

    out["lab"] = lab
    out["prt"] = prt
    return out


def _num_grounded(val: float | int | None, raw_compact: str) -> bool:
    if val is None:
        return True
    s_int = str(int(round(float(val))))
    s_f2 = f"{float(val):.2f}"
    return (s_f2 in raw_compact) or (s_int in raw_compact)


def compact_to_full(
    compact: dict[str, Any],
    raw_ocr_text: str = "",
    base_conf: float = 0.92,
) -> dict[str, Any]:
    """Convert compact LLM JSON -> v1.1 app payload ({fields, labor, parts, checks}).

    Also performs normalization, grounding checks (anti-hallucination), and math checks.
    """
    raw_clean = re.sub(r"[,\s]", "", raw_ocr_text or "")
    raw_plate_clean = re.sub(r"[\s·.\-]", "", (raw_ocr_text or "").upper())
    ocr_plates = PLATE_RE.findall(raw_plate_clean) if raw_plate_clean else []
    has_discount = bool(re.search(r"(折扣|优惠|实收|折后|让利|减免|折让|打折|\d\.?\d*折)", raw_clean))
    fields: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    for full_k in FIELD_NAMES:
        short_k = FULL_TO_SHORT[full_k]
        raw_v = compact.get(short_k)
        val: Any = None
        conf = 0.0

        if raw_v is not None and str(raw_v).strip() != "":
            if full_k == "车牌号":
                val = norm_plate(raw_v)
                conf = base_conf if (val and PLATE_RE.fullmatch(val)) else 0.45
                if val and raw_plate_clean:
                    ext_matches = [p for p in ocr_plates if p.startswith(val) and len(p) > len(val)]
                    if ext_matches:
                        val = max(ext_matches, key=len)
                        conf = base_conf
                    elif val not in raw_plate_clean:
                        if len(val) >= 6 and val[1:] in raw_plate_clean:
                            conf = min(conf, 0.72)
                        else:
                            val = None
                            conf = 0.0
            elif full_k in DATE_FIELDS:
                val = norm_date_str(raw_v)
                conf = base_conf if val else 0.0
            elif full_k in MONEY_FIELDS:
                val = norm_money(raw_v)
                if val is not None:
                    grounded = (not raw_clean) or _num_grounded(val, raw_clean)
                    conf = base_conf if grounded else 0.5
            elif full_k in INT_FIELDS:
                val = norm_int(raw_v)
                if val is not None:
                    grounded = (not raw_clean) or _num_grounded(val, raw_clean)
                    conf = base_conf if grounded else 0.55
            elif full_k == "维修企业":
                val = str(raw_v).strip()
                conf = min(base_conf, 0.5)  # Always ask user to match SRM shop dictionary
            else:
                val = str(raw_v).strip()
                conf = base_conf

        fields[full_k] = {"value": val, "confidence": round(conf, 3)}

    km_val = fields["行驶里程"]["value"]
    if km_val is not None and raw_ocr_text:
        km_str = str(km_val)
        km_lines = [
            re.sub(r"[,\s]", "", ln)
            for ln in raw_ocr_text.splitlines()
            if re.search(r"(里程|公里|表读数|km)", ln, re.I)
        ]
        # Recover truncated leading digits (e.g. 2438 -> 202438) from a mileage-labeled line
        for kln in km_lines:
            cands = [m for m in re.findall(r"\d{4,7}", kln) if m.endswith(km_str) and len(m) > len(km_str)]
            if cands:
                km_val = int(cands[0])
                km_str = str(km_val)
                fields["行驶里程"] = {"value": km_val, "confidence": base_conf}
                break
        km_near_label = any(km_str in kln for kln in km_lines)
        money_ints = {
            int(round(fields[k]["value"]))
            for k in MONEY_FIELDS
            if fields[k]["value"] is not None
        }
        plate_v = fields["车牌号"]["value"] or ""
        plate_collision = bool(plate_v and km_str in plate_v and len(km_str) <= 4)
        if plate_collision or ((not km_near_label) and (km_val < 1000 or km_val in money_ints)):
            fields["行驶里程"] = {"value": None, "confidence": 0.0}

    labor: list[dict[str, Any]] = []
    for it in compact.get("lab") or []:
        if not isinstance(it, dict):
            continue
        name = str(it.get("n") or "").strip()
        amt = norm_money(it.get("a"))
        q_dec = to_decimal(it.get("q"))
        q = float(q_dec) if q_dec is not None else None
        p = norm_money(it.get("p"))
        if not name and amt is None:
            continue
        conf = base_conf
        orig_grounded = (
            (not raw_clean)
            or (p is not None and _num_grounded(p, raw_clean))
            or (q is not None and p is not None and _num_grounded(round(q * p, 2), raw_clean))
        )
        is_discounted_row = (
            amt is not None
            and has_discount
            and orig_grounded
            and p is not None
            and 0 < amt < (q * p if q is not None else p) - 0.01
        )
        if amt is not None and raw_clean and not _num_grounded(amt, raw_clean) and not is_discounted_row:
            conf = min(conf, 0.45)
            warnings.append(f"工时项“{name}”金额 {amt:.2f} 未在原文直接匹配，请核对")
        if q is not None and p is not None and amt is not None:
            if abs(q * p - amt) > 0.05:
                is_valid_discount = is_discounted_row or (
                    0 < amt < q * p - 0.05
                    and (has_discount or (raw_clean and _num_grounded(amt, raw_clean)))
                )
                if not is_valid_discount:
                    conf = min(conf, 0.5)
                    warnings.append(f"工时项“{name}”：{q} × {p:.2f} ≠ {amt:.2f}")
        labor.append({
            "名称": name,
            "工时数量": q,
            "工时单价": p,
            "金额": amt,
            "confidence": round(conf, 3),
        })

    parts: list[dict[str, Any]] = []
    for it in compact.get("prt") or []:
        if not isinstance(it, dict):
            continue
        name = str(it.get("n") or "").strip()
        unit = str(it.get("u") or "").strip() or None
        amt = norm_money(it.get("a"))
        q_dec = to_decimal(it.get("q"))
        q = float(q_dec) if q_dec is not None else None
        p = norm_money(it.get("p"))
        if not name and amt is None:
            continue
        conf = base_conf
        orig_grounded = (
            (not raw_clean)
            or (p is not None and _num_grounded(p, raw_clean))
            or (q is not None and p is not None and _num_grounded(round(q * p, 2), raw_clean))
        )
        is_discounted_row = (
            amt is not None
            and has_discount
            and orig_grounded
            and p is not None
            and 0 < amt < (q * p if q is not None else p) - 0.01
        )
        if amt is not None and raw_clean and not _num_grounded(amt, raw_clean) and not is_discounted_row:
            conf = min(conf, 0.45)
            warnings.append(f"配件项“{name}”金额 {amt:.2f} 未在原文直接匹配，请核对")
        if q is not None and p is not None and amt is not None:
            if abs(q * p - amt) > 0.05:
                is_valid_discount = is_discounted_row or (
                    0 < amt < q * p - 0.05
                    and (has_discount or (raw_clean and _num_grounded(amt, raw_clean)))
                )
                if not is_valid_discount:
                    conf = min(conf, 0.5)
                    warnings.append(f"配件项“{name}”：{q} × {p:.2f} ≠ {amt:.2f}")
        parts.append({
            "名称": name,
            "单位": unit,
            "数量": q,
            "单价": p,
            "金额": amt,
            "confidence": round(conf, 3),
        })

    # Derived fields: backfill missing 进厂日期 / 出厂日期 when only one is present
    if not fields["进厂日期"]["value"] and fields["出厂日期"]["value"]:
        fields["进厂日期"] = {"value": fields["出厂日期"]["value"], "confidence": 0.85}
    if not fields["出厂日期"]["value"] and fields["进厂日期"]["value"]:
        fields["出厂日期"] = {"value": fields["进厂日期"]["value"], "confidence": 0.85}
    if not fields["维修类型"]["value"] and (labor or parts):
        fields["维修类型"] = {"value": derive_repair_type(labor, parts), "confidence": 0.88}

    # Totals & arithmetic cross-checks
    labor_sum = round(sum((it.get("金额") or 0.0) for it in labor), 2)
    parts_sum = round(sum((it.get("金额") or 0.0) for it in parts), 2)
    decl_labor = fields["工时费合计"]["value"]
    decl_parts = fields["材料费合计"]["value"]
    decl_total = fields["维修总金额"]["value"]

    if decl_labor is not None and abs(labor_sum - decl_labor) > 0.02:
        if labor:
            warnings.append(f"工时明细合计 {labor_sum:.2f} 元与单据工时费 {decl_labor:.2f} 元不一致")
        else:
            warnings.append(f"单据工时费为 {decl_labor:.2f} 元，缺少对应的工时明细")
    if decl_parts is not None and abs(parts_sum - decl_parts) > 0.02:
        if parts:
            warnings.append(f"配件明细合计 {parts_sum:.2f} 元与单据材料费 {decl_parts:.2f} 元不一致")
        else:
            warnings.append(f"单据材料费为 {decl_parts:.2f} 元，缺少对应的配件明细")

    if decl_total is None and (labor or parts or decl_labor is not None or decl_parts is not None):
        lf = decl_labor if decl_labor is not None else labor_sum
        pf = decl_parts if decl_parts is not None else parts_sum
        inferred = round(lf + pf, 2)
        fields["维修总金额"] = {"value": inferred, "confidence": 0.6, "inferred": True}
        warnings.append("维修总金额由工时费和配件费合计计算，请对照原单确认")
        decl_total = inferred
    elif decl_total is not None and (labor or parts or decl_labor is not None or decl_parts is not None):
        lf = decl_labor if decl_labor is not None else labor_sum
        pf = decl_parts if decl_parts is not None else parts_sum
        expected = round(lf + pf, 2)
        if abs(decl_total - expected) > 0.02:
            warnings.append(f"维修总金额 {decl_total:.2f} 元与工时费+配件费合计 {expected:.2f} 元不一致")

    checks = {
        "labor_sum": labor_sum,
        "parts_sum": parts_sum,
        "declared_labor": decl_labor,
        "declared_parts": decl_parts,
        "declared_total": decl_total,
        "ok": not warnings,
        "warnings": warnings,
    }
    return {"fields": fields, "labor": labor, "parts": parts, "checks": checks}


def dumps_compact(compact: dict[str, Any]) -> str:
    return json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
