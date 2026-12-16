"""OCR + rule-based extraction for vehicle repair orders (server side).

Public entry point: extract_document(image_bytes) -> dict consumed by server.py / web UI.
"""
import io
import os
import re
import time

import cv2
import numpy as np
from PIL import Image
from validation import amount_check, money

PLATE_CHARS = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼使领"
AMOUNT = r"[\d,]+(?:\.\d+)?"
NUM_TOKEN = re.compile(r"(?<![0-9A-Za-z])(-?\d+(?:\.\d+)?)(?![0-9A-Za-z])")
DATE_RE = re.compile(r"(\d{4})\s*[-./年]\s*(\d{1,2})\s*[-./月]\s*(\d{1,2})")

UNIT_CHARS = "只个套桶件根瓶盒条张米升副对台块片组罐"
NOISE_RE = re.compile(
    r"(项目序号|作业项目|工时定额|工时单价|金额小计|配件编码|计量单位|配件类型|"
    r"维修班组|账目名称|序号|备注|维修项目名称|配件名称)"
)
FIELD_NAMES = [
    "车牌号", "车架号VIN", "车辆型号", "发动机号", "行驶里程", "维修单号", "维修企业",
    "送修单位", "送修人", "联系电话", "结算日期", "维修日期", "进厂日期", "出厂日期",
    "工时费合计", "材料费合计", "维修总金额", "实付金额", "优惠金额", "其他费用",
    "外加工费", "结算方式", "制单人", "服务顾问", "维修类型",
]


# --------------------------------------------------------------------------- OCR
_engine = None
_engine_backend = None


def get_engine():
    global _engine, _engine_backend
    if _engine is not None:
        return _engine
    try:
        from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR

        params = {
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.lang_type": LangDet.CH,
            "Det.model_type": ModelType.MOBILE,
            "Det.ocr_version": OCRVersion.PPOCRV5,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.lang_type": LangRec.CH,
            "Rec.model_type": ModelType.MOBILE,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
        }
        model_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "ocr")
        if os.path.isdir(model_dir):
            det_p = os.path.join(model_dir, "ch_PP-OCRv5_det_mobile.onnx")
            rec_p = os.path.join(model_dir, "ch_PP-OCRv5_rec_mobile.onnx")
            cls_p = os.path.join(model_dir, "ch_ppocr_mobile_v2.0_cls_mobile.onnx")
            if os.path.isfile(det_p):
                params["Det.model_path"] = det_p
            if os.path.isfile(rec_p):
                params["Rec.model_path"] = rec_p
            if os.path.isfile(cls_p):
                params["Cls.model_path"] = cls_p
        _engine = RapidOCR(params=params)
        _engine_backend = "rapidocr_v5"
        return _engine
    except ImportError:
        from rapidocr_onnxruntime import RapidOCR

        _engine = RapidOCR()
        _engine_backend = "rapidocr_v4"
        return _engine


def decode_image(image_bytes):
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def enhance(img_bgr):
    grey = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    grey = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(grey)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def run_ocr(img_bgr):
    engine = get_engine()
    raw_res = engine(img_bgr)
    lines = []
    if _engine_backend == "rapidocr_v5":
        boxes = getattr(raw_res, "boxes", None)
        txts = getattr(raw_res, "txts", None)
        scores = getattr(raw_res, "scores", None)
        elapse = getattr(raw_res, "elapse", 0.0)
        items = zip(boxes, txts, scores) if (boxes is not None and txts is not None and scores is not None) else []
    else:
        result, elapse = raw_res
        items = ((it[0], it[1], it[2]) for it in (result or []))
    for box, text, score in items:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        lines.append(
            {
                "text": str(text),
                "score": float(score),
                "x0": float(min(xs)),
                "y0": float(min(ys)),
                "x1": float(max(xs)),
                "y1": float(max(ys)),
                "cy": float((min(ys) + max(ys)) / 2),
            }
        )
    lines.sort(key=lambda d: (d["cy"], d["x0"]))
    return lines, elapse


# ------------------------------------------------------------------ row helpers
def cluster_rows(lines, tol=14.0):
    rows = []
    for line in sorted(lines, key=lambda l: l["cy"]):
        if rows and abs(line["cy"] - rows[-1]["cy"]) <= tol:
            rows[-1]["lines"].append(line)
            rows[-1]["cy"] = sum(l["cy"] for l in rows[-1]["lines"]) / len(rows[-1]["lines"])
        else:
            rows.append({"lines": [line], "cy": line["cy"]})
    for row in rows:
        row["lines"].sort(key=lambda l: l["x0"])
        row["cy"] = sum(l["cy"] for l in row["lines"]) / len(row["lines"])
        row["text"] = " ".join(l["text"] for l in row["lines"]).strip()
        scores = [l["score"] for l in row["lines"]]
        row["conf"] = sum(scores) / len(scores) if scores else 0.0
    return rows


def compact(text):
    return re.sub(r"\s+", "", text)


def row_text(row):
    return row["text"]


def norm_date(m):
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (2000 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31):
        return None
    return f"{y:04d}-{mo:02d}-{d:02d}"


def clean_amount(value):
    if value is None:
        return None
    s = re.sub(r"[^\d.,]", "", str(value).strip())
    if not s or not re.search(r"\d", s):
        return None
    m = re.fullmatch(r"(\d{1,3}(?:[.,]\d{3})+)(?:[.,](\d{1,2}))?", s)
    if m:
        whole = re.sub(r"\D", "", m.group(1))
        frac = (m.group(2) or "0").ljust(2, "0")
        return round(float(whole) + int(frac) / 100.0, 2)
    s2 = s.replace(",", "")
    if s2.count(".") > 1:
        head, _, frac = s2.rpartition(".")
        s2 = head.replace(".", "") + "." + (frac or "0")
    try:
        return round(float(s2), 2)
    except ValueError:
        return None


def search_rows(rows, label_pat, value_pat, radius=0):
    """Return (raw_value, confidence) of the value that follows `label`."""
    for i, row in enumerate(rows):
        if not re.search(label_pat, row["text"]):
            continue
        m = re.search(r"(?:" + label_pat + r")[ \t]*[:：]?[ \t]*(" + value_pat + ")", row["text"])
        if m:
            return m.group(1), row["conf"]
        for j in range(i - radius, i + radius + 1):
            if j == i or not (0 <= j < len(rows)):
                continue
            m2 = re.search(value_pat, rows[j]["text"])
            if m2:
                return m2.group(1), rows[j]["conf"]
    return None, 0.0


def search_date(rows, label_pat):
    for i, row in enumerate(rows):
        if not re.search(label_pat, row["text"]):
            continue
        m = re.search(r"(?:" + label_pat + r")[ \t]*[:：]?[ \t]*" + DATE_RE.pattern, row["text"])
        if m:
            return norm_date(DATE_RE.search(m.group(0))), row["conf"]
        for j in range(i - 2, i + 3):
            if j == i or not (0 <= j < len(rows)):
                continue
            m2 = DATE_RE.search(rows[j]["text"])
            if m2:
                return norm_date(m2), rows[j]["conf"]
    return None, 0.0


def first_match(rows, pattern, group=1):
    for row in rows:
        m = re.search(pattern, row["text"])
        if m:
            return (m.group(group) if group else m.group(0)), row["conf"]
    return None, 0.0


# ------------------------------------------------------------- field extraction
def extract_fields(rows):
    f = {}

    def put(name, value, conf):
        f[name] = {"value": value, "confidence": round(float(conf), 3)}

    put("维修单号", *first_match(rows, r"(?:工单号码?|结算单号|维修单号|报修单号|委托单号|单号)[ \t]*[:：]?[ \t]*([A-Za-z0-9\-]{5,30})"))
    put("进厂日期", *search_date(rows, r"进厂日期|报修时间|进厂时间|接车日期|送修日期|开单日期|维修日期|维修时间|日期"))
    put("出厂日期", *search_date(rows, r"出厂日期|完工时间|完工日期|出厂时间|交车日期|提车日期|结[算量](?:日期|时间)"))
    company, company_conf = first_match(
        rows,
        r"([\u4e00-\u9fa5]{2,24}(?:汽车(?:修理厂|维修站|服务站|保养厂|销售服务有限公司|"
        r"服务有限公司|维修有限公司|维修服务有限公司|修理有限公司)))",
    )
    # 没有维修厂字典可对照，这个字段统一标记为“待人工核对”
    put("维修企业", company, min(company_conf, 0.5) if company else 0.0)
    send_unit, send_conf = first_match(rows, r"(?:托修方|客户名称)[ \t]*[:：]?[ \t]*([^\s:：]{2,40})")
    if not send_unit:
        send_unit, send_conf = first_match(
            rows,
            r"([\u4e00-\u9fa5]{2,24}(?:运输服务有限公司|物流有限公司|运输有限公司)[\u4e00-\u9fa5]{0,10})",
        )
    if not send_unit:
        send_unit, send_conf = first_match(rows, r"(?:车主名称|客户名称|客户|单位)[ \t]*[:：]?[ \t]*([^\s:：]{2,40})")
    put("送修单位", send_unit, send_conf)
    put("送修人", *first_match(rows, r"(?:送修人|联系人|接车人)[ \t]*[:：]?[ \t]*([\u4e00-\u9fa5]{1,4}?)(?=\s|送修电话|联系电话|$)"))
    put("联系电话", *first_match(rows, r"(?:送修电话|联系电话|电话|手机号码|联系方式)[ \t]*[:：]?[ \t]*(\d[\d\-]{6,14})"))
    put("车牌号", *plate(rows))
    put("车辆型号", *first_match(rows, r"(?:厂牌型号|车辆型号|车型)[ \t]*[:：]?[ \t]*([A-Za-z0-9\u4e00-\u9fa5]{2,20})"))
    mileage, c = search_rows(rows, r"(?:出厂里程|行驶里程|里程数|进[厂广]里程|本次里程)", r"[\d,]{3,9}")
    put("行驶里程", int(clean_amount(mileage)) if clean_amount(mileage) is not None else None, c)

    labor_fee, c = search_rows(
        rows, r"维修工时合计|项目[（(]?含外委[）)]?合计|工时合计|工时费合计|工时费小计|工时金额", AMOUNT)
    if labor_fee is None:
        labor_fee, c = search_rows(rows, r"工时费", AMOUNT)
    put("工时费合计", clean_amount(labor_fee), c)

    parts_fee, c = search_rows(
        rows, r"配件材料合计|配件合计|材料合计|材料费合计|材料费小计|配件费小计|配件费合计|材料金额", AMOUNT)
    if parts_fee is None:
        parts_fee, c = search_rows(rows, r"材料费", AMOUNT)
    put("材料费合计", clean_amount(parts_fee), c)

    put("维修总金额", *map_float(search_rows(
        rows, r"维修及配件总金额|应付合计|维修总金额|结算总金额|总计金额|合计金额|总金额|总计|合计人民币|应收合计", AMOUNT)))
    put("实付金额", *map_float(search_rows(rows, r"客户实付|实付金额", AMOUNT)))
    put("优惠金额", *map_float(search_rows(rows, r"优惠金额|优惠合计", AMOUNT)))
    put("其他费用", *map_float(search_rows(rows, r"其他费用", AMOUNT)))
    put("外加工费", *map_float(search_rows(rows, r"外加工费", AMOUNT)))
    put("结算方式", *first_match(rows, r"结算方式[ \t]*[:：]?[ \t]*(\S{1,8})"))
    put("制单人", *first_match(rows, r"制单员?[ \t]*[:：]?[ \t]*([\u4e00-\u9fa5]{2,4})"))
    put("服务顾问", *first_match(rows, r"服务顾问[ \t]*[:：]?[ \t]*([\u4e00-\u9fa5]{2,4})"))
    return f


def map_float(pair):
    value, conf = pair
    return clean_amount(value), conf


def plate(rows):
    pat = r"([" + PLATE_CHARS + r"][A-Z][A-Z0-9]{4,6})(?![A-Z0-9])"

    def find_in(text):
        for token in re.split(r"\s+", text):
            m = re.search(pat, token)
            if m:
                return m.group(1)
        return None

    for i, row in enumerate(rows):
        if "车牌" in row["text"] or "号牌" in row["text"] or "牌照" in row["text"]:
            for j in range(max(0, i - 2), min(len(rows), i + 3)):
                p = find_in(rows[j]["text"])
                if p:
                    return p, rows[j]["conf"]
    for row in rows:
        p = find_in(row["text"])
        if p:
            return p, row["conf"]
    return None, 0.0


def vin(rows):
    value, conf = first_match(rows, r"(?:VIN[码]?|底盘号|车架号)[ \t]*[:：]?[ \t]*([A-HJ-NPR-Z0-9]{15,17})")
    if value:
        return value, conf
    for row in rows:
        for cand in re.findall(r"[A-HJ-NPR-Z0-9]{17}", row["text"]):
            if len(re.findall(r"[A-Z]", cand)) >= 2 and len(re.findall(r"\d", cand)) >= 3:
                return cand, row["conf"]
    return None, 0.0


# ------------------------------------------------------------------ table items
def section_rows(rows, start_res, end_res):
    start = None
    for idx, row in enumerate(rows):
        t = compact(row["text"])
        if start is None:
            if any(re.search(p, t) for p in start_res):
                start = idx
        elif any(re.search(p, t) for p in end_res):
            return rows[start + 1 : idx]
    return rows[start + 1 :] if start is not None else None


def numbers_in(text):
    return [float(m.group(1)) for m in NUM_TOKEN.finditer(text)]


def pick_qty_price(nums, amount):
    pool = nums[:-1]
    best = None
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            a, b = pool[i], pool[j]
            if a and b and abs(a * b - amount) <= 0.02:
                cand = (i, j, a, b)
                if best is None or (cand[0], -cand[1]) < (best[0], -best[1]):
                    best = cand
    if best is None:
        return None, None
    _, _, a, b = best
    if a > b:
        a, b = b, a
    return a, b


def item_name(row):
    text = row["text"]
    text = re.sub(r"\s*(客账|现金|授信|挂账|机修.*|钣金.*|喷漆.*)$", "", text)
    m = re.search(r"(?<=\s)-?\d+(?:\.\d+)?(?=\s+[-+]?\d)", text)
    head = text[: m.start()] if m else text
    head = re.sub(r"^\s*\d+\s+", "", head)
    return re.sub(r"[ \t]+", " ", head).strip()


def split_unit(name):
    m = re.search(r"([\u4e00-\u9fa5A-Za-z0-9()（）/.\-]+?)\s+([" + UNIT_CHARS + r"])$", name)
    if m:
        return m.group(1).strip(), m.group(2)
    return name, None


LABOR_HDR = re.compile(r"(作业项目|维修项目|项目名称|项目内容|维修项目名称)")
PARTS_HDR = re.compile(r"(配件名称|配件项目|维修配件|材料名称|配件费用|配件费|材料费)")
HDR_HINT = re.compile(r"(单价|金额|数量|工时)")
STOP_ROW = re.compile(r"(小计|合计|总计|应收|实收|优惠|挂账|大写)")
GROUP_TOKEN = re.compile(r"[\u4e00-\u9fa5]{1,4}组")


def _clean_item_name(text):
    t = re.sub(r"^\s*\d+\s+", "", text)
    t = re.sub(r"(材料费|人工费|配件费|工时费)", " ", t)
    t = re.sub(r"[A-Z0-9]{4,}[-A-Z0-9]*", " ", t)
    t = GROUP_TOKEN.sub(" ", t)
    t = re.sub(r"(正常|三包|客账|现金|授信|挂账|客户自结)", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _qty_price_discount(nums, amount):
    pool = nums[:-1]
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            a, b = pool[i], pool[j]
            if a and b:
                prod = a * b
                if abs(prod - amount) <= 0.02:
                    return a, b, 0.0
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            a, b = pool[i], pool[j]
            if a and b:
                prod = a * b
                if prod > amount and any(
                    abs(prod - amount - x) <= 0.05 for x in pool if x and x != a and x != b
                ):
                    return a, b, round(prod - amount, 2)
    return None, None, None


def _unit_of(text):
    m = re.search(r"([" + UNIT_CHARS + r"])(?=\s|$)", text)
    return m.group(1) if m else None


def _push(labor, parts, mode, row):
    text = row["text"]
    if re.fullmatch(r"[\d.\s]+", text):
        return
    nums = numbers_in(text)
    if not nums:
        return
    if mode == "typed":
        if text.startswith("材料费"):
            mode = "parts"
        elif text.startswith("人工费"):
            mode = "labor"
        else:
            return
    if mode == "mixed":
        m = GROUP_TOKEN.search(text)
        left, right = (text[: m.start()], text[m.end():]) if m else (text, "")
        lnums, rnums = numbers_in(left), numbers_in(right)
        lname = _clean_item_name(left)
        pname = _clean_item_name(right)
        if lnums and len(re.findall(r"[\u4e00-\u9fa5]", lname)) >= 2:
            amount = lnums[-1]
            if amount > 0:
                qty, price, _ = _qty_price_discount(lnums, amount)
                labor.append({"名称": lname, "工时数量": qty, "工时单价": price,
                              "金额": amount, "confidence": min(row["conf"], 0.6) if qty is None else row["conf"]})
        if rnums and len(re.findall(r"[\u4e00-\u9fa5]", pname)) >= 2:
            amount = rnums[-1]
            qty = rnums[0] if len(rnums) >= 2 else None
            price = rnums[-2] if len(rnums) >= 3 else None
            if amount > 0:
                parts.append({"名称": pname, "单位": _unit_of(right), "数量": qty,
                              "单价": price, "金额": amount, "confidence": row["conf"]})
        return
    name = _clean_item_name(text)
    if len(re.findall(r"[\u4e00-\u9fa5]", name)) < 2:
        return
    amount = nums[-1]
    if amount <= 0:
        return
    qty, price, _discount = _qty_price_discount(nums, amount)
    if mode == "labor":
        labor.append({"名称": name, "工时数量": qty, "工时单价": price,
                      "金额": amount, "confidence": min(row["conf"], 0.6) if qty is None else row["conf"]})
    else:
        parts.append({"名称": name, "单位": _unit_of(text), "数量": qty,
                      "单价": price, "金额": amount, "confidence": row["conf"]})


def parse_items(rows):
    """Generic table parser: follows header rows and stops at 小计/合计 rows."""
    labor, parts = [], []
    mode = None
    for row in rows:
        text = row["text"]
        if not text:
            continue
        packed = compact(text)
        is_parts = bool(PARTS_HDR.search(packed)) and bool(HDR_HINT.search(packed))
        is_labor = bool(LABOR_HDR.search(packed)) and bool(HDR_HINT.search(packed))
        if "含税金额" in packed and "名称" in packed:
            mode = "typed"
            continue
        if re.fullmatch(r"(维修项目|配件项目|工时项目|材料费|配件费用|维修配件|配件费用明细|维修项目明细)", packed):
            mode = "parts" if re.search(r"(配件|材料)", packed) else "labor"
            continue
        if is_parts and is_labor:
            mode = "mixed"
            continue
        if is_parts:
            mode = "parts"
            continue
        if is_labor:
            mode = "labor"
            continue
        if STOP_ROW.search(packed):
            mode = None
            continue
        if mode:
            _push(labor, parts, mode, row)
    return labor, parts


def collect_items(section, kind):
    out = []
    if not section:
        return out
    for row in section:
        text = row["text"]
        if not text or NOISE_RE.search(compact(text)):
            continue
        nums = numbers_in(text)
        if len(nums) < 2:
            continue
        amount = nums[-1]
        if amount <= 0:
            continue
        name = item_name(row)
        if not name or len(name) < 2:
            continue
        qty, price = pick_qty_price(nums, amount)
        item = {
            "名称": name,
            "数量": qty,
            "单价": price,
            "金额": amount,
            "confidence": round(row["conf"], 3),
        }
        if kind == "labor":
            item["工时数量"] = item.pop("数量")
            item["工时单价"] = item.pop("单价")
            if item["工时数量"] is None or item["工时单价"] is None:
                item["confidence"] = min(row["conf"], 0.6)
        else:
            name, unit = split_unit(name)
            item["名称"] = name
            item["单位"] = unit
        out.append(item)
    return out


# ---------------------------------------------------------------- order assembly
def derive_repair_type(labor, parts):
    text = " ".join([it.get("名称", "") for it in labor] + [it.get("名称", "") for it in parts])
    return "保养" if re.search(r"(保养|机油|滤清|换油|打黄油)", text) else "维修"


def build_checks(fields, labor, parts):
    checks = amount_check({key: item["value"] for key, item in fields.items()}, labor, parts)
    if fields.get("维修总金额", {}).get("inferred"):
        checks["warnings"].append("维修总金额由费用和优惠计算，请对照原单确认")
    return checks


def infer_total(fields, labor, parts):
    total = fields["维修总金额"]
    if total["value"] is not None and not total.get("inferred"):
        return
    values = {key: money(item["value"]) for key, item in fields.items()}
    labor_fee = values["工时费合计"]
    parts_fee = values["材料费合计"]
    if labor_fee is None and labor:
        labor_fee = sum(money(row["金额"]) or 0 for row in labor)
    if parts_fee is None and parts:
        parts_fee = sum(money(row["金额"]) or 0 for row in parts)
    if labor_fee is not None or parts_fee is not None:
        calculated = ((labor_fee or 0) + (parts_fee or 0) + (values["其他费用"] or 0)
                      + (values["外加工费"] or 0) - (values["优惠金额"] or 0))
        fields["维修总金额"] = {"value": float(calculated), "confidence": 0.6, "inferred": True}


def extract_from_lines(lines):
    rows = cluster_rows(lines)
    fields = extract_fields(rows)
    labor, parts = parse_items(rows)
    repair_type = derive_repair_type(labor, parts) if (labor or parts) else None
    if not repair_type:
        label_type, label_conf = first_match(rows, r"(?:维修类型|维修类别)[ \t]*[:：]?[ \t]*(维修|保养|一般维修)")
        if label_type:
            repair_type = "维修" if label_type == "一般维修" else label_type
            fields["维修类型"] = {"value": repair_type, "confidence": round(label_conf, 3)}
        else:
            fields["维修类型"] = {"value": None, "confidence": 0.0}
    else:
        fields["维修类型"] = {"value": repair_type, "confidence": 0.9}
    in_date = fields["进厂日期"]["value"]
    out_date = fields["出厂日期"]["value"]
    if not in_date and out_date:
        fields["进厂日期"] = {"value": out_date, "confidence": 0.85}
        in_date = out_date
    elif not out_date and in_date:
        fields["出厂日期"] = {"value": in_date, "confidence": 0.85}
        out_date = in_date

    infer_total(fields, labor, parts)
    # OCR of a pink carbon copy sometimes misreads one digit of a year; align entry/exit dates.
    ref_date = out_date or in_date
    for key in ("进厂日期", "出厂日期"):
        item = fields.get(key) or {}
        item["value"] = align_date_year(item.get("value"), ref_date)
    raw_text = "\n".join(l["text"] for l in lines)
    return fields, labor, parts, build_checks(fields, labor, parts), raw_text


def quick_ok(fields, labor, parts, checks):
    def val(name):
        return (fields.get(name) or {}).get("value")

    if not val("车牌号") or not val("进厂日期") or val("维修总金额") is None:
        return False
    try:
        year = int(val("进厂日期")[:4])
    except (TypeError, ValueError):
        return False
    if not (2020 <= year <= 2027):
        return False
    if not labor and not parts:
        return False
    if not checks["ok"]:
        return False
    if val("工时费合计") is None or val("材料费合计") is None:
        return False
    return True


def align_date_year(date, reference):
    if not date or not reference or len(date) < 10 or len(reference) < 10:
        return date
    if date[:4] != reference[:4] and date[5:] == reference[5:]:
        return reference[:4] + date[4:]
    return date


def list_score(fields, items, fee_key):
    if not items:
        return -100.0
    total = sum(it.get("金额") or 0 for it in items)
    fee = (fields.get(fee_key) or {}).get("value")
    score = 0.0
    if fee is not None:
        score += 10 if abs(total - fee) <= 0.02 else -10
    score += len(items)
    score -= 5 * sum(1 for it in items if re.fullmatch(r"[\d.]+", it.get("名称") or ""))
    score += sum(len(it.get("名称") or "") for it in items) / 100.0
    return score


def merge_pass(base, alt):
    """base: (fields, labor, parts, checks, raw_text); alt: same."""
    b_fields, b_labor, b_parts, _b_checks, b_raw = base
    a_fields, a_labor, a_parts, _a_checks, a_raw = alt
    fields = {k: dict(v) for k, v in b_fields.items()}
    for name, item in a_fields.items():
        existing = fields.get(name, {})
        if (existing.get("value") in (None, "") or existing.get("inferred")) and (
            item.get("value") not in (None, "") and not item.get("inferred")
        ):
            fields[name] = dict(item)
    ref = (fields.get("出厂日期") or {}).get("value") or (fields.get("进厂日期") or {}).get("value")
    for key in ("进厂日期", "出厂日期"):
        item = fields.get(key) or {}
        item["value"] = align_date_year(item.get("value"), ref)
    if not (fields.get("进厂日期") or {}).get("value") and (fields.get("出厂日期") or {}).get("value"):
        fields["进厂日期"] = {"value": fields["出厂日期"]["value"], "confidence": 0.85}
    if not (fields.get("出厂日期") or {}).get("value") and (fields.get("进厂日期") or {}).get("value"):
        fields["出厂日期"] = {"value": fields["进厂日期"]["value"], "confidence": 0.85}
    labor = b_labor if list_score(fields, b_labor, "工时费合计") >= list_score(fields, a_labor, "工时费合计") else a_labor
    parts = b_parts if list_score(fields, b_parts, "材料费合计") >= list_score(fields, a_parts, "材料费合计") else a_parts
    repair_type = derive_repair_type(labor, parts) if (labor or parts) else None
    fields["维修类型"] = {"value": repair_type, "confidence": 0.9 if repair_type else 0.0}
    infer_total(fields, labor, parts)
    checks = build_checks(fields, labor, parts)
    raw_text = b_raw + "\n" + a_raw
    return fields, labor, parts, checks, raw_text


def _extract_document_v1(image_bytes):
    started = time.time()
    img = decode_image(image_bytes)
    if img is None:
        raise ValueError("无法解码图片，请上传 jpg/png 格式照片")
    enhanced = enhance(img)

    lines, _ = run_ocr(enhanced)
    primary = extract_from_lines(lines)
    result = primary
    passes = 1
    if not quick_ok(*primary[:4]):
        lines_raw, _ = run_ocr(img)
        secondary = extract_from_lines(lines_raw)
        result = merge_pass(secondary, primary)
        passes = 2

    fields, labor, parts, checks, raw_text = result
    return {
        "fields": fields,
        "labor": labor,
        "parts": parts,
        "checks": checks,
        "raw_text": raw_text[:20000],
        "passes": passes,
        "engine": "v1_rule_fallback",
        "elapsed": round(time.time() - started, 2),
    }


def extract_document(image_bytes):
    started = time.time()
    import traceback
    import llm_client
    import ocr_layout

    ocr_model_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "ocr")
    ocr = ocr_layout.run_ocr_pipeline(
        image_bytes,
        prefer_v5=True,
        model_dir=ocr_model_dir if os.path.isdir(ocr_model_dir) else None,
    )
    fallback_reason = ""
    if llm_client.is_available():
        try:
            res, passes = llm_client.extract_compact(ocr["layout_text"])
            return {
                "fields": res["fields"],
                "labor": res["labor"],
                "parts": res["parts"],
                "checks": res["checks"],
                "raw_text": ocr["layout_text"][:20000],
                "passes": passes,
                "engine": "qwen3_0.6b",
                "elapsed": round(time.time() - started, 2),
            }
        except Exception as exc:
            fallback_reason = str(exc)
            try:
                log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
                os.makedirs(log_dir, exist_ok=True)
                with open(os.path.join(log_dir, "app.log"), "a", encoding="utf-8") as fh:
                    fh.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] llm fallback: {traceback.format_exc()}\n")
            except Exception:
                pass
    else:
        fallback_reason = "未找到离线 AI 引擎或模型文件"

    v1_res = _extract_document_v1(image_bytes)
    v1_res["fallback_reason"] = fallback_reason
    return v1_res
