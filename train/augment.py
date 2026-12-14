"""Anti-overfitting data augmentation for vehicle repair order OCR -> compact JSON.

Expands ~160 verified real orders into thousands of diverse synthetic layouts so
Qwen3-0.6B learns semantics and cross-layout structure rather than memorizing shops.

Two augmentation families:
  1. Perturb real OCR layouts (preserving exact ground truth):
     - Random line drop of boilerplate/footer noise
     - Realistic OCR character confusion injection (更换<->更视, 结算<->结量, etc.)
     - Spacing/colon jitter, date format swaps, slight line-number offsets
  2. Synthesize brand-new repair shop templates from real items/entities:
     - Random header labels & shop names & plate/VIN/phone/mileage/dates
     - Random table styles: stacked (工时 then 配件), side-by-side (left工时 right配件),
       typed-column (材料费/人工费 prefix), shuffled column orders, optional 折扣/备注/班组 columns
     - Mathematically consistent random qty/price/amount/subtotals/totals
"""
from __future__ import annotations

import copy
import json
import random
import re
from typing import Any

from schema import (
    COMPACT_JSON_SCHEMA,
    PLATE_CHARS,
    SYSTEM_PROMPT,
    dumps_compact,
    full_to_compact,
)

OCR_CONFUSIONS = [
    ("更换", "更视"), ("更换", "更挨"), ("救援", "救授"), ("结算", "结量"),
    ("进厂", "进广"), ("出厂", "出广"), ("维修", "维悠"), ("配件", "配牛"),
    ("里程", "里呈"), ("数量", "数最"), ("单价", "单份"), ("合计", "合汁"),
    ("轴承", "轴永"), ("滤清器", "滤清嚣"), ("冷却液", "冷印液"),
]

SHOP_PREFIXES = [
    "上海", "深圳", "广州", "北京", "苏州", "杭州", "南京", "成都", "重庆", "武汉",
    "大连", "青岛", "宁波", "无锡", "合肥", "郑州", "西安", "天津", "长沙", "佛山",
]
SHOP_CORES = [
    "正昌", "东睿", "都市", "艺佳", "宏达", "顺通", "华兴", "联众", "安达", "恒远",
    "通达", "鑫源", "永盛", "瑞丰", "众诚", "凯旋", "昌盛", "博世", "康达", "金盾",
]
SHOP_SUFFIXES = [
    "汽车修理厂", "汽车维修站", "汽车服务站", "汽车保养厂",
    "汽车销售服务有限公司", "汽车维修服务有限公司", "机动车维修有限公司", "汽修中心",
]

CUST_NAMES = [
    "上海大田运输服务有限公司", "大田物流有限公司", "大田国际货运", "顺丰速运有限公司",
    "德邦物流股份有限公司", "中通快运有限公司", "华东干线物流有限公司", "安能物流有限公司",
]

VEHICLE_MODELS = [
    "东风", "DFH4180", "解放J6P", "江淮", "福田欧曼", "重汽豪沃", "陕汽德龙",
    "五十铃", "庆铃", "依维柯", "江铃顺达", "东风天锦", "乘龙H5",
]

PEOPLE_NAMES = [
    "范", "朱平平", "李韶", "莫总", "张伟", "王强", "刘洋", "陈敏", "赵刚", "周军", "吴涛", "冯建平",
]

UNITS = ["只", "个", "套", "桶", "件", "根", "瓶", "条", "升", "副", "对", "台", "块", "片", "组", "罐"]

LABOR_LABELS = ["维修项目", "作业项目", "维修项目名称", "项目内容", "工时项目"]
PARTS_LABELS = ["配件名称", "材料名称", "配件项目", "维修材料", "物料名称"]
OTHER_FEES = ["外出服务费用", "施救费", "外加工费", "辅料费", "过路费"]
DATE_LABELS_IN = ["进厂日期", "进厂时间", "报修时间", "接车日期", "送修日期", "开单日期", "维修日期", "维修时间", "日期"]
DATE_LABELS_OUT = ["出厂日期", "出厂时间", "完工时间", "完工日期", "交车日期", "提车日期", "结算日期", "结算时间"]
DATE_LABELS_SINGLE = ["日期", "维修日期", "维修时间", "结算日期", "结算时间", "开单日期", "进厂日期"]
PLATE_LABELS = ["车牌号码", "车牌号", "牌照号", "号牌"]
MILEAGE_LABELS = ["行驶里程", "进厂里程", "出厂里程", "里程数", "本次里程"]
ORD_LABELS = ["工单号码", "委托单号", "维修单号", "结算单号", "单号"]


def _fmt_date_variant(iso_date: str, rng: random.Random) -> str:
    y, m, d = iso_date.split("-")
    mi, di = str(int(m)), str(int(d))
    choice = rng.choice([
        f"{y}-{m}-{d}",
        f"{y}/{m}/{d}",
        f"{y}.{mi}.{di}",
        f"{y}{m}{d}",
        f"{y}-{m}-{d} {rng.randint(8,18):02d}:{rng.randint(0,59):02d}",
        f"{y}年{mi}月{di}日",
    ])
    return choice


def _fmt_num(val: float, rng: random.Random) -> str:
    if abs(val - round(val)) < 1e-6:
        if rng.random() < 0.45:
            return str(int(round(val)))
        if val >= 1000 and rng.random() < 0.4:
            return f"{val:,.2f}"
        return f"{val:.2f}"
    if val >= 1000 and rng.random() < 0.4:
        return f"{val:,.2f}"
    return f"{val:.2f}"


def perturb_real_layout(layout_text: str, rng: random.Random) -> str:
    """Create realistic OCR perturbation of a real layout without altering ground truth."""
    lines = layout_text.splitlines()
    out = []
    for ln in lines:
        m = re.match(r"^(\d+\|)(.*)$", ln)
        prefix, body = (m.group(1), m.group(2)) if m else ("", ln)

        # Occasionally inject realistic OCR typos on Chinese labels/words (not numbers!)
        if rng.random() < 0.18:
            src, dst = rng.choice(OCR_CONFUSIONS)
            if src in body:
                body = body.replace(src, dst, 1)

        # Occasionally drop/add colons or vary spaces between columns
        if rng.random() < 0.25:
            body = re.sub(r"[：:]", lambda _: rng.choice(["：", ":", " "]), body)
        if rng.random() < 0.30:
            body = re.sub(r" {2,}", lambda m2: " " * max(1, len(m2.group(0)) + rng.choice([-1, 0, 1])), body)

        # Occasionally change date separators in text
        if rng.random() < 0.35:
            sep = rng.choice(["-", "/", "."])
            body = re.sub(r"(\d{4})[-./](\d{1,2})[-./](\d{1,2})", rf"\1{sep}\2{sep}\3", body)

        out.append(prefix + body)

    # Occasionally drop 1 pure boilerplate footer line (clauses starting with 1./2./注/温馨提示)
    if len(out) > 12 and rng.random() < 0.35:
        boilerplate = [
            i for i, s in enumerate(out)
            if re.search(r"(温馨提示|保修期|客户签字|一式三联|自动放弃|回访确认)", s)
        ]
        if boilerplate:
            drop_i = rng.choice(boilerplate)
            out.pop(drop_i)
            # Re-number lines
            prefix_re = re.compile(r"^\d+\|")
            out = [f"{idx:02d}|{prefix_re.sub('', s)}" for idx, s in enumerate(out, start=1)]

    return "\n".join(out)


def _rand_plate(rng: random.Random) -> str:
    prov = rng.choice(PLATE_CHARS[:31])
    letter = rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ")
    alnum = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"
    tail_len = 6 if rng.random() < 0.15 else 5
    tail = "".join(rng.choice(alnum) for _ in range(tail_len))
    return prov + letter + tail


def _rand_date(rng: random.Random) -> str:
    y = rng.randint(2024, 2026)
    mo = rng.randint(1, 12)
    d = rng.randint(1, 28)
    return f"{y:04d}-{mo:02d}-{d:02d}"


def synthesize_order_from_pools(
    labor_pool: list[str],
    parts_pool: list[tuple[str, str | None]],
    rng: random.Random,
    style: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Synthesize a brand-new repair shop layout + matching compact ground-truth JSON."""
    shop = rng.choice(SHOP_PREFIXES) + rng.choice(SHOP_CORES) + rng.choice(SHOP_SUFFIXES)
    plate = _rand_plate(rng)
    d_in = _rand_date(rng)
    # Mix same-day repair and multi-day repair (0-3 days)
    if rng.random() < 0.7:
        d_out = d_in
    else:
        import datetime as _dt
        dt_in = _dt.date.fromisoformat(d_in)
        d_out = (dt_in + _dt.timedelta(days=rng.randint(1, 3))).isoformat()
    single_date_only = (d_in == d_out) and (rng.random() < 0.45)
    km = rng.randint(15000, 680000)
    model = rng.choice(VEHICLE_MODELS)
    cust = rng.choice(CUST_NAMES)
    sender = rng.choice(PEOPLE_NAMES) if rng.random() < 0.7 else None
    tel = (f"1{rng.choice('35789')}{rng.randint(100000000, 999999999)}"
           if rng.random() < 0.75 else f"021-{rng.randint(50000000, 69999999)}")
    ord_no = (f"{rng.choice(['WX', 'ASWL', 'Z', 'JS'])}{d_in.replace('-', '')}{rng.randint(1, 999):03d}"
              if rng.random() < 0.6 else None)
    maker = rng.choice(PEOPLE_NAMES) if rng.random() < 0.55 else None
    adv = rng.choice(PEOPLE_NAMES) if rng.random() < 0.45 else None
    pay_m = rng.choice(["挂账", "授信", "现金", "月结", "公账"]) if rng.random() < 0.45 else None

    # Sample labor & parts items with exact arithmetic
    n_lab = rng.randint(1, min(6, max(1, len(labor_pool))))
    n_prt = rng.randint(1, min(8, max(1, len(parts_pool))))

    if style is None:
        style = rng.choice([
            "stacked", "typed", "compact_header",
            "side_by_side_2col", "merged_category", "parts_first",
        ])

    disc_rate = rng.choice([0.8, 0.85, 0.9, 0.92, 0.95]) if (style != "merged_category" and rng.random() < 0.22) else 1.0
    disc_mode = None
    if disc_rate < 1.0:
        disc_mode = "row" if style in ("stacked", "compact_header", "parts_first") else "whole"

    lab_items = []
    lab_orig_a = []
    for _ in range(n_lab):
        name = rng.choice(labor_pool)
        q = rng.choice([0.5, 1, 1, 1, 1.5, 2, 3, 4, 6, 8])
        p = rng.choice([30, 35, 40, 50, 60, 80, 100, 120, 150, 200])
        orig_a = round(q * p, 2)
        a = round(orig_a * disc_rate, 2) if disc_rate < 1.0 else orig_a
        lab_orig_a.append(orig_a)
        item = {"n": name, "a": a}
        if disc_mode is not None or rng.random() < 0.8:
            item["q"] = q
            item["p"] = float(p)
        lab_items.append(item)

    prt_body_items = []
    prt_orig_a = []
    for _ in range(n_prt):
        name, unit = rng.choice(parts_pool)
        u = unit if (unit and rng.random() < 0.8) else (rng.choice(UNITS) if rng.random() < 0.5 else None)
        q = rng.choice([1, 1, 1, 2, 2, 3, 4, 6, 10])
        p = rng.choice([5, 10, 15, 25, 35, 45, 60, 65, 85, 120, 165, 210, 265, 380, 680, 1416])
        orig_a = round(q * p, 2)
        a = round(orig_a * disc_rate, 2) if disc_rate < 1.0 else orig_a
        prt_orig_a.append(orig_a)
        item = {"n": name, "q": q, "p": float(p), "a": a}
        if u:
            item["u"] = u
        prt_body_items.append(item)

    other_fee: tuple[str, float] | None = None
    prt_items = list(prt_body_items)
    if disc_rate == 1.0 and style not in ("merged_category", "side_by_side_2col") and rng.random() < 0.18:
        fee_name = rng.choice(OTHER_FEES)
        fee_amt = float(rng.choice([50, 80, 120, 180, 200, 280, 350]))
        other_fee = (fee_name, fee_amt)
        prt_items.append({"n": fee_name, "q": 1, "p": fee_amt, "a": fee_amt})

    f_lab = round(sum(x["a"] for x in lab_items), 2)
    prt_body_sum = round(sum(x["a"] for x in prt_body_items), 2)
    f_prt = round(sum(x["a"] for x in prt_items), 2)
    orig_f_lab = round(sum(lab_orig_a), 2)
    orig_f_prt = round(sum(prt_orig_a), 2)
    f_dis = round((orig_f_lab + orig_f_prt) - (f_lab + f_prt), 2) if disc_rate < 1.0 else 0.0
    f_tot = round(f_lab + f_prt, 2)

    all_names = " ".join([x["n"] for x in lab_items] + [x["n"] for x in prt_items])
    rtype = "保养" if re.search(r"(保养|机油|滤清|换油|打黄油)", all_names) else "维修"

    raw_lines: list[str] = []

    title_suffix = rng.choice(["维修结算单", "车辆维修清单", "汽车维修竣工结算单", "维修费用明细单"])
    if rng.random() < 0.5:
        raw_lines.append(f"          {shop}")
        raw_lines.append(f"            {title_suffix}")
    else:
        raw_lines.append(f"      {shop}{title_suffix}")

    sep = rng.choice(["：", ":", " "])
    # Include customer/sender/tel/adv/VIN/engine/chassis as realistic distractor text (excluded from target)
    hdr_pairs = [
        f"{rng.choice(PLATE_LABELS)}{sep}{plate}",
        f"{rng.choice(MILEAGE_LABELS)}{sep}{km}",
        f"{rng.choice(['车型', '车辆型号', '厂牌型号'])}{sep}{model}",
        f"{rng.choice(['托修方', '客户名称', '结算单位'])}{sep}{cust}",
        f"{rng.choice(['联系电话', '送修电话', '电话'])}{sep}{tel}",
    ]
    if single_date_only:
        hdr_pairs.append(f"{rng.choice(DATE_LABELS_SINGLE)}{sep}{_fmt_date_variant(d_in, rng)}")
    else:
        hdr_pairs.append(f"{rng.choice(DATE_LABELS_IN)}{sep}{_fmt_date_variant(d_in, rng)}")
        hdr_pairs.append(f"{rng.choice(DATE_LABELS_OUT)}{sep}{_fmt_date_variant(d_out, rng)}")
    if rng.random() < 0.4:
        fake_vin = "LGA" + "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ0123456789") for _ in range(14))
        hdr_pairs.append(f"{rng.choice(['车架号', 'VIN码', '底盘号'])}{sep}{fake_vin}")
    if rng.random() < 0.4:
        hdr_pairs.append(f"发动机号{sep}{rng.randint(10000000, 99999999)}")
    if ord_no:
        hdr_pairs.append(f"{rng.choice(ORD_LABELS)}{sep}{ord_no}")
    if sender:
        hdr_pairs.append(f"{rng.choice(['送修人', '联系人'])}{sep}{sender}")
    if pay_m:
        hdr_pairs.append(f"结算方式{sep}{pay_m}")
    if adv:
        hdr_pairs.append(f"服务顾问{sep}{adv}")

    rng.shuffle(hdr_pairs)
    for i in range(0, len(hdr_pairs), rng.choice([2, 3])):
        raw_lines.append("    ".join(hdr_pairs[i : i + 3]))

    def _fmt_qp(q_val: float, p_val: float) -> str:
        q_s = _fmt_num(q_val, rng)
        p_s = _fmt_num(p_val, rng)
        if disc_mode is None and abs(q_val - 1.0) < 1e-6 and rng.random() < 0.15:
            return f"1{p_s}"
        return f"{q_s}  {p_s}"

    def _emit_labor_block(col_order: str) -> None:
        raw_lines.append(rng.choice(["【工时费用】", "一、工时费：", "维修项目明细", "表五 工时费"]))
        if disc_mode == "row":
            raw_lines.append(f"序号  {rng.choice(LABOR_LABELS)}    工时    单价    总金额    折扣    实收金额")
            for idx, (it, orig_a) in enumerate(zip(lab_items, lab_orig_a), start=1):
                disc_amt = round(orig_a - it["a"], 2)
                raw_lines.append(
                    f"{idx}  {it['n']}    {_fmt_num(it['q'], rng)}  {_fmt_num(it['p'], rng)}  "
                    f"{orig_a:.2f}  {disc_amt:.2f}  {it['a']:.2f}"
                )
            raw_lines.append(f"工时合计：{orig_f_lab:.2f}    折扣：{orig_f_lab - f_lab:.2f}    实收合计：{f_lab:.2f}")
            return
        if col_order == "q_p_a":
            raw_lines.append(f"序号  {rng.choice(LABOR_LABELS)}    工时    单价    金额")
        else:
            raw_lines.append(f"序号  {rng.choice(LABOR_LABELS)}    单价    工时    折扣    金额小计")
        for idx, it in enumerate(lab_items, start=1):
            if "q" in it and "p" in it:
                if col_order == "q_p_a":
                    raw_lines.append(
                        f"{idx}  {it['n']}    {_fmt_qp(it['q'], it['p'])}  "
                        f"{_fmt_num(it['a'], rng)}"
                    )
                else:
                    raw_lines.append(
                        f"{idx}  {it['n']}    {_fmt_num(it['p'], rng)}  {_fmt_num(it['q'], rng)}  "
                        f"1.00  {_fmt_num(it['a'], rng)}"
                    )
            else:
                raw_lines.append(f"{idx}  {it['n']}    {_fmt_num(it['a'], rng)}")
        shown_lab = orig_f_lab if disc_mode == "whole" else f_lab
        raw_lines.append(f"{rng.choice(['工时费合计', '维修工时合计', '工时费合计金额'])}{sep}{_fmt_num(shown_lab, rng)}")

    def _emit_parts_block(col_order: str) -> None:
        raw_lines.append(rng.choice(["【配件费用】", "二、材料费：", "配件明细", "表四 材料费"]))
        if disc_mode == "row":
            raw_lines.append(f"序号  {rng.choice(PARTS_LABELS)}    单位    数量    单价    总金额    折扣    实收金额")
            for idx, (it, orig_a) in enumerate(zip(prt_body_items, prt_orig_a), start=1):
                u_s = it.get("u") or ""
                disc_amt = round(orig_a - it["a"], 2)
                raw_lines.append(
                    f"{idx}  {it['n']}  {u_s}  {_fmt_num(it['q'], rng)}  {_fmt_num(it['p'], rng)}  "
                    f"{orig_a:.2f}  {disc_amt:.2f}  {it['a']:.2f}"
                )
            raw_lines.append(f"配件合计：{orig_f_prt:.2f}    折扣：{orig_f_prt - f_prt:.2f}    实收合计：{f_prt:.2f}")
            return
        if col_order == "q_p_a":
            raw_lines.append(f"序号  {rng.choice(PARTS_LABELS)}    单位    数量    单价    金额")
        else:
            raw_lines.append(f"序号  {rng.choice(PARTS_LABELS)}    单位    单价    数量    折扣    金额小计")
        for idx, it in enumerate(prt_body_items, start=1):
            u_s = it.get("u") or ""
            if col_order == "q_p_a":
                raw_lines.append(
                    f"{idx}  {it['n']}  {u_s}  {_fmt_qp(it['q'], it['p'])}  {_fmt_num(it['a'], rng)}"
                )
            else:
                raw_lines.append(
                    f"{idx}  {it['n']}  {u_s}  {_fmt_num(it['p'], rng)}  {_fmt_num(it['q'], rng)}  "
                    f"1.00  {_fmt_num(it['a'], rng)}"
                )
        shown_prt = orig_f_prt if disc_mode == "whole" else prt_body_sum
        raw_lines.append(f"{rng.choice(['配件材料合计', '材料费合计', '材料费合计金额'])}{sep}{_fmt_num(shown_prt, rng)}")

    # Render tables according to style
    if style == "typed":
        raw_lines.append("类别    项目/配件名称    单位    数量    单价    含税金额")
        for it, orig_a in zip(lab_items, lab_orig_a):
            q_s = _fmt_num(it["q"], rng) if "q" in it else ""
            p_s = _fmt_num(it["p"], rng) if "p" in it else ""
            shown_a = orig_a if disc_mode == "whole" else it["a"]
            raw_lines.append(f"人工费  {it['n']}    小时  {q_s}  {p_s}  {_fmt_num(shown_a, rng)}")
        for it, orig_a in zip(prt_body_items, prt_orig_a):
            shown_a = orig_a if disc_mode == "whole" else it["a"]
            raw_lines.append(
                f"材料费  {it['n']}  {it.get('u') or ''}  {_fmt_qp(it['q'], it['p'])}  {_fmt_num(shown_a, rng)}"
            )
    elif style == "merged_category":
        # Matches 5原图.jpg: vertically merged 材料费 / 人工费 cell only appears once mid-section
        raw_lines.append("序号    名称    数量    含税单价    含税金额")
        mid_p = len(prt_body_items) // 2
        for idx, it in enumerate(prt_body_items, start=1):
            tag = "材料费  " if idx - 1 == mid_p else ""
            raw_lines.append(
                f"{idx}  {tag}{it['n']}  {_fmt_qp(it['q'], it['p'])}  {_fmt_num(it['a'], rng)}"
            )
        mid_l = len(lab_items) // 2
        base_idx = len(prt_body_items)
        for idx, it in enumerate(lab_items, start=1):
            tag = "人工费  " if idx - 1 == mid_l else ""
            q_v = it.get("q", 1)
            p_v = it.get("p", it["a"])
            raw_lines.append(f"{base_idx + idx}  {tag}{it['n']}  {_fmt_qp(q_v, p_v)}  {_fmt_num(it['a'], rng)}")
        raw_lines.append(f"合计金额  {_fmt_num(f_tot, rng)}")
    elif style == "side_by_side_2col":
        # Matches 3原图.jpg: 2 items per horizontal row in both tables
        raw_lines.append("维修项目")
        raw_lines.append("序号  项目名称  数量  工时  金额    序号  项目名称  数量  工时  金额")
        for i in range(0, len(lab_items), 2):
            l1 = lab_items[i]
            a1 = lab_orig_a[i] if disc_mode == "whole" else l1["a"]
            q1 = _fmt_num(l1.get("q", 1), rng)
            left = f"{i + 1}  {l1['n']}  {q1}  {_fmt_num(a1, rng)}"
            if i + 1 < len(lab_items):
                l2 = lab_items[i + 1]
                a2 = lab_orig_a[i + 1] if disc_mode == "whole" else l2["a"]
                q2 = _fmt_num(l2.get("q", 1), rng)
                right = f"    {i + 2}  {l2['n']}  {q2}  {_fmt_num(a2, rng)}"
            else:
                right = ""
            raw_lines.append(left + right)
        raw_lines.append(f"工时费合计：{(orig_f_lab if disc_mode == 'whole' else f_lab):.2f}元")

        raw_lines.append("领料项目")
        raw_lines.append("序号  货品名称  单位  数量  单价  金额    序号  货品名称  单位  数量  单价  金额")
        for i in range(0, len(prt_body_items), 2):
            p1 = prt_body_items[i]
            a1 = prt_orig_a[i] if disc_mode == "whole" else p1["a"]
            u1 = p1.get("u") or ""
            left = f"{i + 1}  {p1['n']}  {u1}  {_fmt_num(p1['q'], rng)}  {_fmt_num(p1['p'], rng)}  {_fmt_num(a1, rng)}"
            if i + 1 < len(prt_body_items):
                p2 = prt_body_items[i + 1]
                a2 = prt_orig_a[i + 1] if disc_mode == "whole" else p2["a"]
                u2 = p2.get("u") or ""
                right = (
                    f"    {i + 2}  {p2['n']}  {u2}  {_fmt_num(p2['q'], rng)}  "
                    f"{_fmt_num(p2['p'], rng)}  {_fmt_num(a2, rng)}"
                )
            else:
                right = ""
            raw_lines.append(left + right)
        raw_lines.append(f"材料费合计：{(orig_f_prt if disc_mode == 'whole' else prt_body_sum):.2f}元")
    elif style == "parts_first":
        # Matches 2原图.jpg: top summary table, then 材料费 table, then 工时费 table
        raw_lines.append("表一 维修费用结算表")
        raw_lines.append(f"1  材料费  {_fmt_num(orig_f_prt if disc_mode == 'whole' else prt_body_sum, rng)}")
        raw_lines.append(f"2  工时费  {_fmt_num(orig_f_lab if disc_mode == 'whole' else f_lab, rng)}")
        if other_fee:
            raw_lines.append(f"3  {other_fee[0]}  {_fmt_num(other_fee[1], rng)}")
        raw_lines.append(f"合计金额  {_fmt_num(f_tot, rng)}")
        col_order = rng.choice(["q_p_a", "p_q_disc_a"])
        _emit_parts_block(col_order)
        _emit_labor_block(col_order)
    else:
        col_order = rng.choice(["q_p_a", "p_q_disc_a"])
        _emit_labor_block(col_order)
        _emit_parts_block(col_order)

    # Optional other-fee block or summary line
    other_in_summary = False
    if other_fee:
        if style != "parts_first" and rng.random() < 0.6:
            raw_lines.append("【其他费用】")
            raw_lines.append("序号    费用名称    费用金额")
            raw_lines.append(f"1    {other_fee[0]}    {_fmt_num(other_fee[1], rng)}")
        else:
            other_in_summary = True

    # Totals & footer
    if style != "merged_category":
        tot_parts = []
        if disc_mode == "row":
            tot_parts.append(f"工时费合计{sep}{_fmt_num(orig_f_lab, rng)}")
            tot_parts.append(f"材料费合计{sep}{_fmt_num(orig_f_prt, rng)}")
            tot_parts.append(f"优惠合计{sep}{_fmt_num(f_dis, rng)}")
        elif disc_mode == "whole":
            pct_str = f"{disc_rate * 10:.1f}".rstrip("0").rstrip(".")
            raw_lines.append(f"{pct_str}折应收    工时{sep}{f_lab:.2f}    配件{sep}{f_prt:.2f}")
        elif style == "typed":
            tot_parts.append(f"工时费合计{sep}{_fmt_num(f_lab, rng)}")
            tot_parts.append(f"材料费合计{sep}{_fmt_num(prt_body_sum, rng)}")
        if other_in_summary and other_fee:
            tot_parts.append(f"{other_fee[0]}{sep}{_fmt_num(other_fee[1], rng)}")
        tot_parts.append(f"{rng.choice(['维修总金额', '应付合计', '总计金额', '合计金额'])}{sep}{_fmt_num(f_tot, rng)}")
        raw_lines.append("    ".join(tot_parts))
    if maker:
        raw_lines.append(f"制单人{sep}{maker}    客户签字：")

    # Apply light OCR noise to synthetic text
    layout = "\n".join(f"{i:02d}|{ln}" for i, ln in enumerate(raw_lines, start=1))
    if rng.random() < 0.4:
        layout = perturb_real_layout(layout, rng)

    compact: dict[str, Any] = {
        "plate": plate,
        "shop": shop,
        "d_in": d_in,
        "d_out": d_out,
        "rtype": rtype,
        "km": km,
        "f_lab": f_lab,
        "f_prt": f_prt,
        "f_tot": f_tot,
        "lab": lab_items,
        "prt": prt_items,
    }

    return layout, compact


def build_training_jsonl(
    real_records: list[dict[str, Any]],
    out_path: str,
    real_repeats: int = 3,
    perturb_per_real: int = 5,
    synthetic_count: int = 1200,
    seed: int = 42,
) -> int:
    """Build ChatML SFT dataset from verified real records (train split only!)."""
    rng = random.Random(seed)
    labor_pool: list[str] = []
    parts_pool: list[tuple[str, str | None]] = []

    for rec in real_records:
        comp = rec.get("compact") or full_to_compact(rec["label"])
        for it in comp.get("lab") or []:
            if it.get("n"):
                labor_pool.append(it["n"])
        for it in comp.get("prt") or []:
            if it.get("n"):
                parts_pool.append((it["n"], it.get("u")))

    # Seed default automotive items if real pool is still tiny
    if len(labor_pool) < 5:
        labor_pool.extend([
            "拆装轮毂", "防护栏电焊", "车门铰链电焊", "更换尿素液位传感器",
            "外出救援", "更换刹车片", "四轮定位", "更换机油机滤", "电路检修", "更换大王销",
        ])
    if len(parts_pool) < 5:
        parts_pool.extend([
            ("后轮毂油封", "只"), ("半轴油封", "只"), ("黄油", "桶"),
            ("发动机冷却液", "桶"), ("液位温度传感器", "个"), ("方向机主销", "套"),
            ("主销轴承", "只"), ("机油滤清器", "个"), ("柴滤", "个"), ("刹车片", "副"),
        ])

    samples: list[dict[str, Any]] = []

    def add_sample(layout_text: str, compact_obj: dict[str, Any], source: str) -> None:
        samples.append({
            "source": source,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": layout_text},
                {"role": "assistant", "content": dumps_compact(compact_obj)},
            ],
        })

    for rec in real_records:
        comp = rec.get("compact") or full_to_compact(rec["label"])
        layout = rec["layout_text"]
        for _ in range(real_repeats):
            add_sample(layout, comp, f"real:{rec.get('image', '')}")
        for _ in range(perturb_per_real):
            add_sample(perturb_real_layout(layout, rng), comp, f"perturb:{rec.get('image', '')}")

    for i in range(synthetic_count):
        syn_layout, syn_comp = synthesize_order_from_pools(labor_pool, parts_pool, rng)
        add_sample(syn_layout, syn_comp, f"synth:{i}")

    rng.shuffle(samples)
    with open(out_path, "w", encoding="utf-8") as fh:
        for row in samples:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(samples)
