"""Validate repair orders before producing an SRM workbook."""

import re
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

DATE_FIELDS = ("进厂日期", "出厂日期")
MONEY_FIELDS = ("工时费合计", "材料费合计", "维修总金额")
NUMERIC_FIELDS = ("行驶里程", *MONEY_FIELDS)
DETAIL_FIELDS = {
    "labor": ("名称", "工时数量", "工时单价", "金额"),
    "parts": ("名称", "单位", "数量", "单价", "金额"),
}
CENT = Decimal("0.01")


class OrderValidationError(ValueError):
    pass


def blank(value):
    return value is None or (isinstance(value, str) and not value.strip())


def number(value):
    if isinstance(value, bool) or blank(value):
        return None
    text = str(value).strip()
    if isinstance(value, str) and not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", text):
        return None
    try:
        amount = Decimal(text)
        return amount if amount.is_finite() and abs(amount) <= 1_000_000_000_000 else None
    except InvalidOperation:
        return None


def money(value):
    amount = number(value)
    return None if amount is None else amount.quantize(CENT, rounding=ROUND_HALF_UP)


def amount_check(fields, labor, parts):
    sums = [sum((value for row in rows if (value := money(row.get("金额"))) is not None), Decimal("0"))
            for rows in (labor, parts)]
    declared = [money(fields.get(key)) for key in MONEY_FIELDS[:3]]
    warnings = []
    for label, rows, actual, subtotal in zip(("工时", "配件"), (labor, parts), sums, declared):
        if subtotal is not None and abs(actual - subtotal) > CENT:
            if rows:
                warnings.append(f"{label}明细合计 {actual:.2f} 元与单据{label}费 {subtotal:.2f} 元不一致")
            else:
                warnings.append(f"单据{label}费为 {subtotal:.2f} 元，缺少对应的{label}明细")

    total = declared[2]
    has_components = (any(value is not None for value in declared[:2])
                      or any(money(row.get("金额")) is not None for row in (*labor, *parts)))
    if total is not None and has_components:
        labor_fee, parts_fee = [actual if subtotal is None else subtotal for actual, subtotal in zip(sums, declared)]
        expected = labor_fee + parts_fee
        if abs(total - expected) > CENT:
            warnings.append(f"维修总金额 {total:.2f} 元与工时费+配件费合计 {expected:.2f} 元不一致")
    return {
        "labor_sum": float(sums[0]), "parts_sum": float(sums[1]),
        "declared_labor": fields.get("工时费合计"), "declared_parts": fields.get("材料费合计"),
        "declared_total": fields.get("维修总金额"), "ok": not warnings, "warnings": warnings,
    }


def checked_orders(orders):
    """Remove placeholder rows and report all invalid orders with their file names."""
    if not isinstance(orders, list) or not orders:
        raise OrderValidationError("没有可导出的单据")
    cleaned = []
    errors = []
    for index, order in enumerate(orders, start=1):
        if not isinstance(order, dict) or not isinstance(order.get("fields"), dict):
            errors.append(f"第 {index} 张单据格式无效")
            continue
        fields = order["fields"]
        issues = []
        for key in ("车牌号", "进厂日期", "维修总金额"):
            if blank(fields.get(key)):
                issues.append(f"{key}必填")
        plate = fields.get("车牌号")
        if not blank(plate) and not isinstance(plate, str):
            issues.append("车牌号必须是文本")
        for key in DATE_FIELDS:
            value = fields.get(key)
            if blank(value):
                continue
            try:
                parsed = date.fromisoformat(str(value))
                if parsed.year < 1000 or parsed.isoformat() != value:
                    raise ValueError
            except ValueError:
                issues.append(f"{key}无效")
        for key in NUMERIC_FIELDS:
            if not blank(fields.get(key)) and number(fields[key]) is None:
                issues.append(f"{key}必须是有效数字")
        details = {}
        for kind, keys in DETAIL_FIELDS.items():
            rows = order.get(kind, [])
            label = "工时" if kind == "labor" else "配件"
            if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                issues.append(f"{label}明细格式无效")
                rows = []
            details[kind] = [row for row in rows if any(not blank(row.get(key)) for key in keys)]
            for row_index, row in enumerate(details[kind], start=1):
                for key in keys:
                    if key not in ("名称", "单位") and not blank(row.get(key)) and number(row[key]) is None:
                        issues.append(f"{label}第 {row_index} 行的{key}必须是有效数字")
        if not details["labor"] and not details["parts"]:
            issues.append("没有工时或配件明细，请补录")
        issues.extend(amount_check(fields, **details)["warnings"])
        if issues:
            errors.append(f"第 {index} 张（{order.get('file') or '未命名'}）：{'；'.join(issues)}")
        cleaned.append({**order, **details})
    if errors:
        raise OrderValidationError("\n".join(errors))
    return cleaned
