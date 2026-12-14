"""Build the SRM import workbook.

Column layout mirrors the SRM entry form the customer uses:
  基础信息(车牌号/产品公司/产品站点/车辆属性/维修厂名称/进厂日期/出厂日期/维修类型/进厂维修里程)
  工时费用(维修项目/数量/单价/金额)
  配件费用(配件名称/配件单位/数量/配件单价/金额)
  总维修费(工时费/配件费/总维修费/税率/不含税额)
  附件(维修记录单) + 单据辅助字段 + 创建/修改信息
One row per labour or part line; order-level fields repeat on every row.
"""
import datetime as dt
import io

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from validation import checked_orders, money, number

HEADERS = [
    # ---- 单据标识 ----
    "单据编号",
    # ---- 基础信息 ----
    "车牌号", "维修厂名称", "进厂日期", "出厂日期", "维修类型", "进厂维修里程",
    # ---- 工时费用 ----
    "维修项目", "数量(小时)", "工时单价(元)", "工时金额(元)",
    # ---- 配件费用 ----
    "配件名称", "配件单位", "数量", "配件单价(元)", "配件金额(元)",
    # ---- 总维修费 ----
    "工时费", "配件费", "总维修费",
    # ---- 追溯 ----
    "原始图片文件名",
]
WIDTHS = [
    20,
    12, 26, 11, 11, 8, 13,
    20, 10, 11, 11,
    22, 9, 8, 11, 11,
    10, 10, 10,
    28,
]

DEFAULT_SETTINGS = {
    "维修类型默认": "维修",
    "配件单位默认": "",
}


def fmt_money(value):
    amount = money(value)
    return None if amount is None else f"{amount:.2f}"


def to_num(value):
    return number(value)


def fmt_qty(value):
    if value in (None, ""):
        return None
    f = to_num(value)
    if f is None:
        return None
    if abs(f - round(f)) < 0.005:
        return str(int(round(f)))
    return f"{f:.2f}".rstrip("0").rstrip(".")


def fmt_int(value):
    f = to_num(value)
    return None if f is None else str(int(round(f)))


def now_stamp():
    now = dt.datetime.now()
    return f"{now.year}/{now.month}/{now.day} {now:%H:%M:%S}"


def build_rows(orders, settings):
    config = dict(DEFAULT_SETTINGS)
    config.update(settings or {})
    batch_stamp = dt.datetime.now().strftime("%Y%m%d%H%M")
    rows = []
    for order_idx, order in enumerate(orders, start=1):
        fields = order.get("fields") or {}
        doc_id = f"WX{batch_stamp}-{order_idx:03d}"
        file_name = order.get("file") or ""

        labor_items = order.get("labor") or []
        part_items = order.get("parts") or []

        base = {
            "单据编号": doc_id,
            "车牌号": fields.get("车牌号"),
            "维修厂名称": fields.get("维修企业") or fields.get("维修厂名称"),
            "进厂日期": fields.get("进厂日期"),
            "出厂日期": fields.get("出厂日期"),
            "维修类型": fields.get("维修类型") or config.get("维修类型默认") or "维修",
            "进厂维修里程": fmt_int(fields.get("行驶里程")),
            "工时费": fmt_money(fields.get("工时费合计")),
            "配件费": fmt_money(fields.get("材料费合计")),
            "总维修费": fmt_money(fields.get("维修总金额")),
            "原始图片文件名": file_name,
        }
        for item in labor_items:
            row = dict(base)
            row.update(
                {
                    "维修项目": item.get("名称"),
                    "数量(小时)": fmt_qty(item.get("工时数量", item.get("数量"))),
                    "工时单价(元)": fmt_money(item.get("工时单价", item.get("单价"))),
                    "工时金额(元)": fmt_money(item.get("金额")),
                }
            )
            rows.append(row)
        for item in part_items:
            row = dict(base)
            row.update(
                {
                    "配件名称": item.get("名称"),
                    "配件单位": item.get("单位") or (config.get("配件单位默认") or None),
                    "数量": fmt_qty(item.get("数量")),
                    "配件单价(元)": fmt_money(item.get("单价")),
                    "配件金额(元)": fmt_money(item.get("金额")),
                }
            )
            rows.append(row)
    return rows


def build_workbook(orders, settings):
    rows = build_rows(checked_orders(orders), settings)
    wb = Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    for idx, (header, width) in enumerate(zip(HEADERS, WIDTHS), start=1):
        cell = ws.cell(row=1, column=idx, value=header)
        cell.font = Font(name="等线", size=11)
        ws.column_dimensions[get_column_letter(idx)].width = width
    for r, row in enumerate(rows, start=2):
        for c, header in enumerate(HEADERS, start=1):
            value = row.get(header)
            cell = ws.cell(row=r, column=c, value=value if value not in (None, "") else None)
            cell.font = Font(name="等线", size=11)
    stream = io.BytesIO()
    wb.save(stream)
    return stream.getvalue(), len(rows)


def export_name(count):
    now = dt.datetime.now()
    return f"车辆维修信息_{now:%Y%m%d-%H%M}_共{count}张.xlsx"
