"""Image preprocessing, PP-OCRv5/v4 runner, deskewing, and adaptive layout serialization.

Fixes v1.x bottlenecks:
1. EXIF orientation handling (phone photos rotated 90/270 deg).
2. Resolution normalization (long side capped to 2200px).
3. Red-stamp & pink-carbon-copy suppression via Red-channel extraction.
4. Polygon-angle skew estimation + coordinate deskewing (and image deskew for >4 deg tilt).
5. Adaptive row clustering tolerance (median box height * 0.52 instead of fixed 14px).
6. Compact column-aligned layout text for Qwen3-0.6B extraction.
"""
from __future__ import annotations

import io
import math
import os
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


def decode_image(image_bytes: bytes) -> np.ndarray | None:
    """Decode bytes honoring EXIF orientation and return BGR uint8 array."""
    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        rgb = np.array(pil_img)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def resize_long_side(img_bgr: np.ndarray, max_side: int = 2200) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return img_bgr
    scale = max_side / float(long_side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def red_stamp_ratio(img_bgr: np.ndarray) -> float:
    """Estimate fraction of red/pink pixels (stamps or pink carbon copies)."""
    small = cv2.resize(img_bgr, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red_mask = ((h <= 18) | (h >= 162)) & (s >= 40) & (v >= 60)
    return float(np.mean(red_mask))


def suppress_red_and_enhance(img_bgr: np.ndarray) -> np.ndarray:
    """Suppress red stamps and pink carbon-copy tint while keeping dark ink sharp.

    Physics: red stamps and pink paper have high Red channel values (bright in R),
    while black/blue/carbon ink stays dark in R. Using R-channel + local illumination
    normalization cleanly wipes red stamps without erasing overlapping printed text.
    """
    b, g, r = cv2.split(img_bgr)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    r_diff = r.astype(np.int16) - np.minimum(g, b).astype(np.int16)
    red_mask = ((h <= 22) | (h >= 158)) & (s >= 28) & (v >= 45) & (r_diff >= 25)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Blend R channel strongly wherever red/pink ink or pink carbon background appears
    ratio = float(np.mean(red_mask))
    if ratio > 0.15:
        # Pink carbon-copy paper: use R channel globally for uniform contrast
        base = r
    elif ratio > 0.002:
        # White paper with red stamp(s): replace red pixels with R channel (dilated slightly)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask_u8 = cv2.dilate(red_mask.astype(np.uint8) * 255, kernel, iterations=1)
        mask_f = cv2.GaussianBlur(mask_u8, (5, 5), 0).astype(np.float32) / 255.0
        base = np.clip(gray * (1.0 - mask_f) + r * mask_f, 0, 255).astype(np.uint8)
    else:
        base = gray

    # Gentle background shading normalization + CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(base)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def rotate_image(img_bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_v = abs(mat[0, 0])
    sin_v = abs(mat[0, 1])
    new_w = int(h * sin_v + w * cos_v)
    new_h = int(h * cos_v + w * sin_v)
    mat[0, 2] += (new_w / 2.0) - center[0]
    mat[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(
        img_bgr, mat, (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def prepare_vlm_jpeg(image_bytes: bytes, rotated_deg: int = 0, max_side: int = 1568) -> bytes:
    """Decode honoring EXIF, apply detected 90/180/270 orientation, resize, and encode JPEG."""
    img = decode_image(image_bytes)
    if img is None:
        return image_bytes
    if rotated_deg == 270:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotated_deg == 90:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif rotated_deg == 180:
        img = cv2.rotate(img, cv2.ROTATE_180)
    img = resize_long_side(img, max_side=max_side)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return bytes(buf) if ok else image_bytes


# ------------------------------------------------------------------ OCR Engine
_ocr_engine = None
_ocr_backend = None


def get_ocr_engine(prefer_v5: bool = True, model_dir: str | None = None):
    """Initialize RapidOCR (PP-OCRv5 preferred, fallback to rapidocr_onnxruntime v4)."""
    global _ocr_engine, _ocr_backend
    if _ocr_engine is not None:
        return _ocr_engine, _ocr_backend

    if prefer_v5:
        try:
            from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR

            params: dict[str, Any] = {
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Det.lang_type": LangDet.CH,
                "Det.model_type": ModelType.MOBILE,
                "Det.ocr_version": OCRVersion.PPOCRV5,
                "Det.box_thresh": 0.40,
                "Det.unclip_ratio": 1.45,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Rec.lang_type": LangRec.CH,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
            }
            if model_dir:
                det_p = os.path.join(model_dir, "ch_PP-OCRv5_det_mobile.onnx")
                rec_p = os.path.join(model_dir, "ch_PP-OCRv5_rec_mobile.onnx")
                cls_p = os.path.join(model_dir, "ch_ppocr_mobile_v2.0_cls_mobile.onnx")
                if os.path.isfile(det_p):
                    params["Det.model_path"] = det_p
                if os.path.isfile(rec_p):
                    params["Rec.model_path"] = rec_p
                if os.path.isfile(cls_p):
                    params["Cls.model_path"] = cls_p
            _ocr_engine = RapidOCR(params=params)
            _ocr_backend = "rapidocr_v5"
            return _ocr_engine, _ocr_backend
        except Exception:
            pass

    from rapidocr_onnxruntime import RapidOCR as RapidOCRV4

    _ocr_engine = RapidOCRV4()
    _ocr_backend = "rapidocr_v4"
    return _ocr_engine, _ocr_backend


def _parse_ocr_output(raw_res: Any, backend: str) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    if backend == "rapidocr_v5":
        boxes = getattr(raw_res, "boxes", None)
        txts = getattr(raw_res, "txts", None)
        scores = getattr(raw_res, "scores", None)
        if boxes is None or txts is None or scores is None:
            return lines
        items = zip(boxes, txts, scores)
    else:
        result = raw_res[0] if isinstance(raw_res, tuple) else raw_res
        if not result:
            return lines
        items = ((it[0], it[1], it[2]) for it in result)

    for box, text, score in items:
        text_s = str(text).strip()
        if not text_s:
            continue
        pts = [[float(p[0]), float(p[1])] for p in box]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        lines.append({
            "text": text_s,
            "score": float(score),
            "box": pts,
            "x0": min(xs),
            "y0": min(ys),
            "x1": max(xs),
            "y1": max(ys),
            "cx": (min(xs) + max(xs)) / 2.0,
            "cy": (min(ys) + max(ys)) / 2.0,
            "h": max(1.0, max(ys) - min(ys)),
            "w": max(1.0, max(xs) - min(xs)),
        })
    return lines


def estimate_skew_deg(lines: list[dict[str, Any]]) -> float:
    """Estimate document tilt angle (degrees) from wide OCR box top edges."""
    angles: list[tuple[float, float]] = []
    for ln in lines:
        pts = ln.get("box")
        if not pts or len(pts) < 4:
            continue
        dx = pts[1][0] - pts[0][0]
        dy = pts[1][1] - pts[0][1]
        length = math.hypot(dx, dy)
        if length < max(40.0, ln["h"] * 2.5):
            continue
        deg = math.degrees(math.atan2(dy, dx))
        if -25.0 <= deg <= 25.0:
            angles.append((deg, length))
    if len(angles) < 3:
        return 0.0
    angles.sort(key=lambda t: t[0])
    total_w = sum(w for _, w in angles)
    acc = 0.0
    for deg, w in angles:
        acc += w
        if acc >= total_w * 0.5:
            return deg
    return 0.0


_HDR_RE = re.compile(r"(结算单|维修清单|维修单|汽车维修|修理厂|有限公司|车牌|客户信息)")
_FTR_RE = re.compile(r"(合计|总计|实付|大写|签字|签名|收银|温馨提示)")


def _upright_score(lines: list[dict[str, Any]], img_h: int) -> float:
    if not lines:
        return -1.0
    total_chars = sum(len(ln["text"]) for ln in lines)
    mean_score = sum(ln["score"] for ln in lines) / len(lines)
    mid = img_h * 0.5
    bonus = 0.0
    for ln in lines:
        txt = ln["text"]
        if _HDR_RE.search(txt):
            bonus += 25.0 if ln["cy"] < mid else -25.0
        if _FTR_RE.search(txt):
            bonus += 25.0 if ln["cy"] > mid else -25.0
    return mean_score * total_chars + bonus


def _hdr_ftr_inverted(lines: list[dict[str, Any]], img_h: int) -> bool:
    mid = img_h * 0.5
    hdr_top = sum(1 for ln in lines if _HDR_RE.search(ln["text"]) and ln["cy"] < mid)
    hdr_bot = sum(1 for ln in lines if _HDR_RE.search(ln["text"]) and ln["cy"] >= mid)
    ftr_top = sum(1 for ln in lines if _FTR_RE.search(ln["text"]) and ln["cy"] < mid)
    ftr_bot = sum(1 for ln in lines if _FTR_RE.search(ln["text"]) and ln["cy"] >= mid)
    return (hdr_bot > hdr_top) and (ftr_top > ftr_bot)


def _detect_and_fix_90_180(
    proc: np.ndarray,
    lines: list[dict[str, Any]],
    engine: Any,
    backend: str,
) -> tuple[np.ndarray, list[dict[str, Any]], int]:
    """Detect rotated (90/180/270 deg) photos lacking EXIF orientation tags."""
    if not lines:
        return proc, lines, 0

    elongated = [ln for ln in lines if max(ln["w"], ln["h"]) / max(1.0, min(ln["w"], ln["h"])) >= 1.6]
    if elongated:
        vert_ratio = sum(1 for ln in elongated if ln["h"] > ln["w"] * 1.25) / len(elongated)
    else:
        vert_ratio = 0.0

    if vert_ratio > 0.55:
        cands = []
        for deg, rot_code in ((270, cv2.ROTATE_90_COUNTERCLOCKWISE), (90, cv2.ROTATE_90_CLOCKWISE)):
            img_r = cv2.rotate(proc, rot_code)
            lines_r = _parse_ocr_output(engine(img_r), backend)
            sc = _upright_score(lines_r, img_r.shape[0])
            cands.append((sc, deg, img_r, lines_r))
        cands.sort(key=lambda t: t[0], reverse=True)
        _, best_deg, best_img, best_lines = cands[0]
        if best_lines:
            return best_img, best_lines, best_deg

    if _hdr_ftr_inverted(lines, proc.shape[0]):
        img_180 = cv2.rotate(proc, cv2.ROTATE_180)
        lines_180 = _parse_ocr_output(engine(img_180), backend)
        if _upright_score(lines_180, img_180.shape[0]) > _upright_score(lines, proc.shape[0]) + 20.0:
            return img_180, lines_180, 180

    return proc, lines, 0


def run_ocr_pipeline(
    image_bytes: bytes,
    prefer_v5: bool = True,
    model_dir: str | None = None,
) -> dict[str, Any]:
    """Decode -> resize -> red-stamp suppression -> OCR -> 90/180/270 & deskew."""
    img = decode_image(image_bytes)
    if img is None:
        raise ValueError("无法解码图片，请上传 jpg/png 格式照片")
    img = resize_long_side(img, max_side=2200)
    proc = suppress_red_and_enhance(img)

    engine, backend = get_ocr_engine(prefer_v5=prefer_v5, model_dir=model_dir)
    lines = _parse_ocr_output(engine(proc), backend)
    proc, lines, rotated_deg = _detect_and_fix_90_180(proc, lines, engine, backend)

    skew = estimate_skew_deg(lines)
    deskewed_img = False
    if abs(skew) > 4.0 and abs(skew) <= 25.0:
        proc_rot = rotate_image(proc, skew)
        lines_rot = _parse_ocr_output(engine(proc_rot), backend)
        if len(lines_rot) >= int(len(lines) * 0.85):
            lines = lines_rot
            skew = estimate_skew_deg(lines)
            deskewed_img = True

    layout_text, rows = serialize_layout(lines, skew_deg=skew)
    return {
        "backend": backend,
        "rotated_deg": rotated_deg,
        "skew_deg": round(skew, 2),
        "deskewed_img": deskewed_img,
        "lines": lines,
        "rows": rows,
        "layout_text": layout_text,
    }


def serialize_layout(
    lines: list[dict[str, Any]],
    skew_deg: float | None = None,
    max_cols: int = 100,
) -> tuple[str, list[dict[str, Any]]]:
    """Deskew box coordinates, cluster rows adaptively, and render column-aligned text."""
    if not lines:
        return "", []
    if skew_deg is None:
        skew_deg = estimate_skew_deg(lines)

    # Rotate coordinates by -skew_deg so slanted lines become strictly horizontal
    rad = math.radians(-skew_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    work = []
    for ln in lines:
        rx = ln["x0"] * cos_a - ln["cy"] * sin_a
        ry = ln["x0"] * sin_a + ln["cy"] * cos_a
        rx1 = ln["x1"] * cos_a - ln["cy"] * sin_a
        work.append({**ln, "_rx0": rx, "_rx1": rx1, "_ry": ry})

    heights = sorted(ln["h"] for ln in work)
    h_med = heights[len(heights) // 2]
    tol = max(8.0, h_med * 0.52)

    rows: list[dict[str, Any]] = []
    for ln in sorted(work, key=lambda d: (d["_ry"], d["_rx0"])):
        if rows and abs(ln["_ry"] - rows[-1]["_ry"]) <= tol:
            rows[-1]["lines"].append(ln)
            rows[-1]["_ry"] = sum(x["_ry"] for x in rows[-1]["lines"]) / len(rows[-1]["lines"])
        else:
            rows.append({"lines": [ln], "_ry": ln["_ry"]})

    xmin = min(ln["_rx0"] for ln in work)
    xmax = max(ln["_rx1"] for ln in work)
    span = max(1.0, xmax - xmin)
    col_unit = span / float(max_cols)

    out_lines: list[str] = []
    kept_rows: list[dict[str, Any]] = []
    for row in rows:
        row["lines"].sort(key=lambda d: d["_rx0"])
        raw_joined = " ".join(ln["text"] for ln in row["lines"]).strip()
        # Skip empty pre-printed table row numbers like "6", "7", ..., "16" to save tokens
        if len(row["lines"]) == 1 and raw_joined.isdigit() and len(raw_joined) <= 2:
            continue
        buf = ""
        for ln in row["lines"]:
            target_col = int((ln["_rx0"] - xmin) / col_unit)
            if not buf:
                # Preserve mild left indentation only when genuinely indented (>15% width)
                if target_col >= 15:
                    buf = " " * min(target_col, 30)
            else:
                gap = target_col - len(buf)
                # Cap inter-column spaces to 4 to stay token-efficient while keeping columns distinct
                if gap >= 2:
                    buf += " " * min(gap, 4)
                else:
                    buf += " "
            buf += ln["text"]
        idx = len(kept_rows) + 1
        row["id"] = f"{idx:02d}"
        row["text"] = raw_joined
        row["conf"] = sum(ln["score"] for ln in row["lines"]) / len(row["lines"])
        kept_rows.append(row)
        out_lines.append(f"{idx:02d}|{buf.rstrip()}")

    return "\n".join(out_lines), kept_rows
