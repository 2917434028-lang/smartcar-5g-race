"""停车牌/车位识别：色底白字 + 字母孔洞数量（A=1, B=2）。

比赛现场的车位垫为红底白字（也可为任务书描述的蓝底白字），
因此红/蓝两种底色都参与搜索；用“字母内部孔洞数”区分 A/B，
不依赖 OCR，结果完全确定性。
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from common import Detection
from vision.common import BLUE_RANGES, RED_RANGES, find_contours, hsv_mask, largest_contours, make_detection

MIN_AREA_RATIO = 0.05
ROI_TOP_RATIO = 0.45
INSET_RATIO = 0.12
LETTER_V_MIN = 150
LETTER_S_MAX = 90
MIN_HOLE_AREA = 4


def _count_letter_holes(plate_bgr: np.ndarray) -> Tuple[int, float]:
    """返回 (孔洞数, 字母像素占比)。"""
    h, w = plate_bgr.shape[:2]
    ix, iy = int(w * INSET_RATIO), int(h * INSET_RATIO)
    crop = plate_bgr[iy : h - iy, ix : w - ix]
    if crop.size == 0:
        return 0, 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    letter = cv2.inRange(hsv, np.array((0, 0, LETTER_V_MIN), np.uint8), np.array((180, LETTER_S_MAX, 255), np.uint8))
    letter = cv2.morphologyEx(letter, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    contours, hierarchy = find_contours(letter, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0, 0.0
    hierarchy = hierarchy[0]
    holes = 0
    letter_area = 0.0
    for i, c in enumerate(contours):
        area = cv2.contourArea(c)
        if hierarchy[i][3] == -1:  # 外轮廓
            letter_area += area
        elif area >= MIN_HOLE_AREA:  # 内孔
            holes += 1
    ratio = letter_area / float(max(1, crop.shape[0] * crop.shape[1]))
    return holes, ratio


def _scan(image: np.ndarray, ranges, label_prefix: str) -> List[Detection]:
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = hsv_mask(hsv, ranges)
    mask[: int(ROI_TOP_RATIO * h), :] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    out: List[Detection] = []
    for c in largest_contours(mask, min_area=int(MIN_AREA_RATIO * 0.5 * w * h), max_count=4):
        area_ratio = cv2.contourArea(c) / float(w * h)
        if area_ratio < MIN_AREA_RATIO:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 12 or bh < 8:
            continue
        holes, letter_ratio = _count_letter_holes(image[y : y + bh, x : x + bw])
        if holes not in (1, 2) or letter_ratio < 0.02:
            continue
        label = f"{label_prefix}_{'a' if holes == 1 else 'b'}"
        conf = min(1.0, 0.55 + 0.25 * min(1.0, letter_ratio / 0.10) + 0.20 * (1.0 if holes == 1 else 0.9))
        out.append(make_detection(c, label, (h, w), conf))
    return out


def detect_signs(image: np.ndarray, enable_qr: bool = False) -> Tuple[List[Detection], str]:
    if image is None or image.size == 0:
        return [], ""
    dets = _scan(image, RED_RANGES, "sign")
    dets += _scan(image, BLUE_RANGES, "sign")
    # 同一位置只保留置信度最高的一个
    dets.sort(key=lambda d: d.confidence, reverse=True)

    qr_text = ""
    if enable_qr:
        try:
            from pyzbar import pyzbar  # 可选依赖

            for sym in pyzbar.decode(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)):
                qr_text = sym.data.decode("utf-8", "ignore")
                break
        except Exception:
            pass
    return dets, qr_text
