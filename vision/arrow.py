"""变道箭头检测：红色实心箭头，按左右半区红色像素质量判方向。

质心偏移在“外接矩形近似对称”的箭头上会失效；改成比较外接矩形左右两半
的红色像素质量——箭头头部更宽，质量必然偏向箭头指向的一侧。
"""

from __future__ import annotations

from typing import List

import cv2
import numpy as np

from common import Detection
from vision.common import RED_RANGES, filled_ratio, hsv_mask, largest_contours, make_detection

ROI_TOP_RATIO = 0.42
MIN_AREA_RATIO = 0.004
MIN_FILL = 0.28
MIN_MASS_RATIO = 1.08
# 地面箭头被透视压扁，必然“宽 > 高”；锥桶是“高 > 宽”，用这个把锥桶排除掉
ASPECT_MIN = 0.25
ASPECT_MAX = 0.95
MAX_WIDTH_RATIO = 0.45   # 横跨大半幅画面的红色地垫不是箭头
MIN_DISTANCE_M = 0.25     # 贴底边的红色物体已经驶过


def detect_arrows(image: np.ndarray) -> List[Detection]:
    if image is None or image.size == 0:
        return []
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = hsv_mask(hsv, RED_RANGES)
    mask[: int(ROI_TOP_RATIO * h), :] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    out: List[Detection] = []
    for c in largest_contours(mask, min_area=int(MIN_AREA_RATIO * w * h), max_count=4):
        area = cv2.contourArea(c)
        if area / float(w * h) < MIN_AREA_RATIO:
            continue
        if filled_ratio(c) < MIN_FILL:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw <= 0 or bh <= 0:
            continue
        aspect = bh / float(bw)
        if not (ASPECT_MIN <= aspect <= ASPECT_MAX):
            continue

        x_mid = x + bw // 2
        left_mass = float(mask[y : y + bh, x:x_mid].sum())
        right_mass = float(mask[y : y + bh, x_mid : x + bw].sum())
        if left_mass <= 0 or right_mass <= 0:
            continue
        ratio = max(left_mass, right_mass) / min(left_mass, right_mass)
        if ratio < MIN_MASS_RATIO:
            continue
        label = "arrow_left" if left_mass > right_mass else "arrow_right"
        det = make_detection(c, label, (h, w), min(1.0, 0.4 + 0.3 * min(2.0, ratio - 1.0)))
        if det.w > MAX_WIDTH_RATIO or det.distance_m < MIN_DISTANCE_M:
            continue
        out.append(det)
    return out
