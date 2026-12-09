"""车道线检测：ROI 行扫描 + 逐行中点拟合。

逐行先凑出“左边界 / 右边界”一对，只有间距合理的行才参与，再用这些行的
中点拟合直线。这样单侧丢线、阴影边缘、场地外边界都不会把整帧判死。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from common import LaneInfo

ROI_TOP_RATIO = 0.42
ROW_STEP = 2
MIN_GAP_PX = 6
MAX_SEG_WIDTH_RATIO = 0.30
MIN_CENTER_ROWS = 6
GAP_MIN_RATIO = 0.18
GAP_MAX_RATIO = 0.92
MIN_CONF = 0.30


def _row_segments(row: np.ndarray) -> List[Tuple[float, int]]:
    xs = np.flatnonzero(row)
    if xs.size == 0:
        return []
    segs: List[Tuple[float, int]] = []
    start = prev = int(xs[0])
    for x in xs[1:]:
        x = int(x)
        if x - prev <= MIN_GAP_PX:
            prev = x
        else:
            segs.append(((start + prev) * 0.5, prev - start + 1))
            start = prev = x
    segs.append(((start + prev) * 0.5, prev - start + 1))
    return segs


def _fit(points: List[Tuple[int, float]]) -> Optional[Tuple[float, float]]:
    if len(points) < MIN_CENTER_ROWS:
        return None
    ys = np.array([p[0] for p in points], np.float32)
    xs = np.array([p[1] for p in points], np.float32)
    a, b = np.polyfit(ys, xs, 1)
    return float(a), float(b)


def detect_lane(image: np.ndarray, half_width_px: float = 96.0) -> LaneInfo:
    """输入处理分辨率 BGR 图，输出 LaneInfo（error_px 正值 = 车偏右）。"""
    if image is None or image.size == 0:
        return LaneInfo()
    h, w = image.shape[:2]
    y0 = int(round(ROI_TOP_RATIO * h))
    # 只对 ROI 做灰度/模糊/Canny，省掉上面 40% 的无效计算
    roi = image[y0:]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 60, 140)
    roi_h = edges.shape[0]

    mid = w * 0.5
    max_seg_w = max(6.0, MAX_SEG_WIDTH_RATIO * w)
    left_pts: List[Tuple[int, float]] = []
    right_pts: List[Tuple[int, float]] = []
    center_pts: List[Tuple[int, float]] = []
    rows = 0

    for i in range(roi_h - 2, -1, -ROW_STEP):
        row = edges[i]
        if not row.any():
            continue
        segs = [s for s in _row_segments(row) if s[1] <= max_seg_w]
        if not segs:
            continue
        rows += 1
        y = y0 + i
        left = [c for c, _ in segs if c < mid]
        right = [c for c, _ in segs if c > mid]
        lx = max(left) if left else None
        rx = min(right) if right else None
        if lx is not None:
            left_pts.append((y, lx))
        if rx is not None:
            right_pts.append((y, rx))
        if lx is not None and rx is not None:
            gap = rx - lx
            if GAP_MIN_RATIO * w <= gap <= GAP_MAX_RATIO * w:
                center_pts.append((y, 0.5 * (lx + rx)))

    y_ref = int(round(h * 0.90))
    cf = _fit(center_pts)
    if cf is not None:
        center = cf[0] * y_ref + cf[1]
    else:
        center = None

    lf = _fit(left_pts)
    rf = _fit(right_pts)
    left_x = lf[0] * y_ref + lf[1] if lf else -1.0
    right_x = rf[0] * y_ref + rf[1] if rf else -1.0

    conf = len(center_pts) / float(max(rows, 1))
    if center is None:
        center, conf = _single_side(left_x, right_x, half_width_px, conf)

    if center is None or conf < MIN_CONF:
        return LaneInfo(
            valid=False,
            error_px=0.0,
            confidence=float(max(0.0, conf)),
            center_px=float(center if center is not None else -1.0),
            left_px=left_x,
            right_px=right_x,
        )

    center = float(min(max(center, -0.5 * w), 1.5 * w))
    return LaneInfo(
        valid=True,
        error_px=float(mid - center),
        confidence=float(min(1.0, conf)),
        center_px=center,
        left_px=left_x,
        right_px=right_x,
    )


def _single_side(
    left_x: float,
    right_x: float,
    half_width_px: float,
    conf: float,
) -> Tuple[Optional[float], float]:
    if left_x >= 0 and right_x < 0:
        return left_x + half_width_px, conf
    if right_x >= 0 and left_x < 0:
        return right_x - half_width_px, conf
    return None, conf
