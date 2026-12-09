"""视觉公共工具：标定距离表、HSV 掩码、轮廓 -> Detection。"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from common import Detection

# (y_norm, distance_m)，y_norm = bbox 底边像素 / 画面高度
#
# 注意：这张表**只对一台车的相机安装高度/俯角成立**，换车、换支架、调了俯仰角
# 就必须重标（`python3 tools/calibrate_distance.py`）。表错了的症状是距离整体
# 偏大或偏小，锥桶在 1 m 处被算成 3.6 m。
#
# 地面点在地平线以下的投影满足近似线性关系：1/d = k * (y_norm - y0)，
# 也就是 d = A / (y_norm - y0)。标定只要两个距离点就能解出 (A, y0)。
DISTANCE_TABLE: Sequence[Tuple[float, float]] = (
    (1.00, 0.12),
    (0.94, 0.26),
    (0.88, 0.45),
    (0.80, 0.80),
    (0.72, 1.35),
    (0.64, 2.10),
    (0.56, 3.20),
    (0.50, 4.60),
)

_SORTED = sorted(DISTANCE_TABLE, key=lambda p: p[0])
_Y = np.array([p[0] for p in _SORTED], dtype=np.float32)
_D = np.array([p[1] for p in _SORTED], dtype=np.float32)

# 超过这个距离的色块一律不参与决策（远处红衣服/树叶/地砖）。标定后由 config 覆盖。
MAX_VALID_DISTANCE_M = 6.0

# 是否已用现场实测数据覆盖过默认表
_CALIBRATED = False
_FIT: Optional[Tuple[float, float]] = None  # (A, y0)


def reset_distance_model() -> None:
    """回到内置默认表（测试隔离 / 运行时取消标定用）。"""
    global _Y, _D, _CALIBRATED, _FIT, MAX_VALID_DISTANCE_M
    table = sorted(DISTANCE_TABLE, key=lambda p: p[0])
    _Y = np.array([p[0] for p in table], dtype=np.float32)
    _D = np.array([p[1] for p in table], dtype=np.float32)
    _CALIBRATED = False
    _FIT = None
    MAX_VALID_DISTANCE_M = 6.0


def _table_from_fit(a: float, y0: float, y_bottom: float = 0.995) -> List[Tuple[float, float]]:
    """由 d = A/(y-y0) 采样一张表：按**距离**等距取点，避免贴地平线处出现天量值。"""
    ds = np.linspace(0.15, 30.0, 40)
    ys = y0 + a / ds
    keep = ys <= y_bottom
    return [(float(y), float(d)) for y, d in zip(ys[keep], ds[keep])]


def configure_distance(vision_cfg: Optional[dict]) -> bool:
    """按 config 的 vision 段建立距离模型；返回是否拿到了标定值。

    支持三种写法（优先级从高到低）：
        distance: {y0: 0.26, a: 0.28}       # 几何两点式，推荐
        distance: {points: [[0.54, 1.0], [0.44, 2.0]]}   # 原始实测点，自动拟合
        distance: {table: [[0.54, 1.0], ...]}            # 直接给表
    """
    global _Y, _D, _CALIBRATED, _FIT, MAX_VALID_DISTANCE_M
    cfg = (vision_cfg or {}).get("distance") or {}
    if not isinstance(cfg, dict):
        return False
    if "max_m" in cfg:
        try:
            MAX_VALID_DISTANCE_M = float(cfg["max_m"])
        except (TypeError, ValueError):
            pass

    table: Optional[List[Tuple[float, float]]] = None
    fit: Optional[Tuple[float, float]] = None
    if "y0" in cfg and "a" in cfg:
        try:
            fit = (float(cfg["a"]), float(cfg["y0"]))
        except (TypeError, ValueError):
            fit = None
    if fit is None and cfg.get("points"):
        fit = fit_distance_points(cfg["points"])
    if fit is None and cfg.get("table"):
        try:
            table = [(float(p[0]), float(p[1])) for p in cfg["table"]]
        except (TypeError, ValueError, IndexError):
            table = None

    if fit is None and not table:
        return False
    if fit is not None:
        _FIT = fit
        table = _table_from_fit(*fit)  # 只用于打印/调试，计算走解析式
    table.sort(key=lambda p: p[0])
    _Y = np.array([p[0] for p in table], dtype=np.float32)
    _D = np.array([p[1] for p in table], dtype=np.float32)
    _CALIBRATED = True
    return True


def fit_distance_points(points) -> Optional[Tuple[float, float]]:
    """由 [(y_norm, dist_m), ...] 拟合 d = A/(y-y0)，返回 (A, y0)。

    线性化：1/d = y/A - y0/A，对 y 做最小二乘，再还原 A、y0。
    两点时等价于解析解。
    """
    pts = []
    for p in points or ():
        try:
            y, d = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            continue
        if d > 0 and 0.0 < y <= 1.0:
            pts.append((y, d))
    if len(pts) < 2:
        return None
    ys = np.array([p[0] for p in pts], dtype=np.float64)
    us = 1.0 / np.array([p[1] for p in pts], dtype=np.float64)
    if np.ptp(ys) < 1e-4:
        return None
    p, q = np.polyfit(ys, us, 1)  # u = p*y + q
    if p <= 1e-9:
        return None
    a = 1.0 / p
    y0 = -q / p
    if y0 >= float(np.min(ys)):  # 地平线必须在该点之上
        return None
    return float(a), float(y0)


def distance_ready() -> bool:
    return _CALIBRATED


def distance_fit() -> Optional[Tuple[float, float]]:
    return _FIT


def distance_from_y(y_norm: float) -> float:
    """底边归一化纵坐标 -> 距离（m）。标定后用解析式，未标定查默认表；无效返回 -1。"""
    if y_norm <= 0.0 or y_norm > 1.001:
        return -1.0
    y = float(y_norm)
    if _FIT is not None:
        a, y0 = _FIT
        if y <= y0:  # 落在地平线以上，不是地面上的物体
            return -1.0
        return float(a / (y - y0))
    y = min(max(y, float(_Y[0])), float(_Y[-1]))
    return float(np.interp(y, _Y, _D))


def distance_from_bbox(y_bottom_px: float, height_px: float) -> float:
    if height_px <= 0:
        return -1.0
    return distance_from_y(float(y_bottom_px) / float(height_px))


def hsv_mask(hsv: np.ndarray, ranges: Iterable[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]) -> np.ndarray:
    """多段 HSV 区间合并（红色需要两段）。"""
    mask = None
    for lo, hi in ranges:
        m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        mask = m if mask is None else cv2.bitwise_or(mask, m)
    if mask is None:
        mask = np.zeros(hsv.shape[:2], np.uint8)
    return mask


RED_RANGES = (((0, 90, 70), (22, 255, 255)), ((168, 90, 70), (180, 255, 255)))
BLUE_RANGES = (((95, 80, 50), (135, 255, 255)),)
WHITE_RANGES = (((0, 0, 150), (180, 70, 255)),)
GREEN_RANGES = (((40, 90, 70), (90, 255, 255)),)
YELLOW_RANGES = (((23, 90, 90), (38, 255, 255)),)


def find_contours(mask: np.ndarray, mode: int = cv2.RETR_EXTERNAL,
                  method: int = cv2.CHAIN_APPROX_SIMPLE):
    """兼容 OpenCV 3.x / 4.x / 5.x 的 findContours 返回值差异。

    3.x 返回 (image, contours, hierarchy)，4.x 起返回 (contours, hierarchy)。
    树莓派 Buster 自带的 python3-opencv 是 3.2，必须兼容。
    """
    result = cv2.findContours(mask, mode, method)
    if len(result) == 3:
        _, contours, hierarchy = result
    else:
        contours, hierarchy = result
    return contours, hierarchy


def largest_contours(mask: np.ndarray, min_area: int = 1, max_count: int = 8) -> List[np.ndarray]:
    contours, _ = find_contours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    contours.sort(key=cv2.contourArea, reverse=True)
    return contours[:max_count]


def make_detection(
    contour: np.ndarray,
    label: str,
    shape: Tuple[int, int],
    confidence: float = 1.0,
) -> Detection:
    """轮廓 -> Detection（归一化坐标 + 距离反算）。"""
    h, w = shape[:2]
    x, y, bw, bh = cv2.boundingRect(contour)
    area_ratio = float(cv2.contourArea(contour)) / float(max(1, w * h))
    return Detection(
        label=label,
        cx=(x + bw * 0.5) / float(w),
        cy=(y + bh * 0.5) / float(h),
        w=bw / float(w),
        h=bh / float(h),
        area_ratio=area_ratio,
        distance_m=distance_from_bbox(y + bh, h),
        confidence=float(max(0.0, min(1.0, confidence))),
    )


def filled_ratio(contour: np.ndarray) -> float:
    """轮廓面积 / 外接矩形面积。"""
    x, y, w, h = cv2.boundingRect(contour)
    if w <= 0 or h <= 0:
        return 0.0
    return float(cv2.contourArea(contour)) / float(w * h)


def circularity(contour: np.ndarray) -> float:
    area = cv2.contourArea(contour)
    peri = cv2.arcLength(contour, True)
    if peri <= 1e-3 or area <= 0:
        return 0.0
    return float(min(1.0, 4.0 * np.pi * area / (peri * peri)))


def resize_for_processing(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """主循环只在这里降采样一次，后续检测器共享。"""
    if image.shape[1] == width and image.shape[0] == height:
        return image
    interp = cv2.INTER_AREA if image.shape[1] > width else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=interp)


def top_detection(dets: Sequence[Detection], label: Optional[str] = None) -> Optional[Detection]:
    """取置信度最高（或距离最近）的一个。"""
    pool = [d for d in dets if label is None or d.label == label]
    if not pool:
        return None
    return max(pool, key=lambda d: (d.confidence, d.area_ratio))
