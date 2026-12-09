"""XWF 辅线专用检测（2026-11-23 双摄分工）。

背景
----
车上现在两路相机：
  · H65  —— 视野低、贴地，负责**巡线**和**停车区黄胶带(park_tape)**。
  · XWF  —— 视野高、看得远，负责**人行道 / 红绿灯 / 锥桶 / 挡板**。

为什么单独一个模块，而不是直接复用 vision/crosswalk.py / barrier.py：
  · 那两个文件当前是 11-20 按 **H65 crop0.75 地面视角**重标的（cw_need2 /
    cw_span0.18 / barrier 的 _K_DIST=110/框高）。搬到 XWF 全幅视角会全部失准。
  · 距离模型 `vision.common._FIT` 是**全局单例**，一个进程只能有一套参数。
    H65 主线用 y0=0.437/a=0.363，XWF 用 11-19 的 y0=0.3667/a=0.125 ——
    直接改用全局会互相污染。所以这里用**显式距离函数**，不碰全局。

口径来源
--------
人行道：`_x1119/5G/vision/crosswalk.py`（11-18 定稿，XWF 全幅时代）
挡板：  `vision/barrier.py.bak.20261120_1620`（11-19 XWF 全幅时代）
锥桶：  `vision/cone.py`（11-18 15:36 定稿后未再改，本来就是 XWF 时代标的）
红绿灯：`vision/signal.py`（吃全幅，与 crop 无关）

XWF 直接喂**全幅 320x240**（不做 crop），与 11-19 时代一致。
"""
from __future__ import annotations
from typing import List, Optional

import cv2
import numpy as np

from common import Detection

# ---- XWF 距离模型（11-19 标定，d = A/(y-y0)，y 为全幅归一化底边）----
_A_XWF = 0.125
_Y0_XWF = 0.3667
_MAX_M = 6.0


def xwf_distance(y_norm: float) -> float:
    """XWF 全幅下：底边归一化 y -> 距离(m)。不依赖全局 _FIT。"""
    y = float(y_norm)
    if y <= _Y0_XWF or y > 1.001:
        return -1.0
    d = _A_XWF / (y - _Y0_XWF)
    if d > _MAX_M:
        return -1.0
    return float(d)


def _cfg_get(cfg: dict, key: str, default):
    """从 XWF 专用配置段取值；没有该段时退回历史默认值。"""
    try:
        v = (cfg or {}).get(key)
        return default if v is None else v
    except Exception:
        return default


# ============================ 人行道（11-19 逻辑） ============================
def detect_crosswalk_xwf(image: np.ndarray, cfg: Optional[dict] = None) -> List[Detection]:
    """斑马线检测（XWF 全幅口径，11-19 版逻辑 + 显式 XWF 距离）。

    与 11-19 原版的唯一区别：distance_from_bbox -> xwf_distance，
    避免用到 H65 的全局距离标定。
    """
    if image is None or image.size == 0:
        return []
    h, w = image.shape[:2]
    cfg = cfg or {}

    y0 = float(_cfg_get(cfg, "cw_roi_top", 0.30))
    roi = image[int(h * y0):int(h * 0.99), :]
    if roi.size == 0:
        return []
    rh = roi.shape[0]

    med_v = float(np.median(image[:, :, 1]))
    white_v = int(min(165, max(110, med_v + 30)))
    # 11-19 的 S 上限是写死 55；当前 H65 版放宽到 80（远景白墙混入）。
    smax = int(_cfg_get(cfg, "cw_s_max", 55))

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array([0, 0, white_v]), np.array([180, smax, 255]))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blocks = []
    # 2026-11-24 16:59 现场重大修正：原来 `bw > w*0.15`（=48px）把**近处的真斑马线**
    # 整段拒掉——车开到 0.3m 时每根白条已有 50~80px 宽，全被尺寸门砍掉；
    # 反而远处围栏/建筑上的小白块（14x9）能过，于是"框住远处、漏掉脚下"。
    # 放宽到 w*0.35，并同步放宽 area 上限。
    _max_bw = w * float(_cfg_get(cfg, "cw_max_bw_ratio", 0.35))
    _max_bh = rh * float(_cfg_get(cfg, "cw_max_bh_ratio", 0.30))
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if (bw < float(_cfg_get(cfg, "cw_min_bw", 12)) or bh < float(_cfg_get(cfg, "cw_min_bh", 4))
                or bw > _max_bw or bh > _max_bh):
            continue
        ar = bw / float(bh)
        if ar < 1.2 or ar > 12.0:
            continue
        area = float(cv2.contourArea(c))
        if area < float(_cfg_get(cfg, "cw_area", 30)) or area > w * h * 0.05:
            continue
        blocks.append((x, y, bw, bh))

    need = int(_cfg_get(cfg, "cw_need", 3))
    if len(blocks) < need:
        return []

    blocks.sort(key=lambda b: b[1] + b[3] / 2.0)
    tol = rh * float(_cfg_get(cfg, "cw_row_tol", 0.10))
    cys = [b[1] + b[3] / 2.0 for b in blocks]
    best = []
    for i in range(len(blocks)):
        grp = [blocks[j] for j in range(len(blocks)) if abs(cys[j] - cys[i]) <= tol]
        if len(grp) > len(best):
            best = grp
    if len(best) < need:
        return []

    min_x = min(b[0] for b in best)
    max_x = max(b[0] + b[2] for b in best)
    span = max_x - min_x
    if span < w * float(_cfg_get(cfg, "cw_span", 0.24)):
        return []

    order = sorted(best, key=lambda b: b[0])
    gaps = sum(1 for a, b in zip(order, order[1:]) if b[0] - (a[0] + a[2]) >= 3)
    if gaps < 2:
        return []

    y_top = min(b[1] for b in best)
    y_bot = max(b[1] + b[3] for b in best)
    ya = y_top + int(h * y0)
    yb = y_bot + int(h * y0)
    cy = ((ya + yb) / 2.0) / h
    if cy < float(_cfg_get(cfg, "cw_cy_min", 0.28)):
        return []

    dist = xwf_distance(yb / float(h))
    if dist > 0 and dist > float(_cfg_get(cfg, "cw_emit_m", 2.6)):
        return []

    return [Detection(label="crosswalk", cx=(min_x + span / 2.0) / w, cy=cy,
                      w=span / float(w), h=(yb - ya) / float(h),
                      area_ratio=span * (yb - ya) / float(w * h),
                      distance_m=dist, confidence=0.85)]


# ============================ 挡板（11-19 逻辑） ============================
_BARRIER_M_PX = 138.0     # 320x240 下的"米·像素"常数（f≈277px × 挡板高 0.5m）


def _barrier_dist_px(bh_px: float) -> float:
    """挡板距离（m）：按框高反推，比 xwf_distance 的底边模型准得多。"""
    if bh_px <= 0:
        return -1.0
    return _BARRIER_M_PX / float(bh_px)


def detect_barrier_xwf(image: np.ndarray) -> List[Detection]:
    """蓝色挡板检测（XWF 全幅口径，2026-11-28 现场重标）。

    现场实测（车离挡板约 5m，1280x720 原图）暴露两个硬问题：
      · 挡板是**青色** H≈102（原色域要求 H>=105，差 3 个色阶 -> 5m 一直 0 检出）；
      · 距离：xwf_distance(底边 y) 报 0.52m，实测 5m（差 ~10 倍）。
    现在的做法：
      · 色域 H 92~125 / S>=110 / V>=90；
      · **不做大核闭运算**（7x7 会把挡板和背后的青色围栏连成 25654px 的大块，
        再被"满幅宽"门挡掉），只做 3x3 开运算去噪；
      · 几何门：贴地（bbox 底边 0.40~0.75）、长宽比 0.5~2.2、实心度>=0.55、
        宽度 <=25% 画幅、**框底下方必须是红色跑道**（挡板立在跑道上）；
      · 距离用**框高**反推：320x240 下 f≈277px、挡板高 0.5m -> d = 138 / bh_px。
        实测 bh=28px -> 4.9m，与卷尺一致。
    """
    if image is None or image.size == 0:
        return []
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([92, 110, 90]), np.array([125, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 150:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bh < 12:
            continue
        cx = (x + bw / 2) / w
        cy = (y + bh / 2) / h
        bottom = (y + bh) / float(h)
        area_ratio = area / float(w * h)
        dist = _barrier_dist_px(bh)

        # 2026-11-28 14:45 用户："发车的时候保留大规模豁免，进入阶段 5 就放弃"。
        # 所以这里**照旧**放行大面积块（发车握手时挡板真的会占满画面），
        # 由任务层在阶段 5 用"长宽比"筛掉它自己不要的（见 park_barrier_aspect_max）。
        if area_ratio > 0.35:
            if 0.0 < dist <= 6.0:
                out.append(Detection(label="barrier", cx=cx, cy=cy, w=bw / w, h=bh / h,
                                     area_ratio=area_ratio, distance_m=dist,
                                     confidence=0.99))
            continue

        if not (0.0 < dist <= 6.0):
            continue
        if not (0.40 <= bottom <= 0.75):
            continue
        aspect = bw / max(1, bh)
        if not (0.5 <= aspect <= 2.2):
            continue
        rect_area = bw * bh
        if rect_area <= 0 or (area / float(rect_area)) < 0.55:
            continue
        if bw > 0.25 * w:
            continue
        yy = min(h - 1, y + bh + 6)
        strip = image[yy, max(0, x):min(w, x + bw)]
        if strip.size == 0:
            continue
        b_m, g_m, r_m = (float(np.mean(strip[:, i])) for i in range(3))
        if not (r_m > b_m + 30 and r_m > 90):
            continue
        out.append(Detection(label="barrier", cx=cx, cy=cy, w=bw / w, h=bh / h,
                             area_ratio=area_ratio, distance_m=dist, confidence=0.9))
    return out
