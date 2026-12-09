"""斑马线检测。严格版本，专杀红底跑道和乱线。"""

from __future__ import annotations
from typing import List
import cv2
import numpy as np
from common import Detection
from vision.common import distance_from_bbox

def detect_crosswalk(image, cfg=None):  # noqa: F811
    if image is None or image.size == 0:
        return []
    h, w = image.shape[:2]
    cfg = cfg or {}
    
    # ROI 保持 0.35 到 0.99
    # 2026-11-18：0.35 -> 0.30，让更远处的斑马线进入 ROI（原来远处直接被裁掉）
    y0 = float(cfg.get("cw_roi_top", 0.30))
    roi = image[int(h * y0):int(h * 0.99), :]
    if roi.size == 0:
        return []
    rh = roi.shape[0]
    
    # 稍微提高亮度底线，过滤灰暗反光
    med_v = float(np.median(image[:, :, 1]))
    white_v = int(min(165, max(110, med_v + 30))) 
    
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # 2026-11-20：S 上限 55 -> 可配，默认 80。
    #   实景实测（车距斑马线 2m，红塑胶跑道）：白条 S 中位 99（max 116），
    #   红跑道反光把白漆的饱和度顶上去了。S<=55 时只有 2 块通过（<cw_need=3），
    #   整帧返回空；S<=80 时 5 块，能正常进 y 聚类。
    #   其余判据（need=3 / span0.24 / cy0.28 / emit2.6 / area30）全部保持 1119 原值。
    _s_max = int(cfg.get("cw_s_max", 80))
    m = cv2.inRange(hsv, np.array([0, 0, white_v]), np.array([180, _s_max, 255]))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blocks = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        # 收紧尺寸：宽度至少 12，高度至少 4，过滤小噪点
        # 2026-11-18：最小尺寸可配（远处条纹只有 12~15px 宽、5~10px 高）
        if (bw < float(cfg.get("cw_min_bw", 12)) or bh < float(cfg.get("cw_min_bh", 4))
                # 2026-11-20 17:37：尺寸**上限**放宽（0.15/0.14 -> 0.30/0.35）。
                # config 里老注释写着"60cm 处白条过高被尺寸门拒掉 10 块"——
                # 车靠近时条纹在画面里变大（宽 40~60px、高 30~50px），
                # 就被这两个硬上限当成"不是条纹"丢掉了。结果是：越靠近越检不出，
                # cy 永远停在 0.48，用 0.68 的门就永远不触发。
                or bw > w * 0.30 or bh > rh * 0.35):
            continue
        ar = bw / float(bh)
        # 收紧宽高比：要求更扁平（原来的 0.7 容易把方块认进去）
        if ar < 1.2 or ar > 12.0:
            continue
        area = float(cv2.contourArea(c))
        # 面积底线从 25 提高到 40
        # 2026-11-18：40 -> 30，远处小条纹面积本来就只有 20~35
        if area < float(cfg.get("cw_area", 30)) or area > w * h * 0.02:
            continue
        blocks.append((x, y, bw, bh))
        
    # 2026-11-18：4 -> 3。远处斑马线被透视压扁，一帧只凑得出 2~3 个块，
    #   4 块的门槛把"第 44 帧"整段拒掉，直到第 48 帧凑够 14 块才认（晚 0.8s）。
    need = int(cfg.get("cw_need", 3))
    if len(blocks) < need:
        return []

    # 按 y 聚类
    blocks.sort(key=lambda b: b[1] + b[3] / 2.0)
    tol = rh * float(cfg.get("cw_row_tol", 0.10))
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
    # 跨度从 0.35 收紧到 0.40，必须横跨接近半个画面才认
    # 2026-11-18：0.40 -> 0.36。远处斑马线条纹跨度本来就小，0.40 要等到贴脸才认。
    # 2026-11-18：0.36 -> 0.24。远处斑马线跨度只有画面 16%~24%，
    #   0.36 要等它铺满半屏才认。配 need=3 + 状态机 4 帧确认挡误检。
    if span < w * float(cfg.get("cw_span", 0.24)):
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
    
    # 2026-11-18：0.40 -> 0.28。原来 cy 要到 0.40 才输出，等于车头已压线
    # （11:30 run 实测 det: crosswalk(0.3m) 才触发，白停点落后约 0.8m）。
    if cy < float(cfg.get("cw_cy_min", 0.28)):
        return []

    # 2026-11-20：本函数吃**全幅**图（1119 口径），而 vision.distance 的
    # (a=0.363, y0=0.437) 是今天在 **crop 0.75 空间**用锥桶 1.5m/挡板 3m 两点标定的。
    # 不换算的话 y_norm 会被当成全幅值，2m 处的斑马线报成 4.60m（实际 ~1.5~2m）。
    # 换算：y_crop = y_full / crop。
    _crop = float(cfg.get("lane_crop_ratio", 0.75) or 0.75)
    dist = distance_from_bbox(yb / max(0.3, _crop), h)
    # 2026-11-18：2.0 -> 2.6m，允许更远就输出（终点由 cy_min/span 把关）。
    if dist > float(cfg.get("cw_emit_m", 2.6)):
        return []

    return [Detection(label="crosswalk", cx=(min_x + span / 2.0) / w, cy=cy,
                      w=span / float(w), h=(yb - ya) / float(h),
                      area_ratio=span * (yb - ya) / float(w * h),
                      distance_m=dist, confidence=0.85)]