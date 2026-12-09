"""锥桶检测：高防误检版（专治远处噪点和背景误认）"""

from __future__ import annotations
import logging
import os
import time
from typing import List
import cv2
import numpy as np

from common import Detection
from vision.common import (
    BLUE_RANGES,
    filled_ratio,
    hsv_mask,
    largest_contours,
    make_detection,
)

log = logging.getLogger("vision.cone")
_BACKUP_WARN_T = 0.0

def max_distance_m() -> float:
    from vision import common as _c
    return float(_c.MAX_VALID_DISTANCE_M)

# 🔥 2026-11-14 按 sp / sp2_fixed 实车视频重标：
#   规则锥桶只有 8cm 高，1.8m 处约 15px 高、底边 y_norm≈0.44。
#   旧参数 ROI_TOP=0.60 + CY_MIN=0.65 + MIN_AREA=150 + MIN_HEIGHT=15 意味着
#   只有车贴到 ~0.5m 才可能被看到 —— 而状态机 2m 就要触发，等于永远看不到。
#   实测：sp 全片只检出 1 帧，sp2_fixed 6 帧，锥桶等于"瞎的"。
MIN_AREA = 12            # 2026-11-14 sp 实测：真锥桶在 3~4m 外只有 4×8px（面积≈26 被旧的 25 卡住，
                         # 要到 0.6m、5×10px 才过线，避障已经来不及）。放到 12 可提前 17 帧（0.57s）
MIN_HEIGHT_PX = 4        # 配合上面的面积放宽；更小的基本是噪点
MAX_AREA = 3500          # 锥桶不可能占满全屏
# 2026-11-17 教训：一度收到 1.50 想让识别更准，结果现场这个蓝锥在 1.5~2m 处
# 实测只有 14x17px（aspect 1.21、fill 0.57），直接被卡死、完全识别不到。
# 不同场地的锥桶形状/机位差别很大（sp 视频里是 1.9~2.5，现场是 1.2），
# 所以这里保持宽松 1.15；误检交给"2/3 帧确认"和车道过滤去挡。
ASPECT_MIN = 1.15
ASPECT_MAX = 3.2         
# ⚠ 三角形 fill 的理论上限就是 0.50（底×高/2 ÷ 外接矩形），真锥桶实测 0.46。
# 所以这个门槛只能卡在 0.42：再高就把真锥桶自己拒了（0.50 时 3 个用例全挂）。
# 而人的裤腿实测 fill≈0.37，0.42 正好把矩形衣物挡在外面。
MIN_FILL = 0.42
# 远小目标（bh<20px）像素太少，fill 天然偏低（像素量化 + 边缘抗锯齿），单独放宽。
# 实测 2.5m 外的真锥桶只有 5x12px，fill 算出来 0.34；框内每个像素就是 0.017 的抖动。
MIN_FILL_FAR = 0.30
# 2026-11-16 SP 回放实锤：第 2 个锥桶靠近左边界，cx=0.102，旧 CX_MIN=0.15 直接漏掉，
# 结果 3106 帧只认出 1 个锥桶。规则锥桶本来就贴上下边界 40cm，靠边是常态，
# 收到 0.10 才能把第 2 个认出来（仍保留 0.10 的边缘噪声防线）。
# ⚠ 2026-11-18 现场截图：真锥桶在画面**最右缘** cx≈0.945，被 CX_MAX=0.90 直接裁掉，
# 表现就是"远处完全看不到锥桶，车开到 0.5m 才突然触发"。锥桶贴边界 40cm 是规则常态，
# 车偏一侧时它必然落在画面边缘 —— 边缘防线只能靠颜色/形状，不能靠裁位置。
CX_MIN = 0.01
CX_MAX = 0.995
# 地平线 y0=0.3667，1.8m 处锥桶中心约 0.41。CY_MIN 必须低于它，
# 同时又能挡住远处行人的蓝裤子（脚在 0.30 附近，ROI 已切掉）。
CY_MIN = 0.40
ROI_TOP_RATIO = 0.38     # 只切掉天空/看台，别把 1.8m 外的锥桶一起切了


def _enhance_lowlight(image: np.ndarray, hsv: np.ndarray) -> np.ndarray:
    """暗光增强：只抬 V 通道（CLAHE + gamma），不动 H/S。

    2026-11-17 现场："光线不好，锥桶要到 0.5m 才认出来"。暗处蓝色锥的 V 很低，
    HSV 掩码里 S>=100 还好，但 V 一压就散成碎点，面积过不了 MIN_AREA。
    这里只在"暗"的时候做，亮场景完全不动（避免引入新的误检）。
    """
    if hsv is None or hsv.size == 0:
        return hsv
    v = hsv[:, :, 2]
    v_mean = float(v[::4, ::4].mean())
    if v_mean >= 95.0:                     # 正常光照，不处理
        return hsv
    out = hsv.copy()
    # gamma：v_mean 越低，抬得越多（0.5~0.85 之间）
    gamma = max(0.45, min(0.85, v_mean / 140.0))
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype("uint8")
    out[:, :, 2] = cv2.LUT(v, lut)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    out[:, :, 2] = clahe.apply(out[:, :, 2])
    return out


def _detect(image: np.ndarray, ranges, label: str,
            strict_shape: bool = False) -> List[Detection]:
    """轮廓检测主流程。

    strict_shape=True 用于"严格色域一个都没检到"时的兜底重试：
    色域放宽了，就必须用更严的形状（真三角形）把误检挡回去。
    """
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv = _enhance_lowlight(image, hsv)
    mask = hsv_mask(hsv, ranges)
    
    # 强制 ROI 裁剪（屏蔽天空、楼房、远处的草地）
    mask[: int(ROI_TOP_RATIO * h), :] = 0  
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) # 稍微加大闭运算，连成块

    out: List[Detection] = []
    for c in largest_contours(mask, min_area=MIN_AREA, max_count=6):
        area = cv2.contourArea(c)
        if area > MAX_AREA:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bh < MIN_HEIGHT_PX or bw <= 0:
            continue
        
        aspect = bh / float(bw)
        if not (ASPECT_MIN <= aspect <= ASPECT_MAX):
            continue
            
        fill = filled_ratio(c)
        # 兜底路径的色域放宽了（V>=90，深蓝衣物也会进来），但不能靠抬 fill 来挡：
        # 三角形 fill 上限只有 0.5，一抬就把真锥桶自己拒了。兜底改靠更严的形状
        # （bh>=10 就要求 top/bottom<=0.85），见下面的 _shape_min_h / _shape_ratio。
        _fill_gate = MIN_FILL if strict_shape else (MIN_FILL_FAR if bh < 20 else MIN_FILL)
        if fill < _fill_gate:
            continue

        # 锥桶是"下宽上尖"的三角形；斑马线条/车头/蓝色挡板/人的裤腿是矩形。
        # 用上 1/3 与下 1/3 的掩码宽度比区分：三角形≈0.33，矩形≈1.0。
        # 这一步专门用来干掉阴影里发蓝的白条（S 在暗光下也会变高，靠颜色分不开）。
        # 2026-11-17 现场：2m 外的锥桶框只有 12x8px，上/下 1/3 的宽度被像素量化成
        # 一样宽（top/bottom≈1.0），被这条"太方"判据整段拒掉 —— 表现就是
        # "锥桶要到 0.5m 才认出来"，触发点从 2.0m 一路掉到 0.45m。
        # 近处（bh>=18）才可能真的分辨三角形，远处的量化误差不该当矩形处理。
        # 2026-11-18：兜底路径（strict_shape）把这条提前到 bh>=10 并收紧到 0.85。
        _shape_min_h = 10 if strict_shape else 18
        _shape_ratio = 0.85 if strict_shape else 0.92
        if bh >= _shape_min_h:
            top_band = mask[y:y + max(1, bh // 3), x:x + bw]
            bot_band = mask[y + 2 * bh // 3:y + bh, x:x + bw]
            tw = int((top_band.max(axis=0) > 0).sum()) if top_band.size else 0
            bwd = int((bot_band.max(axis=0) > 0).sum()) if bot_band.size else 0
            if tw > 0 and bwd > 0 and tw / float(bwd) > _shape_ratio:
                continue
        
        conf = min(1.0, 0.5 + 0.3 * fill + 0.2 * min(1.0, area / 600.0))
        det = make_detection(c, label, (h, w), conf)
        
        # 🔥 位置过滤：中心点必须够靠下，且不能偏出左右边缘
        if not (CX_MIN <= det.cx <= CX_MAX):
            continue
        if det.cy < CY_MIN:  # 直接拒绝地平线附近的假目标
            continue
            
        # 🔥 距离过滤：如果算出来距离小于 0.3m，但框特别小，说明是远处的杂物被错误放大了
        if det.distance_m < 0.3 and bw < (w * 0.05):
            continue
            
        out.append(det)
    return out


MAX_DISTANCE_M = 4.0
MIN_DISTANCE_M = 0.30

# 锥桶专用蓝色区间：S 下限提到 120。
# 实测（sp 2390 真锥桶 vs sp2_fixed 1119 阴影里的斑马线条）：
#   真锥桶 S 中位 210（p10 94 是边缘抗锯齿）
#   阴影白条 S 中位 83~91（p90 101），但 H 同样落在蓝色区间
# 用共享的 BLUE_RANGES(S>=80) 会把阴影白条认成锥桶；这里单独收紧，
# 不动 vision.common.BLUE_RANGES，避免影响挡板/蓝色停车牌。
#
# ⚠ 2026-11-18 现场截图实测（最关键的一条）：把 V 卡死，**S 千万别动**。
#   同一帧里，误检"人的蓝裤腿" vs 真锥桶（320x240 原分辨率实测）：
#     H 中位   117  vs  106
#     S 中位   108  vs  109      <- 完全分不开，提高 S 会把真锥桶一起杀掉
#     V 中位   109  vs  219      <- 差 2 倍，这才是唯一能用的判据
#   锥桶是"亮宝蓝"（阳光下 V 200+），人的牛仔裤/深色衣物是"暗靛蓝"（V≈110）。
#   旧 V 下限只有 55，两者全放进来；旧 log 里"框住人的裤子标 0.6m"就是这么来的。
CONE_BLUE_RANGES = (((92, 100, 150), (138, 255, 255)),)
# 兜底色域：严格色域一个都没检到（阴影/逆光/曝光突变）时重试一遍。
# V 放到 90 会把深蓝衣物也放进来，所以这条路径强制 strict_shape（真三角才认）。
CONE_BLUE_RANGES_LOOSE = (((92, 100, 90), (138, 255, 255)),)

def detect_cones(image: np.ndarray) -> List[Detection]:
    max_m = max_distance_m()
    
    dets = [d for d in _detect(image, CONE_BLUE_RANGES, "cone_blue")
            if MIN_DISTANCE_M <= d.distance_m <= max_m]
    # 2026-11-18：严格色域（V>=150）在强背光/阴影里可能全军覆没，
    # 这时退一步用宽松色域，但只认真三角形，防止"一没检到就开始框人"。
    if not dets:
        dets = [d for d in _detect(image, CONE_BLUE_RANGES_LOOSE, "cone_blue",
                                   strict_shape=True)
                if MIN_DISTANCE_M <= d.distance_m <= max_m]
        # 现场必须能看见"我现在在用兜底"——否则会误以为是正常检出。
        # 2s 节流，避免阴影里每帧刷屏。
        global _BACKUP_WARN_T
        _tn = time.monotonic()
        if dets and (_tn - _BACKUP_WARN_T) > 2.0:
            _BACKUP_WARN_T = _tn
            log.warning("【锥桶】严格色域(V>=150)无结果，用兜底色域(V>=90)+三角形状识别 %d 个"
                        "（光线偏暗或锥桶在阴影里）", len(dets))
    dets.sort(key=lambda d: (d.distance_m if d.distance_m > 0 else 99.0))
    
    # 调试画图
    if dets:
        try:
            debug_img = image.copy()
            h, w = image.shape[:2]
            # 画一条黄线标出 ROI 边界
            cv2.line(debug_img, (0, int(h * ROI_TOP_RATIO)), (w, int(h * ROI_TOP_RATIO)), (0, 255, 255), 2)
            # 画一条红线标出 CY_MIN 边界
            cv2.line(debug_img, (0, int(h * CY_MIN)), (w, int(h * CY_MIN)), (0, 0, 255), 2)

            for d in dets:
                x1 = int((d.cx - d.w/2) * w)
                y1 = int((d.cy - d.h/2) * h)
                x2 = int((d.cx + d.w/2) * w)
                y2 = int((d.cy + d.h/2) * h)
                cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                dist_str = f"{d.distance_m:.1f}m w:{d.w:.2f}"
                cv2.putText(debug_img, dist_str, (x1, max(y1-5, 15)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
            dbg_dir = os.path.expanduser("~/5G/logs/debug")
            os.makedirs(dbg_dir, exist_ok=True)
            cv2.imwrite(os.path.join(dbg_dir, "cone_debug.jpg"), debug_img)
        except Exception:
            pass
            
    return dets
