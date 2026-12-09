"""蓝色挡板检测：允许大面积/怼脸，但保留形状和位置过滤防误检。"""
from __future__ import annotations
from typing import List
import cv2
import numpy as np
from common import Detection
from vision.common import distance_from_bbox

# 2026-11-20 16:52：距离**不能用 distance_from_bbox**。
# 它走的地平线标定是 y0=0.437（旧相机角度），挡板底部实测 y_norm=0.265 ——
# 落在"地平线以上"，函数直接返回 -1。任务层 barrier_near 要求 `0 < dist`，
# 于是永远不进 PARK_APPROACH（现场"检测到了但没进泊车"就是这个）。
# 改用针孔模型按**框高**反推：0.5m 高的挡板在 320x240(crop) 下 k≈110，
# 实测 24px 高 -> 4.6m，与旧标定同量级但不依赖地平线位置。
# ⚠ 2026-12-05 20:19 现场卷尺标定（用户："车在挡板1.5m"）：
#   实拍框高 bh=118px 时实际距离 1.50m -> K = 1.50 x 118 = 177。
#   原 110 报 0.93m，**偏近 38%**（4m 实际只报 2.5m，6m 只报 3.7m）。
#   取 170（框比挡板略宽、框高偏大 5% 左右，留一点余量）。
#   改完 park_stop_dist_m 等所有距离门才对应真实米数。
_K_DIST = 170.0


def _barrier_dist(bh_px: float) -> float:
    if bh_px <= 0:
        return -1.0
    return float(_K_DIST / float(bh_px))


def detect_barrier(image: np.ndarray) -> List[Detection]:
    if image is None or image.size == 0:
        return []
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    med_v = float(np.median(image[:, :, 1]))
    blue_v = int(min(110, max(70, med_v * 1.15)))
    # 2026-11-17 室内实测：光线暗时蓝布饱和度常在 120~150、V 也低，
    # 旧 S>=150 直接把整块挡板滤没（用户现场反馈"挡板识别不出来"）。
    # 这里把 S 降到 120、V 下限单独留 55（原 min 70），面积也放宽到 300。
    # ---- 2026-11-20 16:20 现场：场上的"蓝色挡板"其实是**浅蓝周转箱** ----
    # 实测那块箱子的 HSV：H 中位 105（在 105~118 内）、**S 中位 82**（p90 只有 97）、
    # V 233。S>=120 一帧都不可能命中。所以饱和度下限必须降。
    # 16:27~16:41 连测三次，同一块箱子的饱和度随阳光一路掉：
    #   S=82（树荫）-> 67（斜射）-> **54**（正对强光，V=246 几乎发白）。
    #   而车头是 H=119 S=96 V=102、远处建筑是 V=115~123 的灰。
    #   => **S 完全不能当颜色门**（真挡板比车头 S 还低），只有 V 稳定。
    #   S 下限因此放到 30（只排掉纯白 S<25 和灰），区分全靠下面的 V 门。
    # 配套放宽（否则仍永远 MISS，见下方逐条）：
    #   面积 300 -> 180   ：3m 外箱子只有 19x25≈260px，扣掉边缘只剩 180 出头
    #   位置 cy>=0.35 -> 0.28：远处挡板贴着地平线（实测 cy 0.31）
    #   solidity 0.55 -> 0.45：塑料箱有横楞，填充度实测 0.546，差一点被拒
    # ⚠ 放宽后天空（H 也在 100~110）更容易连成片，靠下面 area_ratio>0.35 的
    #    豁免分支加 cy 门挡住，见那里。
    lower_blue = np.array([103, 30, min(50, blue_v)])
    upper_blue = np.array([120, 255, 255])
    mask = cv2.inRange(hsv, lower_blue, upper_blue)
    # 2026-11-20 16:42：7x7 -> 5x5。S 降到 30 后噪点多，7x7 的 close 会把
    # 邻近的杂点连进挡板框（b5 帧：真箱子 20x33 被撑成 54x42，solidity 掉到 0.24）。
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        # 2026-11-20 16:45：180 -> 120。4.6m 外的周转箱只有 21x26≈270px，
        # 面积门和填充度门都在噪声边缘 —— 同一位置相邻两帧，一帧过一帧不过
        # （area 273 vs 280、solidity 0.44 vs 0.36）。小目标靠 V 门挡建筑就够了。
        if area < 120:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        cx = (x + bw / 2) / w
        cy = (y + bh / 2) / h
        area_ratio = area / float(w * h)
        # 2026-11-20 16:20：车头自己的蓝色装饰/反光在画面最底部连成一条
        # 38x12 的横向长条（aspect 3.6、cy 0.97）。S 放宽到 85 之后它会被
        # 当成"挡板就在脚下"（dist 0.12m），发车握手和泊车选位全被带偏。
        # 判据：贴底（cy>0.90）且很薄（bh<20px）—— 真挡板怼脸时 bh 一定远大于 20。
        if cy > 0.90 and bh < 20:
            continue
        # 2026-11-20 16:25/16:41：**V（亮度）是唯一稳定的判别维度**。
        #   · 画面底部（cy>0.85）：车头是深色件 V~90~102 -> V<130 排除；
        #   · 远处（cy<=0.85）：灰色建筑/看台 V~115~123 -> V<150 排除；
        #     真挡板无论多远都是浅蓝 V 230~250。
        # ⚠ V 只统计**框内的蓝色像素**（H100~125 & S>=30），不能对整个 bbox
        #   求中位：bbox 里大半是红跑道（V 低），中位会被拉到 120 以下，
        #   真挡板就被误杀了（16:41 第一次改就踩了这个坑）。
        _v_med = None
        _roi = hsv[y:y + bh, x:x + bw].reshape(-1, 3)
        if _roi.size:
            _sel = _roi[(_roi[:, 0] >= 100) & (_roi[:, 0] <= 125) & (_roi[:, 1] >= 30)]
            if _sel.size:
                _v_med = float(np.median(_sel[:, 2]))
        if _v_med is not None:
            if cy > 0.85 and _v_med < 130.0:
                continue
            if cy <= 0.85 and _v_med < 150.0:
                continue
        # 大面积（怼脸发车/整幅蓝布）：豁免形状门，但**不能豁免位置门**。
        # 2026-11-20：S 降到 85 后天空也会被连成大块，不挡 cy 会变成
        # "整个上半幅都是挡板"，发车握手直接误触发。
        if area_ratio > 0.35:
            if cy < 0.30:
                continue
            out.append(Detection(label="barrier", cx=cx, cy=cy, w=bw/w, h=bh/h,
                                 area_ratio=area_ratio, distance_m=_barrier_dist(bh), confidence=0.99))
            continue
        # 位置过滤：发车怼脸已豁免；停车区远挡板从画面顶垂下（y≈0 且 bh 大）。
        # 画面中上部的悬空蓝布（y>0 且不够高）一律拒绝。
        # 2026-11-20：0.35 -> 0.28 -> 0.18（远处周转箱实测 cy 0.21~0.31）。
        # 2026-11-20 16:27：0.28 -> 0.18。实测车位到挡板 4m 时箱子 cy 只有 0.21，
        # 0.28 会把它当"悬空蓝布"拒掉（远处挡板本来就贴着地平线）。
        # 2026-11-20 16:50：0.18 -> 0.10。相机压得低时车头占了下半幅 40%，
        # 挡板被挤到地平线附近（实测 cy 0.15），0.18 的门直接把它拒了。
        # 放宽到 0.10 是安全的：地平线以上的建筑/看台 V=115~135，会被下面的
        # V>=150 门挡住（真挡板 V 200~250）。
        if cy < 0.10 and not (y <= 2 and bh >= 100):
            continue
        # 2026-11-20 16:53：贴边窄条不是挡板。实测画面最右 cx=0.97 的 18x59 竖条
        # 被算成"1.86m 的挡板"，会让 barrier_near 误成立、车提前进泊车。
        # 真挡板怼脸时 bh 一定远大于 60，所以按"贴边且不高"排除。
        if (cx < 0.08 or cx > 0.92) and bh < 60:
            continue
        if not (0.3 < bw / max(1, bh) < 4.0):
            continue
        rect_area = bw * bh
        solidity = area / float(rect_area) if rect_area > 0 else 0
        # 2026-11-20 16:42：0.55 -> 0.35。浅蓝周转箱在强光下边缘发白（S 低），
        # 轮廓围出来的填充度只有 0.36~0.56；真挡板是实心块，仍远高于杂点。
        if solidity < 0.30:
            continue
        out.append(Detection(label="barrier", cx=cx, cy=cy, w=bw/w, h=bh/h,
                             area_ratio=area_ratio, distance_m=_barrier_dist(bh), confidence=0.9))
    return out
