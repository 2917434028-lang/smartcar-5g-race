"""停车区黄色胶带检测（红底鲁棒版）。

2026-11-14 真图实测（树莓派 park_yb_*.jpg）：
  红色塑胶跑道上，黄胶带的 HSV 色相会从 17 一路滑到 1（背景红光的漫反射污染），
  旧判据 inRange(H=15..40) 只抓到最亮的一小段，整条胶带轮廓面积不足 300 被丢弃
  -> 两张真图 detect_park_tape 都返回空，状态机只能靠 14s 超时兜底。

改法：主判据换成 G-B 通道差（黄=绿蓝差大，红底=绿蓝差≈0），对光照/色相漂移不敏感；
HSV 黄色只作补充。这样红跑道上的黄带能稳定成条。
"""
from __future__ import annotations

from typing import List

import cv2
import numpy as np

from common import Detection
from vision.common import distance_from_bbox

# ---- 判据 ----
# 2026-11-27 11:53 现场（H65，车头前 1~3m，正午强光）实测：
#   胶带被太阳直射后"发白"，最亮处 BGR=(145,205,240) HSV=(19,100,240) G-B=60；
#   但整条带子大部分像素 G-B 只有 20~40（P95=12 是红跑道的水平）。
#   原 GB_MIN=42 只抓到最亮的十几个点，掩码断裂、面积不到 240 -> 整条丢弃。
#   红跑道 G-B 中位 5~6（P95=12），所以 22 仍然是安全门（不会把跑道判成黄）。
GB_MIN = 22          # G-B 通道差：反光黄胶带实测 20~60，红跑道 ≈ 3~12
G_MIN = 100          # 绿通道下限，压掉暗处噪声
R_MIN = 130          # 红通道下限，黄一定红也高（纯绿草会被排除）
# 2026-11-27 11:55：240 -> 150。反光下胶带最亮区只有 150~200px，240 会整条丢。
# 当年提 240 是为了挡 sp2 里 cx≈0.11~0.21 的误检，而 cx 门（0.25~0.75）已经把它们
# 挡干净了（那段注释自己写了"加 cx 门后误检归零"），所以这里可以放宽。
# 现在配横向闭运算，一条 3~5m 外的胶带实测能稳定到 300~400px。
MIN_AREA = 150
MAX_AREA_RATIO = 0.55
MIN_LONG_PX = 26     # 胶带条最短长度（320 宽下远处胶带约 30~160px）
MIN_THICK_PX = 4     # 胶带条最短厚度（10cm 胶带在 320 宽下约 6~10px，留余量）
ROI_TOP_RATIO = 0.35 # 胶带最远出现在画面中部，别整幅算（省 CPU、少误检）

# 横向合理性门（2026-11-14 实测加）：停车区黄线在车正前方，
# 真图 park_yb_fixed.jpg 实测 cx=0.469；而 sp2.mp4（根本没有停车区）里
# 92.6% 的帧都误检出"黄胶带"，全部贴在画面左边缘 cx≈0.11~0.21。
# 只靠 cy/距离判据挡不住这些误检：误检 cy 中位 0.717 > 状态机的 0.62 门限，
# 会让 PARK_CREEP 误判"胶带到位"。加 cx 门后误检归零、真检测不受影响。
TAPE_CX_MIN = 0.25
TAPE_CX_MAX = 0.75


def _yellow_mask(image: np.ndarray) -> np.ndarray:
    """红底鲁棒的黄胶带掩码：G-B 通道差为主，HSV 黄色为辅。"""
    b = image[:, :, 0].astype(np.int16)
    g = image[:, :, 1].astype(np.int16)
    r = image[:, :, 2].astype(np.int16)
    m_gb = ((g - b) > GB_MIN) & (g > G_MIN) & (r > R_MIN)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # S 下限 90 -> 55：反光把饱和度打到 90 以下（实测 S=87~101），原来会漏掉半条带子
    m_hsv = cv2.inRange(hsv, np.array([8, 55, 90]), np.array([45, 255, 255])) > 0

    mask = ((m_gb | m_hsv).astype(np.uint8)) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # 2026-11-27 11:55：反光下 G-B 在门限附近抖动，同一条胶带会断成 2~3 段
    # （实测 162 + 86 + 30 px，每段都过不了 MIN_AREA）。
    # 胶带是**横向**长条，所以只用横向核连缝，不会把上下两条平行线粘成一块。
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 21), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask


def detect_park_tape(image: np.ndarray) -> List[Detection]:
    if image is None or image.size == 0:
        return []

    h, w = image.shape[:2]
    roi_top = int(h * ROI_TOP_RATIO)
    roi = image[roi_top:h, :]

    mask = _yellow_mask(roi)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    out: List[Detection] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < MIN_AREA:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        # 胶带是细长条（可能是斜的）：按 minAreaRect 长宽判，不用填充率——
        # 斜放细条的 bbox 填充率只有 0.12，用填充率会把真胶带全滤掉。
        (_rc, (rw, rh), _ang) = cv2.minAreaRect(cnt)
        short_side, long_side = min(rw, rh), max(rw, rh)
        if long_side < MIN_LONG_PX or short_side < MIN_THICK_PX:
            continue
        # 明显竖着的（长边沿 y）多半是黄色衣服/标杆，丢掉
        if bh > 0 and bw / float(bh) < 0.55 and bh > 40:
            continue
        area_ratio = area / float(w * h)
        if area_ratio > MAX_AREA_RATIO:
            continue

        y_bottom = y + bh + roi_top
        cx = (x + bw / 2.0) / w
        if not (TAPE_CX_MIN <= cx <= TAPE_CX_MAX):
            continue          # 贴边的黄块是跑道反光/杂物，不是停车线
        out.append(Detection(
            label="park_tape",
            cx=cx,
            cy=(y + bh / 2.0 + roi_top) / h,
            w=bw / float(w),
            h=bh / float(h),
            area_ratio=area_ratio,
            distance_m=distance_from_bbox(y_bottom, h),
            confidence=0.9,
        ))

    # 近的先返回：状态机取第一条就当"最近的胶带"
    out.sort(key=lambda d: d.distance_m if d.distance_m > 0 else 99.0)
    return out
