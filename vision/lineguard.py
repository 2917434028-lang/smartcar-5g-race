"""线级物理校验：车道线必须压在白漆上。

为什么需要这一层
----------------
2026-11-14 对 sp2.mp4 逐帧审计（tools/lane_frame_audit.py）发现：
52.5% 的帧里两条"检测线"在画面底部几乎没有一个白色像素，
也就是说线根本不在白漆上，err 却是有效的、还会进融合。

来源很具体：
  - HoughAgile / LowLight 这类兜底引擎用 Canny 边缘或 Otsu 二值，
    蓝色挡板的竖直边、人的腿、阴影边界都会给出很"直"的线段；
  - 它们从不校验这条线是不是白漆，best_pair 一旦配上就保持 6 帧；
  - 融合又只看 confidence，于是伪造线把真线挤掉。

判据为什么可靠（实测分布是双峰的）
----------------------------------
真线：底部窗口内每一行都能找到白像素 -> support ≈ 1.0
假线：整段窗口没有一个白像素         -> support = 0.0
sp2.mp4 上实测 4 例真线全部 1.00、全部伪造线 0.00，中间没有灰区，
所以阈值取多少都不敏感（这里用 0.35，留足阴影/污渍余量）。

"每行是否有白像素"而不是"白像素占比"：车道线在画面里是斜的，
一条斜线穿过 x±half 的窗口时每行各有一小段白，占比会随斜率变化，
per-row 命中则基本恒为 1。这也让窗口可以开得比较小（不依赖斜率）。
"""

from __future__ import annotations

import cv2
import numpy as np

from common import LaneInfo

# 窗口：距画面底部 6px 起，向上 14 行（320x240 下即 y=220..234）
BAND_UP = 14
BAND_BOTTOM_MARGIN = 6
HALF = 8
# 比"地面中位数"亮多少算白。2026-11-19 强阳光实测失效：
#   红跑道被晒得 S/V 双高，ground_ref=149、白线只有 160~175（+12~23），
#   149+40=189 连真线都过不了（全场 support=0.00，guard 形同虚设）。
#   改成"逐行局部背景"（同一行去掉线窗口后的中位数）：白线比本行两侧
#   跑道亮 12~23，阴影里白线也比阴影亮，delta 可以降到 12~16 还稳。
BRIGHT_DELTA = 40
BRIGHT_MIN = 105


def _row_bg(gray_row: np.ndarray, a: int, b: int) -> float:
    """某一行的局部背景：取线窗口两侧近邻侧翼（±8~48px）的中位数。

    ⚠ 不能用整行中位数：车影只占一行的一部分（半行阴影半行阳光）时，
    整行中位数落在阳光侧，影子里的真白线（灰度比影内背景亮 14~20）会被
    "整行背景+delta"错杀。侧翼紧贴线的两侧，和线处在同一片光照里，
    影中线的背景就是影子的灰度 —— 这才是"白线比它脚下的地面亮"的本意。
    """
    n = gray_row.shape[0]
    lo_a = max(0, a - 48)
    hi_a = max(0, a - 8)
    lo_b = min(n, b + 8)
    hi_b = min(n, b + 48)
    flanks = []
    if hi_a > lo_a:
        flanks.append(gray_row[lo_a:hi_a])
    if hi_b > lo_b:
        flanks.append(gray_row[lo_b:hi_b])
    if not flanks:
        return float(np.median(gray_row))
    return float(np.median(np.concatenate(flanks)))


def ground_ref(gray: np.ndarray) -> float:
    """地面灰度基准：取画面下半部分的中位数。

    用中位数而不是均值：白线、阴影、人的腿是少数，中位数落在跑道本身上。
    不用固定阈值：红跑道白天 90~150、背光 60~90，固定阈值换个场景就失效。
    """
    h = gray.shape[0]
    roi = gray[int(h * 0.55):, :]
    if roi.size == 0:
        return 100.0
    return float(np.median(roi))


def support(gray: np.ndarray, x: float, ground: float,
            half: int = HALF, up: int = BAND_UP, slope: float = 0.0,
            search_up: int = 0, y_ref: float = 0.0,
            bright_delta: float = BRIGHT_DELTA,
            bright_min: float = BRIGHT_MIN,
            local_bg: bool = True) -> float:
    """线的白度支撑度：窗口内"有白像素的行"占比，0~1。

    x 是线在 y_ref 这一行上的横向位置（y_ref=0 表示画面底部 h-1）。
    slope 为 dx/dy：给定时窗口沿线的方向逐行平移，这样可以校验一条
    "底部落在阴影里、只有中上部可见"的线（sp2.mp4 上占一半以上帧）。

    y_ref 必须和 x 的基准行一致：低机位录制时线在底部会出画，探测行要沿线上移，
    此时 x 是那一行的位置，若仍按底部去扫就会整体偏 20~30px，真线被判悬空。

    search_up > 0 时，若当前窗口支撑不足，就沿着线继续往上滑动窗口，
    取沿途最好的那个窗口（最多上溯 search_up 行）。
    完全悬空的假线在任何一个窗口都找不到白像素，仍然会被判 0。
    """
    if x is None or x != x:
        return 0.0
    h, w = gray.shape[:2]
    if x < -HALF or x > w + HALF:
        return 0.0
    y_base = y_ref if (y_ref and y_ref > 0) else (h - BAND_BOTTOM_MARGIN)
    y_base = int(round(y_base))
    if y_base >= h:
        y_base = h - 1
    best = 0.0
    step = 4
    for shift in range(0, max(0, search_up) + 1, step):
        y1 = y_base - shift
        y0 = y1 - up
        if y0 < 0:
            break
        hits = 0
        total = 0
        for y in range(y1 - 1, y0 - 1, -1):
            # 由基准行位置反推该行位置：x(y) = x_ref + slope*(y - y_ref)
            xc = x + slope * (y - y_base)
            if xc < 0 or xc > w - 1:
                continue
            a = max(0, int(round(xc)) - half)
            b = min(w, int(round(xc)) + half + 1)
            seg = gray[y, a:b]
            if seg.size == 0:
                continue
            total += 1
            if local_bg:
                thr = _row_bg(gray[y], a, b) + bright_delta
            else:
                thr = ground + bright_delta
            if float(seg.max()) > thr and float(seg.max()) > bright_min:
                hits += 1
        if total >= 4:
            v = hits / float(total)
            if v > best:
                best = v
                if best >= 0.95:
                    break
    return best


def validate(info: LaneInfo, img_bgr: np.ndarray, min_support: float = 0.35,
             search_up: int = 40,
             bright_delta: float = BRIGHT_DELTA,
             bright_min: float = BRIGHT_MIN):
    """就地校验 info 的左右线，返回 (sup_l, sup_r)。

    校验不通过的线置 -1（"没观测到"），而不是留着让下游补一个看着合理的错值。
    两条都不过 -> valid=False。
    """
    if not info.valid or img_bgr is None or img_bgr.size == 0:
        return -1.0, -1.0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g = ground_ref(gray)
    yref = float(getattr(info, "probe_y", 0.0) or 0.0)
    sl = support(gray, info.left_px, g, slope=info.left_slope,
                 search_up=search_up, y_ref=yref,
                 bright_delta=bright_delta, bright_min=bright_min) if info.left_px > 0 else -1.0
    sr = support(gray, info.right_px, g, slope=info.right_slope,
                 search_up=search_up, y_ref=yref,
                 bright_delta=bright_delta, bright_min=bright_min) if info.right_px > 0 else -1.0
    if info.left_px > 0 and sl < min_support:
        info.left_px = -1.0
    if info.right_px > 0 and sr < min_support:
        info.right_px = -1.0
    if info.left_px <= 0 and info.right_px <= 0:
        info.valid = False
        info.error_px = 0.0
        info.confidence = 0.0
    return sl, sr
