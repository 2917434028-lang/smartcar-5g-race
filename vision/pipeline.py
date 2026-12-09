"""
视觉流水线：六层门控双引擎 + 强化S版
"""
from __future__ import annotations
import time
import cv2
import os
import logging
from collections import deque
from typing import Optional
import numpy as np

from common import Detection, LaneInfo, Perception
from vision import arrow, barrier, cone, crosswalk, lane, lineguard, sign, signal, park_tape
from vision import lane_centroid
from vision.undistort import Undistorter
from vision.common import configure_distance, resize_for_processing

log = logging.getLogger("vision.pipeline")


def _lowest_visible_y(a: float, b: float, w: float, y_max: float) -> float:
    """线 x = a*y + b 在 y<=y_max 的范围内，仍落在画面横向区间内的最大 y。

    用来处理"线在画面底部已经跑出左右边界"的情况：与其在底部取一个负数
    （下游一律丢弃），不如沿着线往上找到它还在画面里的那一行。

    注意：两个边界交点里可能有一个是负的（线在画面下方之外才穿出另一侧），
    那种交点必须丢掉 —— 之前把它当"最低可见行"返回 -1，结果整帧被判成
    "没有车道线"（sp2 f1450 就是这样，四条线全被丢）。
    """
    x = a * y_max + b
    if 0.0 <= x <= w - 1.0:
        return y_max
    if abs(a) < 1e-6:
        return -1.0
    best = -1.0
    for xb in (0.0, w - 1.0):
        yi = (xb - b) / a
        if 0.0 <= yi <= y_max and (best < 0.0 or yi < best):
            best = yi
    return best


def lane_center_at_bottom(left, right, lane_width: float, h: int, w: int,
                          min_gap: float = 20.0, vanish_y: float = 0.0,
                          max_probe_up: float = 0.22, exit_margin: float = 5.0):
    """把线模型 x = a*y + b 外推到底部（y = h-1），返回 (cx, lx, rx) 或 None。

    为什么必须统一到"底部"
    ----------------------
    三个几何引擎原来各算各的位置：
      HoughTracker      -> 在 0.55~0.95h 逐行求中心再取均值（"中段视线"）
      HoughAgileTracker -> 同上
      LowLightTracker   -> 固定 h*0.75 处
      PureStableTracker -> 场景底部（脚下）
    这等于四个引擎在回答"车前方 2~4m 处车道中心在哪"和"脚下在哪"两种不同
    的问题。sp2_fixed 实测 Hough 均值 -11.8px、AGILE +17.8px、STABLE -3.1px，
    融合时就在两套视线之间跳，表现为过弯回打（config 里那条"开启 enable_hough
    后 RMS 变大"的注释，根因就在这里，不是 Hough 不准）。

    自适应探测行（2026-11-14 三期）
    ------------------------------
    低机位录制时相机俯角很小，车道线在画面里非常斜（dx/dy 能到 1.0 以上）。
    这种线外推到底部会跑到画面外（sp2 f1450 实测左线 -32、右线 +382），
    于是一个本来清晰可见的车道被四个引擎同时判成"没线"。
    做法：先看底部；若任一条线在底部已出界，就沿着线往上找到两条线都还在
    画面内的最低一行 y_probe。若配置了 vanish_y（消失点纵坐标），再把
    该行上的横向偏差按透视比例放大回"画面底部等效值"，这样不同帧、不同
    探测行给出的 err 仍然是同一个物理量，控制端不需要区别对待。

    left/right 为 (a, b) 或 None；单线时用 lane_width（全宽）补另一侧，
    但返回的 lx/rx 只反映真实观测，补出来的位置由上层 _complete_single_line
    统一处理，避免两处补全参数不一致。
    """
    if left is None and right is None:
        return None
    y_bot = float(h - 1)
    y_probe = y_bot
    if max_probe_up > 0:
        lo = y_bot * (1.0 - max_probe_up)
        # 2026-11-15：有线在中途出画（yv_min < 底部）时，探测行不再贴着出画行，
        # 而是上移 exit_margin 行。原因：实车跑道左线在 y≈173 出画到左边缘，
        # 旧逻辑把探测行压在出画行上，x 正好卡在 0/负数边界 → 陡斜率外推
        # 双稳态（实测左线位置 -49 ↔ +37 跳变，err 摆 +5↔+51，hw 摆 118↔160）。
        # 上移几行让两条线都完整落在画面内，lx/rx 来自拟合段的插值而非
        # 出画边界外推，读数才稳定。两线都到底部时维持 y_bot（sp2 行为不变）。
        yv_min = None
        for ln in (left, right):
            if ln is None:
                continue
            yv = _lowest_visible_y(ln[0], ln[1], float(w), y_bot)
            if yv < 0:
                return None
            yv_min = yv if yv_min is None else min(yv_min, yv)
        if yv_min is not None and yv_min < y_bot - 0.5:
            y_probe = max(lo, yv_min - exit_margin)
    if left is not None and right is not None:
        lx = left[0] * y_probe + left[1]
        rx = right[0] * y_probe + right[1]
        if rx - lx < min_gap:      # 两线相交或塌在一起，模型已经崩了
            return None
        cx = 0.5 * (lx + rx)
    elif left is not None:
        lx = left[0] * y_probe + left[1]
        cx = lx + lane_width * 0.5
        rx = -1.0
    else:
        rx = right[0] * y_probe + right[1]
        cx = rx - lane_width * 0.5
        lx = -1.0
    # 透视归一化：把"探测行上的偏差"放大成"画面底部的偏差"。
    # 只缩放中心，不动 lx/rx —— 那两个值是线在探测行上的真实观测位置，
    # 下游要拿它们做白度校验；放大后可能出画，校验就一定失败。
    if vanish_y > 0 and y_probe < y_bot - 0.5:
        span = y_probe - vanish_y
        if span > 1.0:
            k = (y_bot - vanish_y) / span
            mid = w / 2.0
            cx = mid + (cx - mid) * k
    return cx, lx, rx, y_probe

def _pair_vp_ok(l_cand, r_cand, roi_top: float, h: float, w: float) -> bool:
    """配对的消散点一致性（2026-11-19 强阳光实测）。

    影子边界/草地边缘是画面里最长的直线特征，"选最长"打分必选它们；
    沿线白度扫描也给满分（边界一侧就是亮跑道）。但真实车道线对必须
    向上汇聚到消散点——在整个地面区域内左线始终在左、右线始终在右，
    且越往上越窄。假线对会在地面区内交叉成 X（左线跑到右边去）。

    l_cand/r_cand: (x_per_y, b_x, length, x_bottom)，x(y)=a*y+b 为全图坐标。
    """
    a_l, b_l = l_cand[0], l_cand[1]
    a_r, b_r = r_cand[0], r_cand[1]
    x_l_top = a_l * roi_top + b_l
    x_r_top = a_r * roi_top + b_r
    tol = 0.10 * w
    # 左线在地面区顶部必须还在右线左边（X 交叉对直接否掉）
    if x_l_top > x_r_top + tol:
        return False
    # 必须向上收敛：顶部跨度 < 底部跨度（画面底部 y=h-1）
    x_l_bot = a_l * (h - 1) + b_l
    x_r_bot = a_r * (h - 1) + b_r
    width_top = x_r_top - x_l_top
    # 顶部跨度必须为正（左还在左）且小于底部跨度（向上收敛）
    return 0 <= width_top < (x_r_bot - x_l_bot)


def _pair_width_bounds(w: float, cfg: dict) -> tuple:
    """HOUGH 系配对宽度门（2026-11-19）。

    原来写死 0.30w~1.02w（320 宽下即 96~326px）：202 和 138 的配对全都
    放得进来，选谁全看线段长度——隔行配对就是这么来的。现在与 STABLE
    同源：lane_width_lo/hi × 2 × lane_half_width_px，场地标定
    （lane_half_width_px）改了这里自动收放。标定异常（区间倒挂）时
    退回旧边界，保证不比过去更糟。
    """
    ref_half = float(cfg.get("lane_half_width_px", 96.0))
    lo = float(cfg.get("lane_width_lo", 0.58)) * 2.0 * ref_half
    hi = float(cfg.get("lane_width_hi", 1.35)) * 2.0 * ref_half
    if lo >= hi:
        lo, hi = 0.30 * w, 1.02 * w
    # ⚠ 下限不能再用旧的 0.30w（320 宽下 =96px）：那是旧标定（全宽 230）的假设。
    # 2026-11-19 重标定后真车道全宽只有 86px，96 的下限把真车道对整个拒掉。
    # 只保留一个防噪声的小保底（8% 画面宽）。
    return max(0.08 * w, lo), min(1.02 * w, hi)


class HoughTracker:
    def __init__(self, w, h, cfg: dict):
        self.w = w
        self.h = h
        self.roi_top_ratio = 0.55
        self.roi_bottom_ratio = 0.98
        # 白漆掩码阈值（HSV 的 V 下限 / S 上限）。可配只是为了做 A/B：
        # 2026-11-15 用行驶录像实测 v_min 70→52→45、s_max 140→110，
        # Hough 有效帧一直停在 5/146（改之前 10/146），**说明它失效的原因
        # 不是"画面暗、白漆阈值太高"**，别再往这个方向调。
        # 默认值保持原样，行为不变。
        self.v_min = int(cfg.get("hough_v_min", 70))
        self.s_max = int(cfg.get("hough_s_max", 140))
        self.cfg = cfg
        # 2026-11-19 强阳光适配：S<140 的白掩码会把晒白的红跑道整片收进去
        # （实测全帧 S 中位 101，白线 S 也在 85~110，全局收紧必误杀）。
        # 加"行内局部对比度"门：白线比同一行两侧的跑道亮 12~23 个灰度，
        # 大片平坦的阳光跑道没有横向对比，直接从掩码里剔掉。
        # 0 = 关闭（保持旧行为）。
        self.mask_contrast = float(cfg.get("hough_mask_contrast", 0.0))
        # ---- 车道锁定（2026-11-19，"锁定脚下的车道"）----
        # 每帧从零重配对，会在线段长度波动时跳到邻道：同一车位两次运行分别锁
        # (46,277) 和 (0,216)，err 差 50px。真实车道是连续的——锁定后只把新线段
        # 关联到"车身左右两侧的槽位"（上一帧位置 ± gate），邻道线自然被排除；
        # 连续 lock_miss_max 帧找不到同侧线才解锁重配。
        self.lock_gate_px = float(cfg.get("lane_lock_gate_px", 28.0))
        self.lock_miss_max = int(cfg.get("lane_lock_miss_max", 6))
        self._lock_lx = -1.0   # 锁定的左线在画面底行(y=h-1)的 x
        self._lock_rx = -1.0
        self._lock_miss = 0
        self.canny_low = 40
        self.canny_high = 120
        self.hough_threshold = 15
        self.hough_min_line_length = 20
        # 2026-11-15 实车静止实测（65 帧，场景不动）：这段跑道近处车道线的
        # 真实斜率 |dx/dy| = 2.6（右线）~ 3.2（左线）。旧阈值 2.5 把**真线
        # 本身**判为"太斜"丢掉 —— 这就是 HOUGH 引擎在行驶录像上 146 帧只有
        # 5~10 帧有效的真正原因（此前误判为"画面暗"，白漆阈值 V>70→45 无效）。
        self.max_dx_per_dy = float(cfg.get("lane_max_dx_per_dy", 6.0))
        self.hough_max_line_gap = 80
        self.min_slope = float(cfg.get("lane_min_slope", 0.15))
        self.max_slope = 10.0
        self.cx = w // 2
        self.alpha = 0.35
        self.center_alpha = 0.4
        self.center_top_ratio = 0.55
        self.center_bottom_ratio = 0.95
        self.left_a, self.left_b = 0.0, 0.0
        self.right_a, self.right_b = 0.0, 0.0
        self.left_valid = False
        self.right_valid = False
        self.center = []
        self.lane_width = w * 0.65
        self.last_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.miss_frames = 0
        # 透视归一化参数（见 lane_center_at_bottom）；两个 Hough 类都要有，
        # 否则在 detect 里读不到 -> _safe 吞掉异常 -> 整条引擎静默失效。
        self.lane_vanish_y = float(cfg.get("lane_vanish_y", 0.0))
        self.lane_max_probe_up = float(cfg.get("lane_max_probe_up", 0.22))

    def reset(self):
        self.cx = self.w // 2
        self._lock_lx = -1.0
        self._lock_rx = -1.0
        self._lock_miss = 0
        self.left_valid, self.right_valid = False, False
        self.center = []
        self.lane_width = self.w * 0.65
        self.last_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.miss_frames = 0

    def detect(self, image: np.ndarray):
        info = LaneInfo(valid=False, error_px=0.0, confidence=0.0, center_px=float(self.cx), left_px=-1.0, right_px=-1.0)
        h, w = image.shape[:2]
        roi_top = int(h * self.roi_top_ratio)
        roi_bottom = int(h * self.roi_bottom_ratio)
        roi = image[roi_top:roi_bottom, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, np.array([0, 0, self.v_min]),
                                 np.array([180, self.s_max, 255]))
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if self.mask_contrast > 0:
            # 行内局部对比度门：白线比同行两侧亮，平坦的阳光跑道没有横向对比
            bg = cv2.blur(gray, (31, 1))
            white_mask = cv2.bitwise_and(
                white_mask, cv2.inRange(
                    gray.astype(np.int16) - bg.astype(np.int16),
                    int(self.mask_contrast), 255).astype(np.uint8))
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), self.canny_low, self.canny_high)
        edges = cv2.bitwise_and(edges, white_mask)
        self.last_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.last_mask[roi_top:roi_bottom, :] = edges
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, self.hough_threshold, minLineLength=self.hough_min_line_length, maxLineGap=self.hough_max_line_gap)
        left_cands, right_cands = [], []
        mid_x = w // 2
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = [int(v) for v in np.asarray(line).reshape(-1)[:4]]
                dx, dy = x2 - x1, y2 - y1
                # |dx|<=|dy| 是为"相机俯角正常、车道线在画面里接近竖直"写的。
                # 推车/低机位录制时俯角很小，纵向车道线在画面里反而很斜：
                # sp2.mp4 f1450 实测一条线从 (47,160) 到 (26,180)，dx/dy=1.05，
                # 被这条判据整条丢掉，那一帧四个引擎全部 invalid。
                # 放宽到 2.5 倍，横向标记（斑马线块 dx/dy 通常 >4）仍然过不来。
                if abs(dy) < 10 or abs(dx) > self.max_dx_per_dy * abs(dy): continue
                slope = dy / dx if abs(dx) > 1e-6 else 999
                if abs(slope) < self.min_slope or abs(slope) > self.max_slope: continue
                length = np.sqrt(dx*dx + dy*dy)
                # 模型用 x = a*y + b（下面 left_x/right_x 是逐行求 x）。
                # 旧版存的是 y = slope*x + b 的 (slope, intercept)，却按 x=a*y+b
                # 取值，量纲完全错：车道中心被算到画面外，err 动辄 +100px。
                x_per_y = dx / float(dy) if abs(dy) > 1e-6 else 0.0
                b_x = x1 - x_per_y * (y1 + roi_top)
                # 候选线的"底行位置"：x = a*y + b 在 y=h-1 外推。车道锁定和
                # 宽度/中心门都用这个口径（旧版用线段自身端点 y，不同线段的 y
                # 不同，同一个物理间距会被透视压缩成不同宽度）。
                x_bottom = x_per_y * (h - 1) + b_x
                # 边界过滤从 5 / w-5 放宽到 0 / w：车贴着某条线走时，
                # 那条线本来就压在画面最边缘（sp2 f1450 左线 x_bottom=1），
                # 旧的硬边界把它整条丢掉，配对失败 -> 整帧判"没线"。
                # 是否本车道交给锁定/宽度门/中心约束判断，不靠这条边界。
                if -0.10 * w <= x_bottom < mid_x:
                    left_cands.append((x_per_y, b_x, length, x_bottom))
                elif mid_x <= x_bottom <= 1.10 * w:
                    right_cands.append((x_per_y, b_x, length, x_bottom))

        # ---- 车道锁定优先（2026-11-19，"锁定脚下的车道"）----
        # 有锁：只做"关联"不做"重配"。每侧取离上一帧锁定位置最近、且在
        # lock_gate_px 内的线段——邻道的线离得远，自然进不来。
        # 跨度突变 >45%（换道/标定失效）或连续 lock_miss_max 帧缺线才解锁重配。
        best_pair = None
        if self._lock_lx > 0 or self._lock_rx > 0:
            l_pick = r_pick = None
            if self._lock_lx > 0 and left_cands:
                c = min(left_cands, key=lambda t: abs(t[3] - self._lock_lx))
                if abs(c[3] - self._lock_lx) <= self.lock_gate_px:
                    l_pick = c
            if self._lock_rx > 0 and right_cands:
                c = min(right_cands, key=lambda t: abs(t[3] - self._lock_rx))
                if abs(c[3] - self._lock_rx) <= self.lock_gate_px:
                    r_pick = c
            span_ok = True
            if l_pick is not None and r_pick is not None:
                expected = float(self._lock_rx - self._lock_lx)
                span = r_pick[3] - l_pick[3]
                span_ok = expected > 1.0 and 0.55 * expected <= span <= 1.45 * expected
            if span_ok and l_pick is not None and r_pick is not None:
                best_pair = (l_pick, r_pick)
                self._lock_lx, self._lock_rx = l_pick[3], r_pick[3]
                self._lock_miss = 0
            else:
                self._lock_miss += 1
                if self._lock_miss > self.lock_miss_max:
                    self._lock_lx = self._lock_rx = -1.0
                    self._lock_miss = 0

        if best_pair is None and self._lock_lx <= 0 and self._lock_rx <= 0:
            min_score = float('inf')
            if left_cands and right_cands:
                for l in left_cands:
                    for r in right_cands:
                        width = r[3] - l[3]
                        # 配对判据从"宽度必须接近已学的 lane_width±35%"改成
                        # "宽度物理上可能 + 中心必须在画面中央附近"。
                        # 中心约束才是"是否本车道"的本质判据：跨道配对时中心
                        # 离开画面中央半条车道以上。
                        _pw_lo, _pw_hi = _pair_width_bounds(w, self.cfg)
                        if _pw_lo <= width <= _pw_hi and abs(0.5 * (l[3] + r[3]) - mid_x) < 0.35 * w \
                                and _pair_vp_ok(l, r, roi_top, h, w):
                            score = -(l[2] + r[2])
                            if score < min_score:
                                min_score = score
                                best_pair = (l, r)
                if best_pair is not None:
                    # 新锁：记录这对线在底行的位置，之后按它做关联
                    self._lock_lx, self._lock_rx = best_pair[0][3], best_pair[1][3]
                    self._lock_miss = 0
        if best_pair:
            self.miss_frames = 0
            la, lb = best_pair[0][0], best_pair[0][1]
            ra, rb = best_pair[1][0], best_pair[1][1]
            self.left_a = self.left_a * (1 - self.alpha) + la * self.alpha if self.left_valid else la
            self.left_b = self.left_b * (1 - self.alpha) + lb * self.alpha if self.left_valid else lb
            self.left_valid = True
            self.right_a = self.right_a * (1 - self.alpha) + ra * self.alpha if self.right_valid else ra
            self.right_b = self.right_b * (1 - self.alpha) + rb * self.alpha if self.right_valid else rb
            self.right_valid = True
            self.lane_width = self.lane_width * 0.5 + (best_pair[1][3] - best_pair[0][3]) * 0.5
        else:
            self.miss_frames += 1
            if self.miss_frames > 5:
                self.left_valid = False
                self.right_valid = False
        # 几何统一到底部外推（见 lane_center_at_bottom 的注释）：
        # 旧版在 center_top~bottom 逐行求中心取均值，得到的是"中段视线"，
        # 与 STABLE 的底部视线差 8~12px，融合时两套视线互相拉扯。
        if not (self.left_valid or self.right_valid):
            return info
        geom = lane_center_at_bottom(
            (self.left_a, self.left_b) if self.left_valid else None,
            (self.right_a, self.right_b) if self.right_valid else None,
            self.lane_width, h, w,
            vanish_y=self.lane_vanish_y, max_probe_up=self.lane_max_probe_up)
        if geom is None:
            return info
        mean_cx, lx_b, rx_b, y_ref = geom
        info.valid = True
        info.error_px = float(w * 0.5 - mean_cx)
        info.center_px = float(mean_cx)
        info.confidence = 0.95 if (self.left_valid and self.right_valid) else 0.6
        info.left_px = float(lx_b) if self.left_valid else -1.0
        info.right_px = float(rx_b) if self.right_valid else -1.0
        info.probe_y = float(y_ref)
        # 把线的方向一起带出去：白度校验要沿线采样，补全要靠它做平行外推
        info.left_slope = float(self.left_a) if self.left_valid else 0.0
        info.right_slope = float(self.right_a) if self.right_valid else 0.0
        return info


class PureStableTracker:
    def __init__(self, w, h, cfg: dict):
        self.w = w
        self.h = h
        self.roi_y_top = int(h * 0.65)
        self.cx = w // 2
        self.alpha = 0.25
        self.deadband = 3
        # 2026-11-14：基准半车道宽必须来自配置，且学习值要限幅。
        # 原实现 half_width 从 110 起步、检测到多宽就学多宽（下方 detect 里
        # half_width = width/2），在田径跑道上会学到 121 -> 跨度 242（应为 192），
        # 单线补全就整条偏 25px，且越学越偏。sp2.mp4 全片实测：跨度中位 266px，
        # 右线掩码覆盖率中位 0.01（86% 的帧根本没压在白线上）。
        self.base_half_width = float(cfg.get("lane_half_width_px", 96.0))
        self.hw_tol = float(cfg.get("lane_w_tol", 0.15))
        # 配对宽度门（2026-11-15）：见 VisionPipeline.__init__ 同名注释与 config。
        self.width_gate_lo = float(cfg.get("lane_width_lo", 0.55))
        self.width_gate_hi = float(cfg.get("lane_width_hi", 2.00))
        self.pair_center_tol = float(cfg.get("pair_center_tol", 0.35))
        self.half_width = int(round(self.base_half_width))
        self.offset = float(cfg.get("offset", 0))
        self.v_min_base = int(cfg.get("v_min", 60))
        self.s_max_base = int(cfg.get("s_max", 140))
        self.v_min = self.v_min_base
        self.s_max = self.s_max_base
        self.area_min = 15
        self.h_min = 3
        # 拟合斜率要求的最小线高（像素）。低于这个高度拟合出的斜率不可信，
        # 而只有斜率才能把"中上部的线"外推到脚下，所以门槛按可拟合性定，
        # 不再按"是否触底"定（见 detect 里的注释）。
        self.min_line_h = int(cfg.get("min_line_h", 18))
        self.aspect_max = 4.0
        self.w_max = w * 0.6
        self.edge_margin = 3
        self.kill_shadow = bool(cfg.get("kill_shadow", True))
        self.shadow_abs_v = int(cfg.get("shadow_abs_v", 70))
        self.shadow_min_area = int(cfg.get("shadow_min_area", 500))
        self.shadow_dilate = int(cfg.get("shadow_dilate", 11))
        self.center_reject = float(cfg.get("center_reject", 0.08))
        self.dark_reject_v = int(cfg.get("dark_reject_v", 70))
        self.adaptive_light = bool(cfg.get("adaptive_light", True))
        self.scene_mode = "normal"
        self.clahe_clip_base = float(cfg.get("clahe_clip", 1.5))
        self._clahe_clip = self.clahe_clip_base
        self.clahe = cv2.createCLAHE(clipLimit=self._clahe_clip, tileGridSize=(8, 8))
        self.last_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.last_width = -1.0

    def _adapt_to_lighting(self, image: np.ndarray) -> None:
        if not self.adaptive_light: return
        roi = image[self.roi_y_top:, :]
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mean_v = float(hsv_roi[:, :, 2].mean())
        sat_ratio = float((roi.max(axis=2) > 245).mean())
        clip = self.clahe_clip_base
        if mean_v < 85:
            self.scene_mode = "dark"
            self.v_min = max(45, self.v_min_base - 15)
            self.s_max = min(150, self.s_max_base + 10)
            clip = min(2.5, self.clahe_clip_base + 0.5)
            self.shadow_abs_v = 60
            self.dark_reject_v = 65
        elif sat_ratio > 0.10 or mean_v > 205:
            self.scene_mode = "harsh" if sat_ratio > 0.18 or mean_v > 220 else "bright"
            self.v_min = self.v_min_base
            self.s_max = self.s_max_base
            clip = max(1.0, self.clahe_clip_base - 0.5)
            self.shadow_abs_v = 80
            self.dark_reject_v = 80
        else:
            self.scene_mode = "normal"
            self.v_min = self.v_min_base
            self.s_max = self.s_max_base
            clip = self.clahe_clip_base
            self.shadow_abs_v = 70
            self.dark_reject_v = 75
        if abs(self._clahe_clip - clip) > 0.05:
            self._clahe_clip = clip
            self.clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))

    def _center_shadow_mask(self, gray: np.ndarray) -> np.ndarray:
        h, w = gray.shape
        blur = cv2.GaussianBlur(gray, (21, 21), 0)
        core = gray < self.shadow_abs_v
        ring = ((blur.astype(np.int16) - gray.astype(np.int16)) > 28) & (gray < self.shadow_abs_v + 35)
        shadow = (core | ring).astype(np.uint8) * 255
        shadow = cv2.morphologyEx(shadow, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
        shadow = cv2.morphologyEx(shadow, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(shadow, connectivity=8)
        cleaned = np.zeros_like(shadow)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < self.shadow_min_area: continue
            cx = centroids[i][0]
            if not (w * 0.20 < cx < w * 0.80): continue
            cleaned[labels == i] = 255
        if cleaned.mean() > 0.40 * 255: return np.zeros_like(shadow)
        k = self.shadow_dilate | 1
        return cv2.dilate(cleaned, np.ones((k, k), np.uint8), iterations=1)

    def reset(self):
        self.cx = self.w // 2
        self.last_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.last_width = -1.0

    def detect(self, image: np.ndarray):
        info = LaneInfo(valid=False, error_px=0.0, confidence=0.0, center_px=float(self.cx), left_px=-1.0, right_px=-1.0)
        if image is None or image.size == 0: return info
        self._adapt_to_lighting(image)
        g_channel = image[:, :, 1]
        g_eq = self.clahe.apply(g_channel)
        g_blur = cv2.medianBlur(g_eq, 3)
        _, thresh = cv2.threshold(g_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_open)
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, np.array([0, 0, self.v_min]), np.array([180, self.s_max, 255]))
        thresh = cv2.bitwise_and(thresh, white_mask)
        if self.kill_shadow:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray_eq = self.clahe.apply(gray)
            shadow = self._center_shadow_mask(gray_eq[self.roi_y_top:, :])
            roi_thresh = thresh[self.roi_y_top:, :].copy()
            roi_thresh[shadow > 0] = 0
            thresh = thresh.copy()
            thresh[self.roi_y_top:, :] = roi_thresh
        roi = thresh[self.roi_y_top:, :]
        self.last_mask = thresh
        # 2026-11-20：把"实际喂给行扫描的那张图"（crop+resize 之后）留一份，
        # 录像左半用它而不是全幅 img_raw —— 否则复盘时看到的画面和检测输入
        # 不是同一张（crop 0.75 的差异全被藏起来了）。
        self.last_lane_img = image.copy()
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        gray_full = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_roi = gray_full[self.roi_y_top:, :]
        mid_screen = self.w // 2
        # 2026-11-19 重标定（车道=相邻两条白线，全宽 86px）：车道线本身就离画面
        # 中心很近（车居中时 ±43px，偏 30px 时仅 13px），再以"画面中心"拒中路
        # 轮廓会把真线拒掉（现场 STABLE 只剩右线的直接原因）。改以**当前车道
        # 中心估计 self.cx** 为圆心——车头正前方的噪声（自影/车头）在圈内，
        # 车道线（离车道中心至少一个半宽）在圈外。半径取 min(配置比例, 半个标定半宽)。
        band = int(min(self.w * self.center_reject, max(8, 0.15 * self.base_half_width)))
        valid_boxes = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            area = cv2.contourArea(c)
            if area < self.area_min or bh < self.h_min: continue
            if bw > bh * 2.0: continue
            if bw > bh * self.aspect_max or bw > self.w_max: continue
            center_x = x + bw / 2
            if center_x < self.edge_margin or center_x > self.w - self.edge_margin: continue
            cmask = np.zeros(gray_roi.shape, dtype=np.uint8)
            cv2.drawContours(cmask, [c], -1, 255, -1)
            vals = gray_roi[cmask > 0]
            if vals.size and float(vals.mean()) < self.dark_reject_v: continue
            # ---- 用"线的底部位置"而不是 bbox 中心（2026-11-14）----
            # 车道线在画面里是斜的：bbox 中心在线的中段，而车实际位置对应的是
            # 线在画面最底部（脚下）的横向坐标。用 bbox 中心会让 err 系统性偏大，
            # sp2.mp4 上实测偏差中位 +33px、与像素真值同号率只有 25%。
            pts = c.reshape(-1, 2)
            # 斜率 + 底部外推（2026-11-14 二期）：
            # 旧版要求"线的下端必须接近 ROI 底部"（y_max >= roi_h-12），
            # 这等于只认延伸到脚下的线。sp2.mp4 逐帧统计：只有 48.8% 的帧在
            # y>=190 有可配对的线，另外一半的线只出现在 y=140~200（相机俯角小，
            # 近处地面被阴影和红跑道占满）。这些帧以前一律判"没线"，
            # 于是 61.7% 的帧 INVALID，车实际在开环跑。
            # 现在改用拟合外推：x = a*y + b，把线延长到画面底部再取位置，
            # 只要线本身够长、斜率合理，就不需要它真的触底。
            if bh < self.min_line_h:
                continue
            try:
                # 轮廓点左右边缘对称，polyfit 得到的是线的中心线
                a_fit, b_fit = np.polyfit(pts[:, 1].astype(np.float32),
                                          pts[:, 0].astype(np.float32), 1)
            except Exception:
                a_fit, b_fit = 0.0, float(center_x)
            if abs(a_fit) > 2.5:
                # 320 宽下 |dx/dy|>2.5 基本是横向标记（斑马线块、起跑线）
                continue
            foot_x = float(a_fit * (roi.shape[0] - 1) + b_fit)
            if foot_x < -40 or foot_x > self.w + 40:
                continue
            # 中路噪声拒收（2026-11-19 移到外推之后）：斜线的 bbox 中心在线的
            # 中段（如 shift=-30 合成帧右线 bbox 中心=166 恰好压画面中心），
            # 用 bbox 中心判"在车头正前方"会误杀真线。必须用**外推到底部的
            # foot_x** 对比当前车道中心估计 self.cx。
            if abs(foot_x - self.cx) < band:
                continue
            valid_boxes.append((foot_x, bw, float(a_fit)))
        left_cands = [vb for vb in valid_boxes if vb[0] < mid_screen - 10]
        right_cands = [vb for vb in valid_boxes if vb[0] > mid_screen + 10]
        # 期望位置用配置基准（不用学习值），避免"学偏了以后越选越偏"的正反馈
        expected_l = mid_screen - self.base_half_width
        expected_r = mid_screen + self.base_half_width
        left_pick = min(left_cands, key=lambda item: abs(item[0] - expected_l)) if left_cands else None
        right_pick = min(right_cands, key=lambda item: abs(item[0] - expected_r)) if right_cands else None
        left_line = left_pick[0] if left_pick else None
        right_line = right_pick[0] if right_pick else None
        left_slope = left_pick[2] if left_pick else 0.0
        right_slope = right_pick[2] if right_pick else 0.0
        target_cx = mid_screen
        calc_lx, calc_rx = -1, -1
        # ---- 车道宽度门（2026-11-14 二次修订）----
        # 旧版把配对宽度锁在 base±15%（192±29 = 163~221），用来防"跨两条跑道"。
        # 但 sp2.mp4 实测：这条跑道的车道边界线在画面底部间距约 265~310px
        # （与基准 err 反推一致），完全落在这个门外 —— 于是所有双线配对都被拒，
        # 帧帧退化成"单线 + 按 192 补"，补出的中心系统性偏 60px 左右，
        # 与用户基准 err（-11px）反号且差 4 倍。
        #
        # 换一个更本质的判据：**配对得到的中心必须靠近画面中心**。
        # 车在自己车道里，中心就该在画面中央附近；配到相邻车道时中心会
        # 偏出半条车道以上，被这条约束挡掉。宽度只做"物理上可能"的粗筛。
        # 2026-11-15 三次修订（实车录像逐帧审计）：
        # 旧门 0.55~2.00 倍 = 126~460px，几乎不过滤。今天实车录像
        # （run_video_20261115_110155）146 帧里，合法跨度中位 252px，
        # 但有 14 帧配到了 24/128/166/172/189/203px —— 这些帧的 left 在
        # 3~110px 之间来回跳（相邻帧跳 80px，0.07s 内物理上不可能），
        # 说明 left 的"线的身份"在换（本车道左线 ↔ 相邻线/探测行伪影）。
        # 后果：车道中心被拉向 160，**车实际在往左漂，err 却一直 ≈ -5~-13**，
        # 闭环据此只打 1~2°，漂移永远纠不回来（实车 7s 漂 27px、末段
        # 右线出画后直接 PRED+PRED 盲开）。现在倍率走配置 lane_width_lo/hi
        # （config 里是 0.85/1.35 = 196~310px，覆盖实测 245~288），越界的
        # 配对直接不认，退回单线补全（那条路有 lineguard 白漆校验 + 左右
        # 假设检验），比拿错配对算中心安全。代码内默认值仍是旧的 0.55/2.00，
        # 这样配置文件丢了也不会突然变严（pytest 对合成帧的跨度很敏感）。
        base = self.base_half_width
        w_lo = self.width_gate_lo * 2.0 * base
        w_hi = self.width_gate_hi * 2.0 * base
        pair_ok = False
        if left_line is not None and right_line is not None:
            width = right_line - left_line
            pair_center = 0.5 * (left_line + right_line)
            if (w_lo <= width <= w_hi
                    and abs(pair_center - mid_screen) < self.pair_center_tol * self.w):
                pair_ok = True
                target_cx = int(pair_center)
                calc_lx, calc_rx = left_line, right_line
                self.half_width = int(round(0.5 * width))
                self.last_width = width
                info.valid = True
                info.confidence = 0.95
        if not pair_ok:
            # 配对不合理：只保留离期望位置更近的那条真线，**不在这里补对侧**。
            # 补全统一交给 VisionPipeline._complete_single_line —— 那里有
            # "这条线是本车道左线还是右线"的假设检验和越界分级。
            # 两处各补一份是旧版的坑：参数不同（这里 half_width、那里
            # lane_half_width_px），切换瞬间 err 会跳 15~20px。
            dl = abs(left_line - (mid_screen - base)) if left_line is not None else 1e9
            dr = abs(right_line - (mid_screen + base)) if right_line is not None else 1e9
            if left_line is not None and right_line is not None:
                if dl <= dr:
                    right_line = None
                else:
                    left_line = None
            if left_line is not None:
                calc_lx, calc_rx = left_line, -1.0
                info.valid = True
                info.confidence = 0.5
            elif right_line is not None:
                calc_lx, calc_rx = -1.0, right_line
                info.valid = True
                info.confidence = 0.5
            else:
                return info
        target_cx += self.offset
        if calc_lx > 0 and calc_rx > 0 and (calc_lx < 0 or calc_rx > self.w):
            return info
        calc_lx = max(0, min(self.w, calc_lx))
        calc_rx = max(0, min(self.w, calc_rx))
        # 单线时 target_cx 没被赋过值（仍是 mid_screen），若照旧更新 self.cx
        # 就会把中心往画面中央拉 —— 等于"看见一条线就认为车居中了"。
        # 单线只报告观测位置，err 交给上层 _complete_single_line 统一算。
        if calc_lx > 0 and calc_rx > 0:
            calc_lx = max(0.0, min(float(self.w), calc_lx))
            calc_rx = max(0.0, min(float(self.w), calc_rx))
            if abs(target_cx - self.cx) > self.deadband:
                self.cx = int(self.alpha * target_cx + (1 - self.alpha) * self.cx)
            info.error_px = float(mid_screen - self.cx)
        info.center_px = float(self.cx)
        info.left_px = float(calc_lx) if calc_lx > 0 else -1.0
        info.right_px = float(calc_rx) if calc_rx > 0 else -1.0
        # 只有真实观测到的那一侧才带斜率；被补全的一侧斜率未知（0）
        info.left_slope = float(left_slope) if left_line is not None else 0.0
        info.right_slope = float(right_slope) if right_line is not None else 0.0
        return info


class LowLightTracker:
    def __init__(self, w, h, cfg: dict):
        self.w = w
        self.h = h
        self.roi_top_ratio = 0.55
        self.roi_bottom_ratio = 0.98
        self.cx = w // 2
        self.alpha = 0.25
        self.center_alpha = 0.4
        self.center_top_ratio = 0.55
        self.center_bottom_ratio = 0.95
        self.left_a, self.left_b = 0.0, 0.0
        self.right_a, self.right_b = 0.0, 0.0
        self.left_valid = False
        self.right_valid = False
        self.lane_width = w * 0.65
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self.last_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.lane_vanish_y = float(cfg.get("lane_vanish_y", 0.0))
        self.lane_max_probe_up = float(cfg.get("lane_max_probe_up", 0.22))

    def reset(self):
        self.cx = self.w // 2
        self.left_valid = False
        self.right_valid = False
        self.lane_width = self.w * 0.65
        self.last_mask = np.zeros((self.h, self.w), dtype=np.uint8)

    def detect(self, image: np.ndarray):
        info = LaneInfo(valid=False, error_px=0.0, confidence=0.0, center_px=float(self.cx), left_px=-1.0, right_px=-1.0)
        if image is None or image.size == 0: return info
        h, w = image.shape[:2]
        roi_top = int(h * self.roi_top_ratio)
        roi_bottom = int(h * self.roi_bottom_ratio)
        roi = image[roi_top:roi_bottom, :]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        g_eq = self.clahe.apply(gray)
        g_blur = cv2.GaussianBlur(g_eq, (5, 5), 0)
        sobel_x = cv2.Sobel(g_blur, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(g_blur, cv2.CV_64F, 0, 1, ksize=3)
        grad = np.sqrt(sobel_x**2 + sobel_y**2)
        grad = np.uint8(np.clip(grad, 0, 255))
        _, binary = cv2.threshold(grad, 40, 255, cv2.THRESH_BINARY)
        self.last_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.last_mask[roi_top:roi_bottom, :] = binary
        left_xs, right_xs = [], []
        mid_x = w // 2
        for y in range(0, binary.shape[0], 2):
            row = binary[y, :]
            indices = np.where(row > 0)[0]
            if len(indices) == 0: continue
            left_pts = indices[indices < mid_x]
            right_pts = indices[indices >= mid_x]
            if len(left_pts) > 0: left_xs.append((int(left_pts[0]), y))
            if len(right_pts) > 0: right_xs.append((int(right_pts[-1]), y))
        if len(left_xs) > 10 and len(right_xs) > 10:
            lx = np.array(left_xs)
            rx = np.array(right_xs)
            try:
                left_fit = np.polyfit(lx[:, 1], lx[:, 0], 1)
                right_fit = np.polyfit(rx[:, 1], rx[:, 0], 1)
                # polyfit 用的是 ROI 局部坐标 y_roi；全局 y = y_roi + roi_top。
                # x = m*y_roi + c = m*y_global + (c - m*roi_top)。
                # 旧版写成 +m*roi_top，边界整体偏移 2*m*roi_top≈110px，
                # 该兜底引擎实际上永远返回 valid=False。
                self.left_a, self.left_b = left_fit[0], left_fit[1] - left_fit[0] * roi_top
                self.right_a, self.right_b = right_fit[0], right_fit[1] - right_fit[0] * roi_top
                self.left_valid = True
                self.right_valid = True
                # 几何统一到底部外推：旧版固定 h*0.75，与 STABLE 的底部
                # 视线不是同一个位置，融合时会互相拉扯（见 lane_center_at_bottom）。
                geom = lane_center_at_bottom((self.left_a, self.left_b),
                                             (self.right_a, self.right_b),
                                             self.lane_width, h, w,
                                             vanish_y=self.lane_vanish_y,
                                             max_probe_up=self.lane_max_probe_up)
                if geom is None:
                    return info
                cx_bot, lx_bot, rx_bot, y_ref = geom
                if 0 < lx_bot < rx_bot < w:
                    self.cx = int(cx_bot)
                    info.valid = True
                    info.error_px = float(w/2 - self.cx)
                    info.center_px = float(self.cx)
                    info.confidence = 0.4
                    info.left_px = float(lx_bot)
                    info.right_px = float(rx_bot)
                    info.probe_y = float(y_ref)
                    info.left_slope = float(self.left_a)
                    info.right_slope = float(self.right_a)
            except Exception: pass
        return info


class HoughAgileTracker:
    def __init__(self, w, h, cfg: dict):
        self.w = w
        self.h = h
        self.cfg = cfg
        self.roi_top_ratio = 0.45
        self.roi_bottom_ratio = 0.98
        self.canny_low = 30
        self.canny_high = 90
        self.hough_threshold = 15
        self.hough_min_line_length = 25
        # 同 HoughTracker：真线 |dx/dy| = 2.6~3.2，旧阈值 3.0 正好卡在真线上，
        # Hough 端点抖动让它时通时不通 —— 静止画面下 err 仍抖 ±17px 即此。
        self.max_dx_per_dy = float(cfg.get("lane_max_dx_per_dy", 6.0))
        self.hough_max_line_gap = 80
        self.min_slope = float(cfg.get("lane_min_slope", 0.15))
        self.max_slope = 10.0
        self.cx = w // 2
        self.alpha = 0.35
        self.center_alpha = 0.4
        self.center_top_ratio = 0.55
        self.center_bottom_ratio = 0.95
        self.left_a, self.left_b = 0.0, 0.0
        self.right_a, self.right_b = 0.0, 0.0
        self.left_valid = False
        self.right_valid = False
        self.center = []
        self.lane_width = w * 0.65
        self.last_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.miss_frames = 0
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.lane_vanish_y = float(cfg.get("lane_vanish_y", 0.0))
        self.lane_max_probe_up = float(cfg.get("lane_max_probe_up", 0.22))
        # 配对宽度门（2026-11-15）。注意 AGILE 的"宽度"用的是线段端点差，
        # 两条线的下端点不一定在同一行，所以它天然比 STABLE 抖：实车录像
        # 146 帧跨度中位 252px，却出现 128/166/172px 的配对（跨度为真值的
        # 一半），相邻帧 left 跳 80px。旧门 0.30~1.02w（96~326px）全放行。
        # 注意：把这道门直接收紧会**更差**（实测 bad 帧 14→22：拒掉的配对
        # 退化成单线补全，补出来的跨度反而更不一致），所以这里只保留
        # 物理粗筛 0.45w~1.02w，lane_width_lo/hi 留给 STABLE 用。
        self.base_half_width = float(cfg.get("lane_half_width_px", 96.0))

    def reset(self):
        self.cx = self.w // 2
        self.left_valid, self.right_valid = False, False
        self.center = []
        self.lane_width = self.w * 0.65
        self.last_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.miss_frames = 0

    def detect(self, image: np.ndarray):
        info = LaneInfo(valid=False, error_px=0.0, confidence=0.0, center_px=float(self.cx), left_px=-1.0, right_px=-1.0)
        h, w = image.shape[:2]
        roi_top = int(h * self.roi_top_ratio)
        roi_bottom = int(h * self.roi_bottom_ratio)
        roi = image[roi_top:roi_bottom, :]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray_eq = self.clahe.apply(gray)
        edges = cv2.Canny(gray_eq, self.canny_low, self.canny_high)
        self.last_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.last_mask[roi_top:roi_bottom, :] = edges
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, self.hough_threshold, minLineLength=self.hough_min_line_length, maxLineGap=self.hough_max_line_gap)
        left_cands, right_cands = [], []
        mid_x = w // 2
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = [int(v) for v in np.asarray(line).reshape(-1)[:4]]
                dx, dy = x2 - x1, y2 - y1
                # 同 HoughTracker：低机位下纵向线的 dx/dy 可以接近 1.5
                if abs(dy) < 15 or abs(dx) > self.max_dx_per_dy * abs(dy): continue
                slope = dy / dx if abs(dx) > 1e-6 else 999
                if abs(slope) < self.min_slope or abs(slope) > self.max_slope: continue
                length = np.sqrt(dx*dx + dy*dy)
                x_per_y = dx / float(dy) if abs(dy) > 1e-6 else 0.0
                b_x = x1 - x_per_y * (y1 + roi_top)
                x_bottom = x1 if y1 > y2 else x2
                cx_line = (x1 + x2) / 2.0
                # 同 HoughTracker：边界不再硬砍，贴边的线也是真线
                if 0 <= cx_line < mid_x: left_cands.append((x_per_y, b_x, length, x_bottom))
                elif mid_x <= cx_line <= w: right_cands.append((x_per_y, b_x, length, x_bottom))
        best_pair = None
        min_score = float('inf')
        if left_cands and right_cands:
            for l in left_cands:
                for r in right_cands:
                    width = r[3] - l[3]
                    # 配对判据从"宽度必须接近已学的 lane_width±35%"改成
                    # "宽度物理上可能 + 中心必须在画面中央附近"。
                    # 旧判据在换场地后会把所有正确配对拒掉（真实宽度 265~310，
                    # 而 lane_width 初值 208、容差 135~281），于是一直退化成单线。
                    # 中心约束才是"是否本车道"的本质判据：跨一道配对时中心会
                    # 离开画面中央半条车道以上。
                    # 2026-11-15 试过把下限 0.30w 收到 0.45w：审计里 bad 帧
                    # 14 -> 22（SPAN 11 -> 19），因为拒掉的配对会退化成单线补全，
                    # 补出来的跨度反而更不一致。0.30w 保持不动。
                    _pw_lo, _pw_hi = _pair_width_bounds(w, self.cfg)
                    if _pw_lo <= width <= _pw_hi and abs(0.5 * (l[3] + r[3]) - mid_x) < 0.35 * w \
                            and _pair_vp_ok(l, r, roi_top, h, w):
                        score = -(l[2] + r[2])
                        if score < min_score:
                            min_score = score
                            best_pair = (l, r)
        if best_pair:
            self.miss_frames = 0
            la, lb = best_pair[0][0], best_pair[0][1]
            ra, rb = best_pair[1][0], best_pair[1][1]
            self.left_a = self.left_a * (1 - self.alpha) + la * self.alpha if self.left_valid else la
            self.left_b = self.left_b * (1 - self.alpha) + lb * self.alpha if self.left_valid else lb
            self.left_valid = True
            self.right_a = self.right_a * (1 - self.alpha) + ra * self.alpha if self.right_valid else ra
            self.right_b = self.right_b * (1 - self.alpha) + rb * self.alpha if self.right_valid else rb
            self.right_valid = True
            self.lane_width = self.lane_width * 0.5 + (best_pair[1][3] - best_pair[0][3]) * 0.5
        else:
            self.miss_frames += 1
            if self.miss_frames > 5:
                self.left_valid = False
                self.right_valid = False
        # 几何统一到底部外推（见 lane_center_at_bottom 的注释）：
        # 旧版在 center_top~bottom 逐行求中心取均值，得到的是"中段视线"，
        # 与 STABLE 的底部视线差 8~12px，融合时两套视线互相拉扯。
        if not (self.left_valid or self.right_valid):
            return info
        geom = lane_center_at_bottom(
            (self.left_a, self.left_b) if self.left_valid else None,
            (self.right_a, self.right_b) if self.right_valid else None,
            self.lane_width, h, w,
            vanish_y=self.lane_vanish_y, max_probe_up=self.lane_max_probe_up)
        if geom is None:
            return info
        mean_cx, lx_b, rx_b, y_ref = geom
        info.valid = True
        info.error_px = float(w * 0.5 - mean_cx)
        info.center_px = float(mean_cx)
        info.confidence = 0.95 if (self.left_valid and self.right_valid) else 0.6
        info.left_px = float(lx_b) if self.left_valid else -1.0
        info.right_px = float(rx_b) if self.right_valid else -1.0
        info.probe_y = float(y_ref)
        # 把线的方向一起带出去：白度校验要沿线采样，补全要靠它做平行外推
        info.left_slope = float(self.left_a) if self.left_valid else 0.0
        info.right_slope = float(self.right_a) if self.right_valid else 0.0
        return info


class VisionPipeline:
    def __init__(self, cfg: dict) -> None:
        self.width = int(cfg.get("width", 320))
        self.height = int(cfg.get("height", 240))
        self.half_width_px = float(cfg.get("lane_half_width_px", 96.0))
        # centroid 引擎的单侧补全半宽（跟 pure 隔离，避免动 lane_width_lo/hi 的标定基数）
        self._centroid_half = float(cfg.get("centroid_half_width_px", 70.0))
        # 2026-11-20 13:02：centroid 带状态版本——单侧锁定 + 跳变过滤（>50px 丢弃）
        self.centroid_tracker = lane_centroid.CentroidTracker(
            half_width_px=self._centroid_half,
            jump_limit_px=float(cfg.get("centroid_jump_limit_px", 50.0)),
            side_lock=bool(cfg.get("centroid_side_lock", True)))
        # 2026-11-20：**自适应车道半宽**。固定 96 只对"车道全宽 192"成立，
        # 而这条跑道实测跨度在 112~194 之间变（单车道/跨道/透视），单线补全用
        # 固定 96 会把中心补偏几十 px（用户实测 err 偏差 20+）。
        # 策略：双线配对成功时用实际跨度滑窗学习，单线补全时用学到的值。
        self._learned_half = self.half_width_px
        self._half_locked = False     # 是否已经学到过（用于日志/调试）
        # 2026-11-19：远景相机（H65）巡线时的裁切比例，1.0=不裁（见 process）
        self.lane_crop_ratio = float(cfg.get("lane_crop_ratio", 1.0) or 1.0)
        # ---- 近场遮挡保护（2026-11-19 15:45 录像实证）----
        # 现场有人横穿/站在车前时，画面近场被深色衣裤填满，视觉会锁到裤腿边缘，
        # err 在 -23~-76 之间乱翻（run_153736 v114：底部带中位 56、暗像素 54%；
        # 正常帧 126~144、0~14%）。判为遮挡就整帧作废走 PRED 保持，
        # 绝不跟着人腿边缘修方向，也不让这些帧进自动归零样本。
        self.occl_med_gray = float(cfg.get("occlusion_med_gray", 70.0))
        self.occl_dark_ratio = float(cfg.get("occlusion_dark_ratio", 0.45))
        # 2026-11-19：标定宽度门（_guard 对所有引擎的原始双线输出统一执行，
        # 含 LOW_LIGHT/AGILE 兜底——它们自己的 pairing 没有宽度门，会锁出
        # 隔两条道的假对 span≈295）。详见 _pair_width_bounds。
        self.pair_w_lo, self.pair_w_hi = _pair_width_bounds(self.width, cfg)
        self.signal_cfg = cfg.get("signal", {}) or {}
        self.vis_cfg = cfg  # 2026-11-18：给 crosswalk 等模块读 vision 段阈值
        self.enable_qr = bool(cfg.get("enable_qr", False))
        self.enable_arrow = bool(cfg.get("enable_arrow", True))
        self.enable_sign = bool(cfg.get("enable_sign", True))
        self.lane_algo = str(cfg.get("lane_algo", "track")).lower()
        self.enable_hough = bool(cfg.get("enable_hough", True))
        self.debug_mode = bool(cfg.get("debug", False))
        self.fps = float(cfg.get("fps", 20.0))
        self.hough = HoughTracker(w=self.width, h=self.height, cfg=cfg)
        self.track = PureStableTracker(w=self.width, h=self.height, cfg=cfg)
        self.low_light = LowLightTracker(w=self.width, h=self.height, cfg=cfg)
        self.hough_agile = HoughAgileTracker(w=self.width, h=self.height, cfg=cfg)
        self._warned = {}
        self.distance_calibrated = configure_distance(cfg)
        self.undistorter = None
        if bool(cfg.get("undistort", False)):
            und = Undistorter(str(cfg.get("calib_file", "camera_calib.npz")),
                              ref_size=(int(cfg.get("calib_width", 1280)),
                                        int(cfg.get("calib_height", 720))))
            self.undistorter = und if und.enabled else None
        self.timings: dict[str, float] = {}
        self.last_total_ms = 0.0
        # 本帧允许的检测标签（来自任务状态机 PHASE_ALLOW）。
        # None = 全跑（冷启动/遥控/未知阶段）。由 VisionThread 每帧更新。
        self.allow = None
        # cone_enable=False 时彻底不跑锥桶检测器（省 ~1/3 帧预算，见 thread.py 注释）
        self.cone_enable = bool(cfg.get("cone_enable", True))
        # 车道中心恒偏（px）。29 版行扫描以"画面中心 w/2"为车道中心，
        # 相机装偏时读数会带一个固定偏置（车上实测 +58px = 8° 舵），
        # 而这个值会同时污染控制层和任务层（锥桶按 center_px 判侧）。
        # 由 VisionThread 在发车前静止段学习，或手动填 config。正数 = 中心偏左。
        self.lane_offset_px = float(cfg.get("lane_offset_px", 0.0) or 0.0)
        # 2026-11-27：phase 4 时由 VisionThread 每帧置 True，跳过恒偏校正
        self.skip_lane_offset = False
        self.video_writer: Optional[cv2.VideoWriter] = None
        # 用绝对路径：实车从 ~/5G/logs 下面启动时，相对路径会落到别的 cwd
        _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        _dbg = os.path.join(_root, "logs", "debug")
        self.video_path = os.path.join(_dbg, "run_video_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4")
        self.debug_dir = os.path.join(_dbg, "vision_" + time.strftime("%H%M%S"))
        self._last_save_t = 0.0
        self.frame_cnt = 0
        self.last_engine = "NONE"
        self.is_single_mode = False
        # 存图频率：config 的 debug_fps（默认 2.0 = 每 0.5s 一张），0.2~5 之间钳位
        self.debug_fps = min(max(float(cfg.get("debug_fps", 2.0)), 0.2), 5.0)
        self._save_interval = 1.0 / self.debug_fps
        if self.debug_mode:
            # 2026-11-14 实车：logs/debug 被 sudo 跑过留下 root:root，pi 建子目录
            # 直接 PermissionError 把整个启动打挂。调试输出是辅助功能，
            # 建不出来就自动降级关掉，绝不能因此起不来车。
            try:
                os.makedirs(self.debug_dir, exist_ok=True)
            except OSError as exc:
                log.warning("debug 目录不可写(%s)，自动关闭 debug 输出: %s", self.debug_dir, exc)
                self.debug_mode = False
        self.filtered_error = 0.0
        self.err_alpha = float(cfg.get("err_alpha", 0.25))
        self.deadband_px = float(cfg.get("deadband_px", 4.0))
        self.max_err_jump_px = float(cfg.get("max_err_jump_px", 25.0))
        # 阶跃门：超限跳变先拒绝，连续同向超限若干帧才放行（见 process 内注释）
        self.jump_confirm_frames = max(1, int(cfg.get("jump_confirm_frames", 2)))
        self.hold_conf_scale = float(cfg.get("hold_conf_scale", 0.35))
        self._jump_hits = 0
        self._jump_dir = 0
        self.lost_keep_frames = 0
        self.max_lost_keep = int(cfg.get("max_lost_keep", 8))
        self.single_line_stable_cnt = 0
        self.single_line_require_frames = 2
        self.single_line_last_x = -1.0
        self.single_line_tolerance = 25.0
        # 单线补全的边界条件（见 _complete_single_line）
        self._hist_center = -1.0      # 最近一次"真实双线"的中心
        self._hist_ok = False
        self._hist_age = 0            # 距最近一次真实双线过了多少帧
        self.single_hist_max_age = 45
        self.single_max_shift_px = 45.0   # 两个假设都要求中心跳变超过它就放弃
        self.single_overflow_px = 26.0    # 外推线允许出画面的像素
        self.single_edge_px = 3.0        # 单线贴边（<3 或 >w-3）不补
        self._single_reject = 0           # 拒补计数（诊断用）
        # ---- 单线时间连续性（2026-11-19 B 方案）----
        # 单线只有一条参照，几何上无法自证身份（本车道左线/右线/邻道线都可能，
        # 现场实测：贴右线时被当成"居中"）。用车不可能一帧跳半条道这一物理事实约束：
        #   · 有历史 err：每帧只允许朝观测值小步修正（≤ single_step_limit_px），
        #     方向由观测与历史的差决定，不会一跳半条道；
        #   · 无历史（刚上电）：接受朴素几何解但限幅 ±single_boot_err_limit_px。
        self.single_step_limit_px = float(cfg.get("single_step_limit_px", 12.0))
        self.single_boot_err_limit_px = float(cfg.get("single_boot_err_limit_px", 20.0))
        self._hold_err = None             # 最近一次可信 err（双线帧或单线收敛值）
        # 没有真实双线历史时，单线只做 ±boot 限幅、不步行（否则错误身份会在
        # 4~5 帧内把 err "走"到错中心）。只有双线帧能把 hold 标成可信。
        self._hold_trusted = False
        # ---- 车道宽度自学习 ----
        # 固定 lane_half_width_px 只在标定过的那条赛道上成立。换场地/换相机高度，
        # 同一套代码算出的 err 会系统性偏差（sp2.mp4 实测：真实全宽 265~310px，
        # 配置 192，单线补全算出的中心偏 60px，err 与真值反号）。
        # 这里用"双线配对成功时的宽度中位数"在线估计，中位数抗单帧异常；
        # 只在单一引擎、双线、高置信时采样，避免把融合拼接出来的宽度学进去。
        self.width_hist: deque = deque(maxlen=90)
        self.width_min_samples = int(cfg.get("width_min_samples", 15))
        self.learned_half_width = 0.0
        # 配对宽度门（2026-11-15）：车道是刚体，跨度的帧间变化只能来自
        # 透视/横摆，不可能 ±20% 跳。跨度越界 = 配错线，直接不认。
        self.width_gate_lo = float(cfg.get("lane_width_lo", 0.55))
        self.width_gate_hi = float(cfg.get("lane_width_hi", 2.00))
        self.pair_center_tol = float(cfg.get("pair_center_tol", 0.35))
        # 线级物理校验：检测线必须在底部压在白漆上（见 vision/lineguard.py）。
        # 0.35 是保守值：实测真线 1.00 / 假线 0.00，取中间即可，留阴影余量。
        self.line_min_support = float(cfg.get("line_min_support", 0.35))
        # 2026-11-19 阳光适配：白度判据阈值可配（见 config.yaml 注释）
        self.line_bright_delta = float(cfg.get("line_bright_delta", 40.0))
        self.line_bright_min = float(cfg.get("line_bright_min", 105.0))
        self.enable_lineguard = bool(cfg.get("enable_lineguard", True))
        self.signal_every_n = max(1, int(cfg.get("signal_every_n", 3)))
        self._signal_tick = 0
        self._signal_cache = None
        # 消失点纵坐标（像素）。>0 时启用透视归一化：线在底部不可见、
        # 只能在中上部观测时，把偏差按透视放大回"底部等效值"。
        # 0 = 关闭（默认），实车相机看得到脚下时不需要它。
        self.lane_vanish_y = float(cfg.get("lane_vanish_y", 0.0))
        self.lane_max_probe_up = float(cfg.get("lane_max_probe_up", 0.22))
        # 逐帧诊断用：记录本帧各引擎/门控的中间量。
        # 只写一个 dict，不参与任何计算，实车开销可忽略；
        # tools/lane_frame_audit.py 靠它把"err 为什么是这个数"摊开看，
        # 避免在工具里复写一遍融合逻辑（复写=自证）。
        self.last_trace: dict = {}

    def reset_tracker(self):
        self.hough.reset()
        self.track.reset()
        self.hough_agile.reset()
        self.low_light.reset()
        self.filtered_error = 0.0
        self.lost_keep_frames = 0
        self._jump_hits = 0
        self._jump_dir = 0
        self._signal_tick = 0
        self._signal_cache = None
        self.is_single_mode = False
        self.single_line_stable_cnt = 0
        self.single_line_last_x = -1.0
        self._hist_center = -1.0
        self._hist_ok = False
        self._hist_age = 0
        self._hold_err = None
        self._hold_trusted = False
        self._single_reject = 0

    def close(self):
        try:
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
        except Exception as e: log.warning(f"释放视频写入器失败: {e}")

    # ---------------------------------------------------------- 误差阶跃门
    def gate_error(self, raw_err: float):
        """阶跃门 + EMA。返回 (filtered_error, conf_scale, tag)。

        单帧大跳变按【先拒绝、后确认】处理（2026-11-14，实车闭环风险）：

        视频回放里 err 是录制时的真值，舵角不会改变下一帧输入，所以跑偏只是
        曲线上的毛刺；实车上 err 是闭环量 —— 一次误检 -> 打舵 -> 车更偏 ->
        err 更大 -> 再打舵，正反馈会把车带走。旧的"每帧最多挪 max_err_jump_px
        追过去"等于用 2~4 帧把错误值变成新基准。

        判据不是幅值而是"是否持续"：
          第 1 帧超限                          -> 拒绝（保持原值，conf 打折）
          连续 jump_confirm_frames 帧同向超限  -> 认为真实快速偏移，按限速跟随
        真实急弯的 err 连续同向移动，1 帧后放行（滞后 33ms）；孤立误检
        （反光/阴影/单线补全跳变）通常 1~2 帧，被整体拒绝。

        单独成方法，是为了让 tools/closed_loop_fault_inject.py 能用**同一份
        代码**做闭环注入验证，而不是在测试里复写一份近似算法（那是自证）。
        """
        delta = float(raw_err) - self.filtered_error
        conf_scale = 1.0
        tag = ""
        if abs(delta) > self.max_err_jump_px:
            direction = 1 if delta > 0 else -1
            if direction == self._jump_dir:
                self._jump_hits += 1
            else:
                self._jump_hits = 1
                self._jump_dir = direction
            if self._jump_hits >= self.jump_confirm_frames:
                raw_err = self.filtered_error + self.max_err_jump_px * direction
                tag = "+JUMP_TRACK"
            else:
                raw_err = self.filtered_error
                conf_scale = self.hold_conf_scale
                tag = "+HOLD"
        else:
            self._jump_hits = 0
            self._jump_dir = 0
        if abs(raw_err) < self.deadband_px:
            raw_err = 0.0
        self.filtered_error += self.err_alpha * (raw_err - self.filtered_error)
        return self.filtered_error, conf_scale, tag

    def _guard(self, info: LaneInfo, img: np.ndarray) -> LaneInfo:
        """引擎输出的线过一遍白度校验，不通过就当"没观测到"。

        只作用在**引擎原始输出**上，不作用于补全结果 —— 补出来的对侧线本来
        在画面里就没有对应白漆（那是几何外推），拿它去校验必然判失败。
        """
        if not self.enable_lineguard or info is None or not info.valid:
            return info
        was_double = info.left_px > 0 and info.right_px > 0
        # 允许沿线上溯的行数 = 探测行上移量 + 8 行容差。
        # 探测行没上移（=线在底部就能看到）时只容 8 行，假线很难混过去；
        # 探测行上移了多少，就说明底部确实被遮住了多少，才放开多少。
        # 固定给 40 行会把挡板/阴影里的伪线也放过（sp2 f1~f8 实测）。
        su = 8
        py = float(getattr(info, "probe_y", 0.0) or 0.0)
        if py > 0:
            su = max(8, int((self.height - 1) - py) + 8)
        try:
            sup_l, sup_r = lineguard.validate(
                info, img, self.line_min_support, search_up=su,
                bright_delta=self.line_bright_delta, bright_min=self.line_bright_min)
        except Exception as exc:  # noqa: BLE001 - 校验失败不能拖垮巡线
            if "lineguard" not in self._warned:
                log.warning("lineguard 异常，本帧跳过校验: %s", exc)
                self._warned["lineguard"] = True
            return info
        # 记下 support 给调试轨迹用（2026-11-19：conf 分级的依据就是它）
        self._last_support = (sup_l, sup_r)
        # ---- 标定跨度门（2026-11-19 跑道现场第二车位实测）----
        # 双线跨度不在标定带 [pair_w_lo, pair_w_hi] 内 => 不是本车道的配对
        # （LOW_LIGHT 在新车位锁出 span≈295 的隔道假对，err 碰巧对但线全错）。
        # 保留离期望位置更近的一侧当单线，交回上层走统一单线补全
        # （那里有左右假设检验），宁可 PRED 保持也不锁错线。
        if info.valid and info.left_px > 0 and info.right_px > 0:
            span = info.right_px - info.left_px
            if not (self.pair_w_lo <= span <= self.pair_w_hi):
                mid = self.width / 2.0
                dl = abs(info.left_px - (mid - self.half_width_px))
                dr = abs(info.right_px - (mid + self.half_width_px))
                if dl <= dr:
                    info.right_px = -1.0
                else:
                    info.left_px = -1.0
                info.error_px = 0.0
        # ---- conf 分级（2026-11-19）：原来双线恒 0.95、单线恒 0.6/0.5，
        # 融合权重和 CONF_MIN 全都形同虚设——锁错线照样满置信。
        # 现在让 conf 跟"线压在白漆上的物理证据"走：
        #   双线 conf = 0.40 + 0.55*min(sl,sr)   真线(1.0) -> 0.95，一侧悬空 -> ~0.6
        #   单线 conf = 0.30 + 0.60*s            真线 -> 0.90，勉强 -> ~0.5
        # support < line_min_support 的线在 validate 里已经被置 -1，
        # 所以走到这里的 valid 线 support 都 >= 0.35。
        if info.valid:
            if info.left_px > 0 and info.right_px > 0:
                s = min(sup_l, sup_r)
                info.confidence = round(0.40 + 0.55 * s, 3)
            elif info.left_px > 0:
                info.confidence = round(0.30 + 0.60 * sup_l, 3)
            elif info.right_px > 0:
                info.confidence = round(0.30 + 0.60 * sup_r, 3)
        # 双线配对后有一侧被证伪：原来的 error_px 是按这对错误的两条线算的，
        # 已经不代表任何东西，必须作废。否则它会以"高置信双线"的身份进融合，
        # 把阶跃门和 PD 一起带偏（sp2 f1166 实测 hough=-38.4，而真值 +4）。
        if was_double and not (info.left_px > 0 and info.right_px > 0):
            info.error_px = 0.0
            info.confidence = min(float(info.confidence), 0.35)
        return info

    def _lane_half_width(self) -> float:
        """当前可用于单线补全的半车道宽（像素）。

        ⚠ 2026-11-18 15:38 现场：必须钳在配置值的 0.85~1.35 倍之间。
        锥桶段锁错线后 hw 会塌到 71（全宽 142，真值 115/230），而且**自我固化**：
        单线补全用 71 去补 -> 补出的宽度 142 -> 又被当样本采样 -> 中位数永远是 142。
        出口钳制能保证最差也只是 98（全宽 196），err 零点最多偏 17px，
        而不是偏掉 44px 之后一路在 ±50 之间跳（15:38 run）。
        """
        if self.learned_half_width > 0:
            hw = float(self.learned_half_width)
        else:
            lr = float(getattr(self.track, "half_width", 0.0) or 0.0)
            hw = lr if lr > 0 else self.half_width_px
        # 2026-11-18 15:53：下限 0.85 -> 0.55。本赛道实测 hw 68~84，配置值 115 偏大，
        # 用 0.85 会把真值钳到 98，err 照样偏。0.55*115=63，能容纳实测 68~84。
        lo = 0.55 * float(self.half_width_px)
        hi = 1.35 * float(self.half_width_px)
        return float(min(hi, max(lo, hw)))

    def _update_lane_width(self, info: LaneInfo) -> None:
        """用单一引擎给出的双线结果更新宽度中位数。

        只在 engine 明确是某一个引擎、两条线都真实存在、置信度 0.9 以上时才采样。
        FUSED 不能采样：它的 left/right 可能分别来自两个引擎，宽度是拼出来的。
        """
        # ⚠ 2026-11-15 23:35 修：原来写 `left_px <= 0` 就 return，而车道很宽时
        # 左线外推到探测行会落在画面**左侧之外**（实车实测 x = -82 ~ -112），
        # 于是每一帧都被当成"没有这条线"跳过，宽度自学习从头到尾一个样本都
        # 没采到，hw 永远等于配置的 115。后果：单线补全用 115 去补一条半宽
        # 约 190 的跑道，补出来的中心偏 75px —— 表现为"车都偏出车道了，
        # 视觉还说 +2px 很正"，也就是用户说的"拉不回来"。
        # 这里只把 -1.0 这个"没检到"的哨兵值当缺失，负的真实外推值照常接受。
        if not info.valid:
            return
        if info.left_px == -1.0 or info.right_px == -1.0:
            return
        if info.left_px >= info.right_px:
            return
        if info.confidence < 0.9:
            return
        # 只排除 FUSED：它的 left/right 可能分别来自两个引擎，宽度是拼出来的。
        # 其余引擎名都表示"这两条线是同一次检测里成对给出的"。
        if "FUSED" in self.last_engine:
            return
        # 2026-11-18 15:38：再严一道 —— 只认**真双线**引擎。
        # 单线补全（STABLE_SINGLE / PRED）给出的 left/right 是用 hw 补出来的，
        # 拿它采样等于"用学到的值验证学到的值"，会把自己锁死在错误宽度上。
        if "DOUBLE" not in str(self.last_engine):
            return
        w = float(info.right_px - info.left_px)
        base_w = 2.0 * self.half_width_px
        # 上界 2.2 倍：2026-11-15 实车实测这段跑道双线跨度 350~430px
        # （= 1.5~1.9 倍 base_w 230），旧的 1.80 倍（414）会把宽的那部分帧
        # 也挡掉。再放宽就会把"跨两条道"的配对（≈760px）算进来。
        #
        # ⚠ 2026-11-18 15:53 视频实测修正：本赛道**真跨度就是 136~168px**（hw 68~84），
        #   上一版把下限提到 0.80（184px）等于把所有真实配对都拒了，hw 只能永远用配置
        #   的 115 去补一条 150 的车道 —— 补出来的中心系统性偏左约 40px，
        #   表现就是"发车后 err 从 +21 一路涨到 +42，把车带偏"。
        #   下限退回 0.55（126px）。防"自我固化"改由下面那条保证：
        #   只认**真双线**引擎，单线补全的结果不给样本。
        if not (0.55 * base_w <= w <= 2.20 * base_w):
            return
        self.width_hist.append(w)
        if len(self.width_hist) >= self.width_min_samples:
            self.learned_half_width = 0.5 * float(np.median(self.width_hist))

    def _signal_cached(self, img_raw):
        """红绿灯降频调用：每 signal_every_n 帧真检一次，其余帧复用上次结果。

        为什么可以降频
        --------------
        signal.detect_signal 是单帧无状态检测（没有帧间确认），红绿灯本身是静态的，
        而它是所有检测里最贵的一项：320x240 缩图上 7.5ms，占检测总耗时的 74%。
        降频不会引入"连续帧确认变慢"的问题，只把响应延迟从 0 变成 n/fps 秒
        （30fps、n=3 → 100ms；车速 1m/s 对应 10cm）。

        为什么不能改成缩图
        ------------------
        实测 sp2 f1200~f1450（含红绿灯段）251 帧，原图 vs 320x240 缩图的状态
        一致率只有 75.3%，且缩图多出 6 帧 "green"（21 vs 15）——多发 green
        意味着可能闯红灯，方向是危险的。所以保持原图，只降频。
        """
        n = max(1, int(self.signal_every_n))
        self._signal_tick += 1
        if self._signal_cache is not None and (self._signal_tick % n) != 0:
            return self._signal_cache
        res = signal.detect_signal(img_raw, self.signal_cfg)
        if res is not None:
            self._signal_cache = res
        return res

    def _safe(self, name, fn, default=None):
        t0 = time.perf_counter()
        try:
            result = fn()
            if result is None: return default
            return result
        except Exception as e:
            if name not in self._warned:
                log.warning(f"safe run err {name}: {e}")
                self._warned[name] = True
            return default
        finally:
            self.timings[name] = (time.perf_counter() - t0) * 1000.0

    def _need(self, name: str) -> bool:
        """本帧要不要跑 name 这个检测器（2026-11-19）。

        allow 为 None 表示"没有阶段信息"（冷启动 / 遥控 / 未知阶段），一律全跑 ——
        优化绝不能因为拿不到阶段而漏检测。
        allow 来自任务状态机的 PHASE_ALLOW，例如阶段 4 是 ("cone","park_tape","barrier")。
        用前缀匹配：allow 里的 "signal_red" 对应检测器 "signal"。
        """
        if name.startswith("cone") and not self.cone_enable:
            return False
        a = self.allow
        if not a:
            return True
        return any(str(x).startswith(name) or name.startswith(str(x)) for x in a)

    def _safe_if(self, name: str, label: str, fn, default):
        """按阶段白名单决定是否执行；不需要时直接返回默认值（不耗时、不记时）。

        与 _safe 的唯一区别就是多一道 _need 门。原来白名单只在状态机里
        过滤**结果**，检测器每帧照跑（PC 实测非巡线检测器占整帧 27%），
        所以帧率完全没提升。现在不用的检测器直接不执行。
        """
        if not self._need(label):
            return default
        return self._safe(name, fn, default)

    def process(self, image_bgr: np.ndarray, stamp: Optional[float] = None) -> Perception:
        if image_bgr is None or image_bgr.size == 0: return Perception(stamp=stamp, healthy=False)
        # 2026-11-19：远景相机（H65）当巡线相机时，先裁掉画面下部再拉伸回 320x240。
        # H65 地平线在画面 1/3，底行已是 4m 外；裁到 0.75 后底行=原 y≈180，
        # 车道跨度 219px 正好落在 2×115 标定带内（实测 52/60 有效）。
        # 1.0 = 关闭（XWF 正常口径）。
        # ---- 两套视角（2026-11-19 相机换成 H65 后确立）----
        #   img     = 地面视角：远景相机（H65）裁掉下部后拉伸回 320x240。
        #             巡线、锥桶、人行道、挡板、停车胶带的 cy/w/框高阈值全部按
        #             "地面视角"标定 —— 它们必须吃这张图，否则触发距离全错
        #             （15:34 用户实测：人行道不停了）。
        #   img_raw = 全幅视角：红绿灯检测吃这张（灯在画面上部，裁掉就没了）。
        # ⚠ 裁切必须从**原始帧**裁再一次性缩放；先缩 320 再裁再拉伸是两次插值，
        #   HOUGH 边缘会被糊掉（实测 HOUGH_DOUBLE 55/60 -> 0/60）。
        img_raw = resize_for_processing(image_bgr, self.width, self.height)
        _crop = float(getattr(self, "lane_crop_ratio", 1.0) or 1.0)
        if _crop < 0.999:
            _cut = max(2, int(image_bgr.shape[0] * _crop))
            img = resize_for_processing(image_bgr[:_cut, :], self.width, self.height)
        else:
            img = img_raw
        if self.undistorter is not None:
            img = self.undistorter.apply(img)
            if _crop < 0.999:
                img_raw = self.undistorter.apply(img_raw)
        img_lane = img
        # 近场遮挡检测（用地面视角图；只影响巡线，不影响锥桶/红绿灯）
        _occ = False
        try:
            _g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _b = _g[int(self.height * 0.62):int(self.height * 0.98), :]
            if _b.size:
                _dark = float((_b < 60).mean())
                _med = float(np.median(_b))
                _occ = (_med < self.occl_med_gray) or (_dark > self.occl_dark_ratio)
        except Exception:
            _occ = False
        dets: dict[str, Detection] = {}
        qr_text = ""
        sig_state = signal.SignalState()
        hough_info = LaneInfo()
        stable_info = LaneInfo()
        # stable_enhanced 原来只在 lane_algo=="track" 分支里初始化，
        # 下面的诊断快照在 else 分支会读到未定义名 -> NameError。
        stable_enhanced = LaneInfo()
        agile_info = LaneInfo()
        low_light_info = LaneInfo()
        lane_info = LaneInfo()
        self.is_single_mode = False

        if self.lane_algo == "track":
            HOUGH_ERR_LIMIT = 50.0
            STABLE_ERR_LIMIT = 80.0
            FUSE_DIFF_THRESH = 40.0
            CONF_MIN = 0.4
            if self.enable_hough: hough_info = self._safe("hough", lambda: self.hough.detect(img_lane), LaneInfo())
            else: hough_info = LaneInfo()
            # 校验在融合之前：伪造线在这里就变成"没观测到"，
            # 不会再以双线的身份把真线挤掉。
            hough_info = self._guard(hough_info, img_lane)
            hough_is_double = (hough_info.valid and hough_info.left_px > 0 and hough_info.right_px > 0)
            if hough_is_double:
                if abs(self.filtered_error) > 10.0 and abs(hough_info.error_px - self.filtered_error) > 80.0:
                    hough_is_double = False
                    hough_info.confidence = 0.3
            hough_ok = (hough_info.valid and hough_info.confidence >= CONF_MIN and abs(hough_info.error_px) <= (120.0 if hough_is_double else HOUGH_ERR_LIMIT))
            stable_info = LaneInfo()
            stable_enhanced = LaneInfo()
            if (not hough_ok) or (not hough_is_double):
                stable_info = self._safe("track", lambda: self.track.detect(img_lane), LaneInfo())
                # 先校验再补全：tracker 自己按固定半宽补出来的对侧线在画面里
                # 没有白漆（sp2 f300 实测右线 support=0.00），必须打回 -1，
                # 让补全逻辑统一在 _complete_single_line 里做一份，便于调试。
                stable_info = self._guard(stable_info, img_lane)
                # 单线补全用"在线学到的半宽"，不用配置里写死的 lane_half_width_px：
                # 换场地后实际车道宽度和标定值可以差 40% 以上（见 _update_lane_width）。
                stable_enhanced = self._complete_single_line(stable_info, self._lane_half_width())
                # hough 双线被 lineguard 证伪成单线时（右线是蓝挡板竖边之类），
                # 它会因为 confidence 被降到 0.35 而整个失效，掉到最后 PRED ——
                # 但它剩下的那条线往往是真线。这里让它也走同一套补全，
                # 补出来的结果和 stable 的补全用的是同一个半宽、同一套假设检验。
                if (not stable_enhanced.valid) and hough_info.valid \
                        and ((hough_info.left_px > 0) != (hough_info.right_px > 0)):
                    stable_enhanced = self._complete_single_line(
                        hough_info, self._lane_half_width())
            stable_is_double = (stable_enhanced.valid and stable_enhanced.left_px > 0 and stable_enhanced.right_px > 0)
            stable_ok = (stable_enhanced.valid and stable_enhanced.confidence >= CONF_MIN and abs(stable_enhanced.error_px) <= STABLE_ERR_LIMIT)
            if hough_ok and stable_ok:
                diff = abs(hough_info.error_px - stable_enhanced.error_px)
                if diff < FUSE_DIFF_THRESH:
                    w_h = hough_info.confidence * (1.0 if hough_is_double else 0.5)
                    w_s = stable_enhanced.confidence * (1.0 if stable_is_double else 0.5)
                    fused_err = (hough_info.error_px * w_h + stable_enhanced.error_px * w_s) / (w_h + w_s)
                    fused_left = hough_info.left_px if hough_info.left_px > 0 else stable_enhanced.left_px
                    fused_right = hough_info.right_px if hough_info.right_px > 0 else stable_enhanced.right_px
                    lane_info = LaneInfo(valid=True, error_px=fused_err, confidence=max(w_h, w_s),
                                         center_px=self.width / 2 - fused_err, left_px=fused_left, right_px=fused_right)
                    self.last_engine = "FUSED"
                else:
                    if hough_is_double and not stable_is_double:
                        lane_info = hough_info
                        self.last_engine = "HOUGH_SOFT"
                    elif stable_is_double and not hough_is_double:
                        lane_info = stable_enhanced
                        self.last_engine = "STABLE_OVER_HOUGH"
                    else:
                        d_h = abs(hough_info.error_px - self.filtered_error)
                        d_s = abs(stable_enhanced.error_px - self.filtered_error)
                        if d_h < d_s * 0.5:
                            lane_info = hough_info
                            self.last_engine = "HOUGH_SOFT"
                        else:
                            lane_info = stable_enhanced
                            self.last_engine = "STABLE_OVER_HOUGH"
            elif hough_ok:
                lane_info = hough_info
                self.last_engine = "HOUGH_DOUBLE" if hough_is_double else "HOUGH"
            elif stable_ok:
                lane_info = stable_enhanced
                self.last_engine = "STABLE"
            else:
                single_fallback = self._extract_single_fallback(hough_info, stable_info, stable_enhanced)
                if single_fallback.valid:
                    lane_info = single_fallback
                    self.last_engine = "SINGLE_FALLBACK"
                else:
                    low_light_info = self._safe("low_light", lambda: self.low_light.detect(img_lane), LaneInfo())
                    low_light_info = self._guard(low_light_info, img_lane)
                    if low_light_info.valid:
                        lane_info = low_light_info
                        self.last_engine = "LOW_LIGHT"
                        # 跨度门降级的单线：err 是 0 没有意义。补全成则用补全，
                        # 不成必须整体作废掉 PRED——err=0 的 valid 帧会被控制环
                        # 当成"完美居中"，是假读数（2026-11-19 新车位实测教训）。
                        if low_light_info.left_px <= 0 or low_light_info.right_px <= 0:
                            comp = self._complete_single_line(low_light_info, self._lane_half_width())
                            if comp.valid:
                                lane_info = comp
                                self.last_engine = "LOW_LIGHT_SINGLE"
                            else:
                                lane_info = LaneInfo()
                                self.last_engine = "PRED"
                    else:
                        agile_info = self._safe("hough_agile", lambda: self.hough_agile.detect(img_lane), LaneInfo())
                        agile_info = self._guard(agile_info, img_lane)
                        if agile_info.valid:
                            lane_info = agile_info
                            self.last_engine = "HOUGH_AGILE"
                            if agile_info.left_px <= 0 or agile_info.right_px <= 0:
                                comp = self._complete_single_line(agile_info, self._lane_half_width())
                                if comp.valid:
                                    lane_info = comp
                                    self.last_engine = "HOUGH_AGILE_SINGLE"
                                else:
                                    lane_info = LaneInfo()
                                    self.last_engine = "PRED"
                        else:
                            lane_info = LaneInfo()
                            self.last_engine = "PRED"
            if self.is_single_mode: self.last_engine += "_SINGLE"
        else:
            # 2026-11-20：录像诊断用——存"实际喂给行扫描的图"(crop+resize 后)
            # 和一张白线掩码。左半用它而不是全幅，否则复盘时看到的画面
            # 和检测输入不是同一张（crop 0.75 的差异全被藏住）。
            # 掩码只是给人看的近似（白线=低饱和高亮），不参与任何判据。
            try:
                self.last_lane_img = img_lane.copy()
                _hsv = cv2.cvtColor(img_lane, cv2.COLOR_BGR2HSV)
                self.last_mask = cv2.inRange(_hsv, (0, 0, 140), (180, 60, 255))
            except Exception:
                pass
            # 2026-11-20：巡线改用**全幅 img_raw**，不用 crop 后的 img_lane。
            # 实测同一张照片：crop 0.75 把底部 25% 裁掉再拉伸，白线透视被改掉，
            # 拟合出的 center 偏 3~5px、std 5.8；全幅（1029 原口径）std 降到 1.1。
            # 锥桶/斑马线/停车胶带仍吃 img（crop 后），它们的 cy 按 crop 标定，不动。
            # 2026-11-20：可选引擎。lane_algo: centroid 时改用 follow_line.py 的
            # 质心法（vision/lane_centroid.py），用于和 29 版行扫描并排对比。
            _use_centroid = (self.lane_algo == "centroid")
            _eng_name = "CENTROID" if _use_centroid else "ROWSCAN"
            if _use_centroid:
                raw_lane = self._safe("centroid", lambda: self.centroid_tracker.detect(img_raw), LaneInfo())
            else:
                raw_lane = self._safe("lane", lambda: lane.detect_lane(img_raw, self._learned_half), LaneInfo())
            # 双线配对成功 -> 用真实跨度反哺半宽（单线补全时就用它）
            _lp = float(getattr(raw_lane, "left_px", -1.0) or -1.0)
            _rp = float(getattr(raw_lane, "right_px", -1.0) or -1.0)
            # 2026-11-20：加 conf 门。实测把车对着椅子/草地时，椅腿能凑出
            # "左右各一条线、跨度 76"，把 _learned_half 学成 38（错得离谱）。
            # 只有 conf>=0.6（真双线成对率够高）才允许更新带宽。
            if _lp > 0 and _rp > 0 and float(getattr(raw_lane, "confidence", 0.0)) >= 0.60:
                _hw = (_rp - _lp) * 0.5
                # 只接受"一个车道"的量级；跨 3 条道（132）或太窄（<35）都不学
                if 35.0 <= _hw <= 120.0:
                    if not self._half_locked:
                        self._learned_half = _hw        # 第一次直接用实测
                        self._half_locked = True
                    else:
                        self._learned_half = 0.88 * self._learned_half + 0.12 * _hw
            lane_info = LaneInfo(valid=getattr(raw_lane, "valid", False), error_px=getattr(raw_lane, "error_px", 0.0), confidence=getattr(raw_lane, "confidence", 0.0), center_px=getattr(raw_lane, "center_px", float(self.width // 2)), left_px=getattr(raw_lane, "left_px", -1.0), right_px=getattr(raw_lane, "right_px", -1.0))
            # ---- 车道中心恒偏校正（2026-11-19 上车实测）----
            # 29 版以画面中心 w/2 为车道中心。相机装偏时整幅读数带固定偏置，
            # 上车实测 err 中位 +57.9px（换算成舵 8°），车一启动就往左冲。
            # 校正必须在这里做（而不是控制层减 bias），因为**任务层也读 center_px**
            # 来做锥桶判侧，只修控制层会让任务层继续按偏 58px 的坐标判左右。
            # 2026-11-27 10:17 用户："刚才的更改只在 phase 4 生效"。
            # 阶段 4（锥桶+泊车）里不补恒偏：PD 要看完整误差，否则少修 8~9px 会持续跑偏。
            # 其余阶段（1 人行道 / 3 红绿灯 / 5 泊车）保持原来的"学恒偏 + 补恒偏"。
            if self.lane_offset_px and lane_info.valid and not getattr(self, "skip_lane_offset", False):
                off = float(self.lane_offset_px)
                lane_info.center_px = float(lane_info.center_px) + off
                lane_info.error_px = self.width * 0.5 - lane_info.center_px
                if lane_info.left_px > 0:
                    lane_info.left_px = float(lane_info.left_px) + off
                if lane_info.right_px > 0:
                    lane_info.right_px = float(lane_info.right_px) + off
            # 2026-11-19：pure 分支原来从不设置 last_engine，日志里会一直沿用
            # 上一帧的值（切到 pure 后仍显示 HOUGH_DOUBLE/STABLE，看不出到底跑了
            # 哪条路径，也无法在回放里分引擎统计）。这里补上，并带有效/单线后缀。
            self.last_engine = _eng_name if lane_info.valid else "PRED"
            if lane_info.valid and (lane_info.left_px <= 0 or lane_info.right_px <= 0):
                self.last_engine = _eng_name + "_SINGLE"
            # 29 版对场地/相机很敏感：本场 H65 上 100% 有效，换回 XWF 只有 59%
            # （成对行不足，err 系统性偏一侧）。这里是唯一的兜底 —— 它失效时用
            # 现成的 HOUGH 引擎接管一帧，避免"视觉全灭 -> 走走停停 -> 静止超时判负"。
            # 只在一帧内兜底，不改变主路径：下一帧仍然先试 29 版。
            if (not lane_info.valid) and self.enable_hough:
                fb = self._safe("hough", lambda: self.hough.detect(img_lane), LaneInfo())
                fb = self._guard(fb, img_lane)
                if fb.valid:
                    lane_info = fb
                    self.last_engine = "ROWSCAN_FALLBACK"

        # ---- 遮挡：整帧巡线作废（保持上一 err 走 PRED，不进宽度学习/归零）----
        if _occ:
            # 标签无论本帧有没有检出都要打，便于日志区分"没线"与"被挡住"
            self.last_engine += "+OCCLUDED"
            lane_info = LaneInfo()
        # ---- 逐帧诊断快照（仅记录，不影响控制）----
        self._update_lane_width(lane_info)

        def _t(info: LaneInfo) -> dict:
            return {
                "valid": bool(info.valid),
                "err": float(info.error_px),
                "conf": float(info.confidence),
                "l": float(info.left_px),
                "r": float(info.right_px),
                "sl": float(info.left_slope),
                "sr": float(info.right_slope),
                "py": float(getattr(info, "probe_y", 0.0) or 0.0),
            }
        self.last_trace = {
            "engine": self.last_engine,
            "single": bool(self.is_single_mode),
            "hough": _t(hough_info),
            "hough_double": bool(hough_is_double) if self.lane_algo == "track" else False,
            "stable_raw": _t(stable_info),
            "stable_enh": _t(stable_enhanced),
            "low_light": _t(low_light_info),
            "agile": _t(agile_info),
            "pre_gate": _t(lane_info),
            "filtered": float(self.filtered_error),
            "single_cnt": int(self.single_line_stable_cnt),
            "hw": float(self._lane_half_width()),
            # 2026-11-19：lineguard 的白度支撑度（conf 分级的依据），调试用
            "sup": getattr(self, "_last_support", None),
            # 2026-11-19：车道锁（HOUGH 底行左/右线位置），-1 = 未锁
            "lock": (getattr(self.hough, "_lock_lx", -1.0), getattr(self.hough, "_lock_rx", -1.0)),
        }

        if lane_info.valid:
            self.lost_keep_frames = 0
            err_filtered, conf_scale, tag = self.gate_error(float(lane_info.error_px))
            if tag:
                self.last_engine += tag
            lane_info.confidence *= conf_scale
            lane_info.error_px = err_filtered
            lane_info.center_px = self.width * 0.5 - err_filtered
        else:
            # 短时丢线：保持最后一次有效误差继续巡线（最多 max_lost_keep 帧）。
            # 旧版在这里先置 valid=True，紧接着又因为 last_engine 带 "+PRED"
            # 改回 False 并把 filtered_error 清零 —— 每丢一帧舵就回中一次，
            # 重新找线时又猛打一次，是"跑一会打方向打过了"的主因之一。
            self.lost_keep_frames += 1
            if self.lost_keep_frames < self.max_lost_keep:
                lane_info.valid = True
                lane_info.error_px = self.filtered_error
                lane_info.center_px = self.width * 0.5 - self.filtered_error
                lane_info.confidence = 0.1
                self.last_engine += "+PRED"
            else:
                # 长时间丢线：valid=False，控制层会保持舵角（control/loop.py 的
                # else 分支），所以这里**不清零 filtered_error**：
                #   1) 车还在按上次的舵角运动，重新看到线时用它当 EMA 起点
                #      比从 0 开始更接近真实偏差，不会突然"以为车正了"；
                #   2) 诊断/回放需要连续的 err 曲线，清零会伪造出一串"完美居中"。
                lane_info.valid = False
                lane_info.error_px = self.filtered_error
                lane_info.center_px = self.width * 0.5 - self.filtered_error
                lane_info.confidence = 0.0
                self.last_engine += "+LOST"

        for d in self._safe_if("cone", "cone", lambda: cone.detect_cones(img), []): dets.setdefault(d.label, d)
        # 2026-11-19：人行道吃地面视角 img（与锥桶/挡板同口径）；红绿灯才用全幅 img_raw
        # 2026-11-20 12:18：改回吃 **crop 后的 img**。
        # 1119 版（连通块 + 跨度）在 H65 全幅下没有可用窗口：2m 处 span 61<77 被拒、
        # 60cm 处白条过高被尺寸门拒掉 10 块 —— 它的参数是按旧相机几何标的。
        # 10-29 投影扫描（现在这版）是唯一在实车触发过的人行道算法
        # （11-20 10:53 run: cy=0.63 w=1.00 dist=0.64m -> CROSSWALK_STOP），
        # 它的 ROI_TOP=0.26 按 crop 空间标定，所以必须吃 crop 图。
        for d in self._safe_if("crosswalk", "crosswalk", lambda: crosswalk.detect_crosswalk(img, self.vis_cfg), []): dets.setdefault(d.label, d)
        for d in self._safe_if("barrier", "barrier", lambda: barrier.detect_barrier(img), []): dets.setdefault(d.label, d)
        if self.enable_arrow:
            for d in self._safe_if("arrow", "arrow", lambda: arrow.detect_arrows(img), []): dets.setdefault(d.label, d)
        for d in self._safe_if("park_tape", "park_tape", lambda: park_tape.detect_park_tape(img), []): dets.setdefault(d.label, d)
        if self.enable_sign:
            # detect_signs 返回 (dets, qr_text) 元组；旧版直接 for 迭代元组，
            # 第一个元素就是 list，取 .label 会抛 AttributeError 让整帧感知失败。
            sign_res = self._safe("sign", lambda: sign.detect_signs(img, bool(self.enable_qr)), None)
            if isinstance(sign_res, tuple) and len(sign_res) == 2:
                sign_dets, sign_qr = sign_res
                qr_text = sign_qr or qr_text
            else:
                sign_dets = sign_res if isinstance(sign_res, list) else []
            for d in sign_dets:
                dets.setdefault(d.label, d)
        sig_result = self._safe_if("signal", "signal", lambda: self._signal_cached(img_raw), None)
        if sig_result is not None and isinstance(sig_result, tuple) and len(sig_result) == 2:
            sig_dets, sig_state = sig_result
            for d in sig_dets: dets.setdefault(d.label, d)
        else: sig_state = signal.SignalState()
        if not hasattr(sig_state, 'state'):
            try:
                if hasattr(sig_state, 'color'): sig_state.state = sig_state.color
            except AttributeError: pass

        disp = img.copy()
        h = self.height
        if hough_info.valid and hough_info.left_px > 0 and hough_info.right_px > 0:
            cv2.line(disp, (int(hough_info.left_px), h-1), (int(hough_info.left_px), h-80), (255, 0, 0), 2)
            cv2.line(disp, (int(hough_info.right_px), h-1), (int(hough_info.right_px), h-80), (255, 0, 0), 2)
        if stable_info.valid and stable_info.left_px > 0 and stable_info.right_px > 0:
            cv2.line(disp, (int(stable_info.left_px), h-1), (int(stable_info.left_px), h-80), (0, 0, 255), 2)
            cv2.line(disp, (int(stable_info.right_px), h-1), (int(stable_info.right_px), h-80), (0, 0, 255), 2)
        if lane_info.valid and lane_info.left_px > 0 and lane_info.right_px > 0:
            cv2.line(disp, (int(lane_info.left_px), h-1), (int(lane_info.left_px), h-80), (0, 255, 0), 3)
            cv2.line(disp, (int(lane_info.right_px), h-1), (int(lane_info.right_px), h-80), (0, 255, 0), 3)
        cv2.putText(disp, self.last_engine, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        hough_mask_vis = cv2.cvtColor(self.hough.last_mask, cv2.COLOR_GRAY2BGR)
        stable_mask_vis = cv2.cvtColor(self.track.last_mask, cv2.COLOR_GRAY2BGR)
        agile_mask_vis = cv2.cvtColor(self.hough_agile.last_mask, cv2.COLOR_GRAY2BGR)
        low_light_mask_vis = cv2.cvtColor(self.low_light.last_mask, cv2.COLOR_GRAY2BGR)
        cv2.putText(hough_mask_vis, "HOUGH", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cv2.putText(stable_mask_vis, "STABLE", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cv2.putText(agile_mask_vis, "HOUGH_AGILE", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cv2.putText(low_light_mask_vis, "LOW_LIGHT", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        top_row = np.hstack([disp, hough_mask_vis])
        mid_row = np.hstack([stable_mask_vis, agile_mask_vis])
        bot_row = np.hstack([low_light_mask_vis, np.zeros_like(low_light_mask_vis)])
        canvas = np.vstack([top_row, mid_row, bot_row])
        if self.debug_mode:
            if self.video_writer is None:
                try:
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    os.makedirs(os.path.dirname(self.video_path) or '.', exist_ok=True)
                    cw, ch = canvas.shape[1], canvas.shape[0]
                    self.video_writer = cv2.VideoWriter(self.video_path, fourcc, self.fps, (cw, ch))
                except OSError as exc:
                    log.warning("debug 录像无法创建，关闭 debug 输出: %s", exc)
                    self.debug_mode = False
            if self.video_writer is not None and self.video_writer.isOpened():
                self.video_writer.write(canvas)
        now = time.time()
        if self.debug_mode and now - self._last_save_t > self._save_interval:
            try:
                cv2.imwrite(os.path.join(self.debug_dir, f"f_{self.frame_cnt:04d}.jpg"), canvas)
            except Exception as exc:  # noqa: BLE001 - 写图失败绝不拖垮主循环
                log.warning("debug 截图失败，关闭 debug 输出: %s", exc)
                self.debug_mode = False
            self._last_save_t = now
        self.frame_cnt += 1
        self.last_trace["final"] = _t(lane_info)
        self.last_trace["engine"] = self.last_engine
        # ---- 掩码暴露给录像叠加层（2026-11-19）----
        # main.py 读的是 pipeline.last_mask，但各引擎把掩码存在自己实例上，
        # Pipeline 从来没有这个属性 -> 录像右半一直走"左右放两张一样的图占位"，
        # 现场看录像根本看不到掩码（run_170707 实测左右半差异 0.0~0.8）。
        # 这里按本帧真正干活的引擎取它的 last_mask。
        _eng_map = (("HOUGH_AGILE", self.hough_agile), ("HOUGH", self.hough),
                    ("STABLE", self.track), ("LOW_LIGHT", self.low_light))
        _obj = None
        for _k, _o in _eng_map:
            if (self.last_engine or "").startswith(_k):
                _obj = _o
                break
        self.last_mask = getattr(_obj, "last_mask", None) if _obj is not None else None
        try:
            lane_info.source = str(self.last_engine)
        except Exception:
            pass
        return Perception(stamp=stamp, lane=lane_info, detections=dets, signal=sig_state, qr_text=qr_text, healthy=True)

    def _complete_single_line(self, info: LaneInfo, half_width: float) -> LaneInfo:
        """单侧车道补全：只剩一条线时，按车道半宽补出另一侧并给出中心。

        与旧实现的四点区别（每一点都对应 sp2.mp4 上一个真实的错帧）：

        1) 旧版 confidence 恒为 max(0.35, conf*0.6) = 0.35，低于融合门槛
           CONF_MIN=0.4 —— 也就是说这个函数**从未生效过**。实际在跑的
           "单线补全"是 PureStableTracker 内部那段固定半宽外推，没有任何
           可信度折扣，补出来的假线 (support=0.00) 会直接当双线用。
           新版给 0.45~0.75，能进融合但在融合里按单线再打 5 折。

        2) 旧版只判断"这条线连续 3 帧位置稳定"就补，不判断它是本车道的
           左线还是右线。跑偏时左线会越过画面中线，被当成右线，中心直接
           错一整个车道宽 —— 这正是"实车一次误检把车带跑"的机制。
           新版做假设检验：分别假设它是左线/右线，取离历史中心更近的那个；
           两个假设都要求中心大幅跳变时，说明线身份不明，本帧不补。

        3) 旧版把补出的对侧线 clamp 到 [0, w]，中心被强行拉向画面中央，
           err 系统性偏小 -> 打舵不足 -> 车继续往外走。新版不 clamp：
           外推一点出画面是正常几何，只要在容差内就照实算中心。

        4) 历史中心只用**真实双线**更新，绝不用补全结果回写 ——
           否则补错一次就把历史污染，之后每帧都会选同一个错假设（自我确认）。
        """
        # ---- 双线或无效：维护历史，不做补全 ----
        both = info.left_px > 0 and info.right_px > 0
        if (not info.valid) or both or (info.left_px <= 0 and info.right_px <= 0):
            if info.valid and both:
                self._hist_center = (info.left_px + info.right_px) / 2.0
                self._hold_err = self.width / 2.0 - self._hist_center
                self._hold_trusted = True
                self._hist_ok = True
                self._hist_age = 0
                self.single_line_stable_cnt = 0
                self.single_line_last_x = -1.0
                return info
            self._hist_age += 1
            if self._hist_age > self.single_hist_max_age:
                self._hist_ok = False
            self.single_line_stable_cnt = 0
            self.single_line_last_x = -1.0
            return LaneInfo()

        has_left = info.left_px > 0
        x = float(info.left_px if has_left else info.right_px)
        hw = float(half_width)
        if hw <= 1.0:
            return LaneInfo()

        # 贴画面边缘的单线：多半是跟到了跑道边界或画面外的杂物，
        # 此时补全必然错（sp2 f1200 实测 left_px=4.2 -> err 被算成 +55）。
        if x < self.single_edge_px or x > self.width - self.single_edge_px:
            self.single_line_stable_cnt = 0
            return LaneInfo()

        # ---- 稳定性：同一条线连续 N 帧位置不跳 ----
        if self.single_line_last_x < 0 or abs(x - self.single_line_last_x) > self.single_line_tolerance:
            self.single_line_stable_cnt = 1
        else:
            self.single_line_stable_cnt += 1
        self.single_line_last_x = x
        if self.single_line_stable_cnt < self.single_line_require_frames:
            return LaneInfo()

        # ---- 假设检验：这条线是左线还是右线 ----
        c_as_left = x + hw      # 它是左线 -> 中心在右侧 hw
        c_as_right = x - hw     # 它是右线 -> 中心在左侧 hw
        if self._hist_ok:
            d_left = abs(c_as_left - self._hist_center)
            d_right = abs(c_as_right - self._hist_center)
            if min(d_left, d_right) > self.single_max_shift_px:
                self._single_reject += 1
                return LaneInfo()
            pick_as_left = d_left <= d_right
        else:
            # 没有历史可参照：退回最朴素的几何判断（线在画面中线左侧 = 左线）
            pick_as_left = x < self.width / 2.0

        if pick_as_left:
            lx, rx = x, x + 2.0 * hw
        else:
            lx, rx = x - 2.0 * hw, x
        center = 0.5 * (lx + rx)

        # ---- 时间连续性约束（2026-11-19 B 方案）----
        # err 不再直接采用几何中心，而是从历史 err 出发"小步"逼近观测值：
        # 单线身份本来就不可证，让方向+幅度都由物理连续性决定。
        #   有历史：err_out ∈ [hold-step, hold+step]，多帧后才走到观测值；
        #   无历史：err_out 限幅 ±single_boot_err_limit_px（刚上电的盲区兜底）。
        err_geo = self.width / 2.0 - center
        if self._hold_trusted and self._hold_err is not None:
            lo = self._hold_err - self.single_step_limit_px
            hi = self._hold_err + self.single_step_limit_px
            err_out = min(max(err_geo, lo), hi)
        else:
            # 无真实双线历史（刚上电/长丢线）：只给 ±boot 限幅，不步行——
            # 错误身份不会在几帧内把 err 走到错中心，车保持基本直行。
            lim = self.single_boot_err_limit_px
            err_out = min(max(err_geo, -lim), lim)

        # 外推容差：允许补出的线略微出画面，但中心必须落在画面内，
        # 否则说明"半宽"这个假设在当前场景已经不成立。
        m = self.single_overflow_px
        if not (-m <= lx <= self.width + m and -m <= rx <= self.width + m):
            self._single_reject += 1
            return LaneInfo()
        if not (0.0 <= center <= self.width):
            self._single_reject += 1
            return LaneInfo()

        self.is_single_mode = True
        conf = min(0.75, max(0.45, float(info.confidence) * 0.85))
        # 补出来的一侧按平行假设取观测线的斜率：弯道里两条线近似平行，
        # 这个斜率只是给调试画线用，中心已经按底部横向位置算好了。
        obs_slope = float(info.left_slope if pick_as_left else info.right_slope)
        # 收敛值成为下一帧的历史（小步修正的方向锚点）
        self._hold_err = err_out
        center_out = self.width / 2.0 - err_out
        return LaneInfo(valid=True,
                        error_px=float(err_out),
                        confidence=conf,
                        center_px=float(center_out),
                        left_px=float(lx),
                        right_px=float(rx),
                        left_slope=obs_slope,
                        right_slope=obs_slope)

    def _extract_single_fallback(self, hough_info: LaneInfo, stable_info: LaneInfo,
                                 stable_enhanced: Optional[LaneInfo] = None) -> LaneInfo:
        """最后一道兜底：把"已经补全好"或"本来就是双线"的结果拿出来用。

        补全只在 _complete_single_line 里做一份（含线身份假设检验）。
        旧版这里又按固定半宽外推一次，参数与主路径不同，两条路径给出的 err
        不一致，切换瞬间舵角会跳（sp2 f222/f789 实测 15~20px 台阶）。
        """
        if (stable_enhanced is not None and stable_enhanced.valid
                and stable_enhanced.left_px > 0 and stable_enhanced.right_px > 0):
            self.last_engine = "STABLE_SINGLE"
            return stable_enhanced
        if hough_info.valid and hough_info.left_px > 0 and hough_info.right_px > 0:
            self.last_engine = "HOUGH_SINGLE"
            return hough_info
        return LaneInfo()