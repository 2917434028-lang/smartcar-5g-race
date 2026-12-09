"""质心巡线引擎（从 follow_line.py 内联版抽出，2026-11-20）。

为什么单独成文件：`follow_line.py` 里那套 `detect_lane` 是独立内联的，和
`vision/lane.py`（29 版行扫描）完全是两套东西。要让它参与正式巡线，
必须能把两者**并排对比、随时切回**，所以做成 `lane_algo: centroid` 选项，
而不是覆盖 lane.py。

算法（就是 follow_line.py 原样）：
  1. 只取画面中段 ROI 0.45~0.75（避开远处看台/近处车头）；
  2. 极严白：V>=180、S<=40；
  3. 开运算去噪；左右半幅各找轮廓，按面积取最大，要求 bbox 高宽比 >= 0.35
     （0.35 是 2026-11-20 从 1.5 改的：H65 看远处白线是斜的，
      320x240 下 bw≈89 / bh≈48 -> 0.54，1.5 会把所有线都拒掉）；
  4. 左右都有 -> center=(L+R)/2、conf=1.0；单侧 -> 用车道半宽补全、conf=0.6。

已知局限：取的是"最大轮廓的质心"。两条线在掩码里粘成一块时，质心会落在
几根线之间，err 会突然偏几十 px——这时看起来像车歪了，其实是这个引擎的问题。
`lane.py` 的行扫描没有这个弱点。

所以默认仍是 `lane_algo: pure`，这里只作对照/备用。
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from common import LaneInfo

ROI_TOP = 0.45
ROI_BOTTOM = 0.75
WHITE_V = 180          # 白线亮度下限（follow_line 原值）
WHITE_S = 40           # 白线饱和度上限（follow_line 原值）
MIN_AREA = 80          # 单块面积下限（px，320x240 口径）
MIN_ASPECT = 0.35      # bh/bw 下限（原 1.5，见文件头说明）
MAX_AREA_RATIO = 0.10  # 单块面积上限（占整幅比，与 follow_line.py 原式一致：w*h*0.1）


def _line_x(contours, offset: int, w: int, h: int) -> Optional[float]:
    """在给定半幅轮廓里取"最大且不是横向白条"的那块，返回其质心 x。"""
    best = None
    best_area = -1.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_AREA:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw <= 0 or bh / float(bw) < MIN_ASPECT:
            continue
        if area > (w * h * MAX_AREA_RATIO):
            continue
        if area > best_area:
            best, best_area = c, area
    if best is None:
        return None
    m = cv2.moments(best)
    if abs(m["m00"]) < 1e-6:
        return None
    return float(m["m10"] / m["m00"]) + offset


def _detect_raw(image: np.ndarray):
    """只做检出，不做单侧补全。返回 (left, right, w, h)；找不到侧为 None。"""
    h, w = image.shape[:2]
    y0 = int(h * ROI_TOP)
    y1 = int(h * ROI_BOTTOM)
    roi = image[y0:y1, :]
    if roi.size == 0:
        return LaneInfo(valid=False)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, WHITE_V]), np.array([180, WHITE_S, 255]))
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    mid = w // 2
    left_cnts, _ = cv2.findContours(mask[:, :mid], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    right_cnts, _ = cv2.findContours(mask[:, mid:], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    left_line = _line_x(left_cnts, 0, w, h)
    right_line = _line_x(right_cnts, mid, w, h)
    return left_line, right_line, w, h


def detect_lane(image: np.ndarray, half_width_px: float = 96.0) -> LaneInfo:
    """无状态检测（保留给测试/离线回放）。正式运行请用 CentroidTracker。"""
    if image is None or image.size == 0:
        return LaneInfo(valid=False)
    left_line, right_line, w, h = _detect_raw(image)

    if left_line is not None and right_line is not None:
        center = (left_line + right_line) * 0.5
        valid, conf = True, 1.0
    elif left_line is not None:
        center = left_line + float(half_width_px)
        valid, conf = True, 0.6
    elif right_line is not None:
        center = right_line - float(half_width_px)
        valid, conf = True, 0.6
    else:
        return LaneInfo(valid=False)

    center = max(0.0, min(center, w - 1.0))
    return LaneInfo(
        valid=valid,
        error_px=float(w * 0.5 - center),      # 统一口径：画面中心 - 车道中心
        confidence=float(conf),
        center_px=float(center),
        left_px=float(left_line) if left_line is not None else -1.0,
        right_px=float(right_line) if right_line is not None else -1.0,
    )


class CentroidTracker:
    """带状态版本：①单侧锁定 ②跳变过滤（2026-11-20 13:02 现场需求）。

    ① 单侧锁定
       实测 run_20261120_124857：t=39.6~41.0 两侧线都丢，只剩一侧；而且
       隔一帧就从"只看到左线"变成"只看到右线"，err 从 -56.9 猛翻到 +60.0（117px
       ≈16° 舵角）。原因是每帧都独立选"面积最大的轮廓"。
       现在：一旦进入单侧模式就**锁定那一侧**，另一侧出现也不切换；
       锁定期间如果那一侧没检出，直接判无效（由控制层保持舵角），不再乱跳。

    ② 跳变过滤
       与上一帧有效中心相差 > jump_limit_px（默认 50）的帧直接判无效。
       连续被拒 >30 帧（约 1s@30fps）后自动解锁（防止因为真的换道/搬车永远锁死）。
    """

    def __init__(self, half_width_px: float = 70.0, jump_limit_px: float = 50.0,
                 side_lock: bool = True) -> None:
        self.half = float(half_width_px)
        self.jump_limit = float(jump_limit_px)
        self.side_lock = bool(side_lock)
        self.side = None            # None / "L" / "R"
        self.last_center = None
        self.reject_n = 0

    def reset(self) -> None:
        self.side = None
        self.last_center = None
        self.reject_n = 0

    def _reject(self) -> LaneInfo:
        self.reject_n += 1
        if self.reject_n > 30:      # 连续拒绝 ~1s（30fps）：判定为环境真变了才解锁重来
            self.side = None
            self.last_center = None
            self.reject_n = 0
        return LaneInfo(valid=False)

    def detect(self, image: np.ndarray, half_width_px: float = None) -> LaneInfo:
        if image is None or image.size == 0:
            return LaneInfo(valid=False)
        half = float(half_width_px) if half_width_px else self.half
        left, right, w, h = _detect_raw(image)

        if left is not None and right is not None:
            self.side = None                      # 双线：解除单侧锁定
            center, conf = 0.5 * (left + right), 1.0
        elif left is not None or right is not None:
            cur = "L" if left is not None else "R"
            if self.side is None:
                self.side = cur
            if self.side_lock and cur != self.side:
                # 只认锁定那一侧；这一帧只有另一侧 -> 判无效，不切换
                return self._reject()
            center = left + half if cur == "L" else right - half
            conf = 0.6
        else:
            return self._reject()

        # 跳变过滤：单帧中心横移超过 jump_limit 一律丢
        if (self.last_center is not None
                and abs(center - self.last_center) > self.jump_limit):
            return self._reject()

        self.reject_n = 0
        self.last_center = center
        center = max(0.0, min(center, w - 1.0))
        return LaneInfo(
            valid=True,
            error_px=float(w * 0.5 - center),
            confidence=float(conf),
            center_px=float(center),
            left_px=float(left) if left is not None else -1.0,
            right_px=float(right) if right is not None else -1.0,
        )
