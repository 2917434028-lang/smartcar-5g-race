"""29 版行扫描的回归基线（2026-11-19）。

背景：我曾在这份 141 行的检测器上加了 4 层"保护"（自适应 Canny、白度校验、
轻模糊、跨度取底部成对行），理由是它在 SP / XWF 拼图上表现差。结果在
**它自己适配的数据**（10-29 当天的 1280x720 采集、缩到 320x240）上：

    原版        有效 100%  err -0.4  std 1.12  跨度 127
    加了保护后  有效   0%   —— 一张都过不了

也就是说那 4 层保护是在错误的口径上做的优化，已全部回滚。
这组测试用一个真实帧锁住原版行为，防止以后又被"优化"坏掉。

数据：tests/data/lane1029/*.jpg（10-29 采集原图，1280x720）。
"""

from __future__ import annotations

import glob
import os

import cv2
import numpy as np
import pytest

from vision import lane
from vision.common import resize_for_processing

DATA = os.path.join(os.path.dirname(__file__), "data", "lane1029")


def _frames():
    fs = sorted(glob.glob(os.path.join(DATA, "*.jpg")))
    if not fs:
        pytest.skip("回归基线图（tests/data/lane1029/*.jpg）未随仓库发布")
    return [resize_for_processing(cv2.imread(f), 320, 240) for f in fs]


def test_detects_on_real_frames():
    """29 版在它适配的口径上必须稳定检出（原版 std ≈ 1.1）。"""
    errs = []
    for img in _frames():
        info = lane.detect_lane(img, 96.0)
        assert info.valid, "1029 原版在自己的采集帧上不应失效"
        errs.append(float(info.error_px))
    assert np.std(errs) < 3.0, f"err 抖动 {np.std(errs):.2f} 过大，检测器可能被改坏"
    assert abs(float(np.median(errs))) < 10.0, "err 中位偏离 0 太多"


def test_single_side_uses_half_width():
    """单侧补全必须用传入的 half_width，不能写死。"""
    from common import LaneInfo
    # 只有左线的合成帧
    img = np.full((240, 320, 3), 110, np.uint8)
    cv2.line(img, (60, 239), (140, 100), (235, 235, 235), 3)
    a = lane.detect_lane(img, 96.0)
    b = lane.detect_lane(img, 120.0)
    if a.valid and b.valid:
        assert a.center_px != b.center_px, "half_width 未生效"


def test_smaller_half_width_shifts_center():
    """half_width 变小时补出来的中心必须更靠近观测线（方向校验）。"""
    img = np.full((240, 320, 3), 110, np.uint8)
    cv2.line(img, (60, 239), (140, 100), (235, 235, 235), 3)
    a = lane.detect_lane(img, 60.0)
    b = lane.detect_lane(img, 120.0)
    if a.valid and b.valid:
        assert a.center_px < b.center_px
