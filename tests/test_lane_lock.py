"""车道锁定（2026-11-19）回归：锁住脚下的车道，不在邻道之间跳。

现场问题：每帧从零重配对，会因线段长度波动在不同线对之间切换——
同一车位两次运行分别锁 (46,277) 与 (0,216)，err 差 50px；
贴着右线时还会被解读成"居中"。

锁定策略：首次可信配对后记录底行左右位置，之后只做"关联"
（离锁定位置 ≤ lane_lock_gate_px），邻道线自然排除；
跨度突变 >45% 或连续 lock_miss_max 帧缺线才解锁重配。

本文件锁定三个不变量：
  1. 同帧连续喂：锁建立后保持，err 稳定；
  2. 画面突然变成"邻道"（线整体平移一个车道）：前 lock_miss_max 帧不许跟过去；
  3. 超过 lock_miss_max 帧后解锁重配，允许切到新车道。
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

from vision.pipeline import HoughTracker  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cfg():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
    v = dict(cfg["camera"])
    v["lane_half_width_px"] = cfg["control"]["lane_half_width_px"]
    v.update(cfg["vision"])
    v["debug"] = False
    return cfg, v


def _frame(shift: float = 0.0, w: int = 320, h: int = 240):
    """深色底 + 两条透视白线（底行全宽 220，与 2×115 标定一致）。"""
    img = np.full((h, w, 3), 110, np.uint8)
    cx = w / 2.0 + shift
    for side in (-1, 1):
        cv2.line(img, (int(cx + side * 110), h - 1),
                 (int(cx + side * 55), int(h * 0.45)), (255, 255, 255), 7)
    return img


def _detect_n(tr, frame, n):
    out = None
    for _ in range(n):
        out = tr.detect(frame.copy())
    return out


def test_lock_persists_on_static_scene():
    _, v = _cfg()
    tr = HoughTracker(320, 240, v)
    info = _detect_n(tr, _frame(0.0), 8)
    assert info.valid and tr._lock_lx > 0 and tr._lock_rx > 0
    # 同画面继续喂：锁位置应稳定（不跳）
    l0, r0 = tr._lock_lx, tr._lock_rx
    info2 = _detect_n(tr, _frame(0.0), 5)
    assert info2.valid
    assert abs(tr._lock_lx - l0) < 12 and abs(tr._lock_rx - r0) < 12


def test_lock_does_not_jump_to_neighbor_lane_immediately():
    """画面整体平移一个车道：锁定期内不许立刻跟过去。"""
    _, v = _cfg()
    tr = HoughTracker(320, 240, v)
    _detect_n(tr, _frame(0.0), 8)
    assert tr._lock_lx > 0
    l0 = tr._lock_lx
    # 线整体右移 120px（约半个车道）——正常行驶不可能一帧完成
    out = None
    for _ in range(3):
        out = tr.detect(_frame(120.0))
    # 前 3 帧（< lock_miss_max）应保持原锁或单侧更新，锁位置不许跳 120px
    assert abs(tr._lock_lx - l0) < 40, f"锁被一帧抢走: {l0} -> {tr._lock_lx}"


def test_lock_releases_after_miss_frames():
    """持续看不到原车道线：超过 lock_miss_max 帧后解锁并重配到新线。"""
    _, v = _cfg()
    tr = HoughTracker(320, 240, v)
    _detect_n(tr, _frame(0.0), 8)
    l0 = tr._lock_lx
    misses = tr.lock_miss_max + 3
    # 平移 60px：右线仍在画面内（平移 120 会让右线出画，配对天然不可能）
    out = _detect_n(tr, _frame(60.0), misses + 2)
    # 解锁重配后锁位置应移到新的一对（≈ l0+60）
    assert tr._lock_lx > 0
    assert abs(tr._lock_lx - (l0 + 60.0)) < 40, f"未重配到新车道: {l0} -> {tr._lock_lx}"
