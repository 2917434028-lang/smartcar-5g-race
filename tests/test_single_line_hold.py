"""单线补全的时间连续性策略（2026-11-19 B 方案）回归。

背景（跑道现场）：
  单线只剩一条参照时，几何上无法自证身份——贴右线的那条线可以被自洽地
  解读为"我车道的右边界、我居中"（现场照片证伪：车右轮贴线，视觉报 err≈0）。
  给不出第二条线，就只能给约束：车不可能一帧跳半条道。

本文件锁定三条不变量：
  1. 无历史（刚上电）：err 限幅 ±single_boot_err_limit_px，错的身份最多
     让车轻微修正，绝不出现 ±115 那样的一跳半条道；
  2. 有历史：err 从历史值出发每帧只走 single_step_limit_px，多帧后才收敛
     到观测值（方向由观测与历史之差决定）；
  3. 观测隐含的中心离历史超过 single_max_shift_px：拒补（身份不可信）。
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

from common import LaneInfo  # noqa: E402
from vision.pipeline import VisionPipeline  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _pipe():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
    v = dict(cfg["camera"])
    v["lane_half_width_px"] = cfg["control"]["lane_half_width_px"]
    v.update(cfg["vision"])
    v["debug"] = False
    p = VisionPipeline(v)
    p.signal_cfg = cfg.get("signal", {}) or {}
    return p


def _single(left=None, right=None):
    ln = info = LaneInfo(valid=True, error_px=0.0, confidence=0.8,
                         center_px=160.0,
                         left_px=-1.0 if left is None else float(left),
                         right_px=-1.0 if right is None else float(right))
    ln.left_slope = 0.0
    ln.right_slope = 0.0
    return ln


def test_boot_single_line_err_is_capped():
    """无历史：几何解 err=+115，必须被压到 ±boot 限幅内。"""
    p = _pipe()
    p._hold_err = None
    p._hist_ok = False
    # x=210 当作右线 -> 补出中心 95 -> 几何 err=+65（典型"身份猜错"值）
    lim = p.single_boot_err_limit_px
    outs = []
    for _ in range(5):
        o = p._complete_single_line(_single(right=210), p.half_width_px)
        if o.valid:
            outs.append(o.error_px)
    assert outs, "boot 帧应能补全（限幅后）"
    # 全程（不是只有第一帧）都不能被错误身份"走"到 +65
    assert all(abs(e) <= lim + 1e-6 for e in outs), f"无历史时 err 超限幅: {outs}"


def test_history_single_line_moves_one_step_per_frame():
    """有历史：几何 err=+30，历史 +5，第一帧最多走到 +5+step，多帧后收敛。"""
    p = _pipe()
    p._hist_center = 135.0          # 观测作为右线 -> 中心 130，离历史 5px，可接受
    p._hist_ok = True
    p._hold_err = 5.0
    p._hold_trusted = True
    step = p.single_step_limit_px

    errs = []
    for _ in range(5):
        out = p._complete_single_line(_single(right=245), p.half_width_px)
        if out.valid:            # 头两帧受"线稳定 N 帧"门控，允许 invalid
            errs.append(out.error_px)
    assert len(errs) >= 3, errs
    # 第一帧只允许小步
    assert errs[0] <= 5.0 + step + 1e-6, errs
    assert errs[0] > 5.0, "方向应由观测决定（观测 err 更大 -> err 应上升）"
    # 单调靠近观测值 30，且不越过
    assert all(b >= a - 1e-6 for a, b in zip(errs, errs[1:])), errs
    assert errs[-1] <= 30.0 + 1e-6, errs


def test_big_jump_hypothesis_rejected():
    """观测隐含中心离历史 > single_max_shift_px：拒补（不能当双线用）。"""
    p = _pipe()
    p._hist_center = 135.0
    p._hist_ok = True
    p._hold_err = 5.0
    p._hold_trusted = True
    # x=40 作为右线 -> 中心 -75；作为左线 -> 中心 155…… 都不在 135 的 45px 内？
    # 取 x=20: 左线 -> 中心 135（正好），所以换 x=290: 右线 -> 175，左线 -> 405
    out = None
    for _ in range(3):
        out = p._complete_single_line(_single(right=290), p.half_width_px)
    # 175 与 135 差 40 < 45 -> 接受；再远一点必须拒
    p._hist_center = 60.0
    p._hist_ok = True
    p._hold_err = -100.0
    p._hold_trusted = True
    out2 = None
    for _ in range(3):
        out2 = p._complete_single_line(_single(right=290), p.half_width_px)
    assert not out2.valid, f"离历史 115px 的假设应被拒，实际 err={getattr(out2, 'error_px', None)}"
