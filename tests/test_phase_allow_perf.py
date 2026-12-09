"""阶段白名单必须影响"检测器是否执行"（2026-11-19）。

背景：白名单原来只在状态机里过滤**结果**（`_filter_dets`），检测器每帧照跑，
帧率一点没省。现在 pipeline 按 `allow` 直接跳过不用的检测器。

这组测试钉三件事：
  1. allow=None（冷启动/遥控）时全部检测器都跑 —— 优化不能变成漏检
  2. allow=某阶段时，不在白名单里的检测器**根本不执行**（timings 里没有它）
  3. 前缀匹配：allow 里的 "signal_red" 对应检测器 "signal"
"""

from __future__ import annotations

import numpy as np
import pytest

from vision.pipeline import VisionPipeline


class _Cfg(dict):
    pass


def _pipe(allow=None):
    cfg = {
        "width": 320, "height": 240, "lane_crop_ratio": 1.0,
        "lane_half_width_px": 96.0, "debug": False, "enable_hough": True,
        "enable_arrow": True, "enable_sign": True, "enable_qr": False,
        "lane_algo": "pure",
    }
    p = VisionPipeline(cfg)
    p.signal_cfg = {}
    p.allow = allow
    return p


def _frame():
    """构造一个有白线、有蓝挡板、有黄线的合成地面帧（保证各检测器都不空跑报错）。"""
    img = np.full((240, 320, 3), 110, np.uint8)
    img[120:, :] = (60, 60, 150)          # 下半部偏红
    for x in (60, 260):
        for y in range(100, 240, 4):
            img[y:y + 3, x:x + 3] = 235
    img[150:230, 140:180] = (200, 90, 30)  # 蓝色块
    return img


def test_allow_none_runs_everything():
    p = _pipe(None)
    p.process(_frame())
    for name in ("cone", "crosswalk", "barrier", "park_tape", "signal"):
        assert name in p.timings, f"allow=None 时 {name} 也必须执行"


def test_allow_only_runs_listed():
    p = _pipe(("barrier",))
    p.process(_frame())
    assert "barrier" in p.timings
    for name in ("cone", "crosswalk", "park_tape"):
        assert name not in p.timings, f"阶段白名单没有 {name}，不该执行"


def test_allow_signal_prefix_matches():
    """allow 里是 signal_red / signal_green，检测器名是 signal —— 必须前缀匹配。"""
    p = _pipe(("signal_red", "signal_green"))
    p.process(_frame())
    assert "signal" in p.timings
    assert "cone" not in p.timings


def test_allow_cone_stage_keeps_park_tape_and_barrier():
    """阶段 4：锥桶段还要 park_tape 推进 + barrier 选位（2026-11-17 踩过的坑）。"""
    p = _pipe(("cone", "park_tape", "barrier"))
    p.process(_frame())
    for name in ("cone", "park_tape", "barrier"):
        assert name in p.timings
    assert "crosswalk" not in p.timings
    assert "signal" not in p.timings


def test_phase_allow_table_has_no_missing_required_stage():
    """阶段表本身的自检：4 和 5 必须含 barrier，否则停车选位拿不到挡板。"""
    from mission.state_machine import PHASE_ALLOW
    assert "barrier" in PHASE_ALLOW[4]
    assert "barrier" in PHASE_ALLOW[5]
    assert "park_tape" in PHASE_ALLOW[4]


def test_skip_equals_filter_for_every_stage():
    """核心等价性：对每个阶段，"跳过检测器"与"全跑再过滤"给下游的数据必须一致。

    这是"不影响正常运行"的数学依据：
      · 状态机只吃 _filter_dets 的结果
      · pipeline 跳过某检测器 <=> 该帧 dets 里没有这个键
      · 而白名单一律会把这个键过滤掉
    所以下游看到的 dict 完全相同，唯一差别是日志里 detections.keys() 变短。
    """
    from mission.state_machine import PHASE_ALLOW, MissionStateMachine

    img = np.full((240, 320, 3), 110, np.uint8)
    img[150:230, 140:180] = (210, 90, 30)      # 蓝色块（挡板候选）
    img[200:230, 60:110] = (40, 200, 220)      # 黄色块（停车胶带候选）
    for x in (60, 260):
        for y in range(100, 240, 4):
            img[y:y + 3, x:x + 3] = 235        # 两条车道线

    p_full = _pipe(None)
    full = p_full.process(img).detections

    sm = MissionStateMachine.__new__(MissionStateMachine)   # 只用 _filter_dets
    for phase, allow in PHASE_ALLOW.items():
        p = _pipe(allow)
        lim = p.process(img).detections
        sm.phase = phase
        got_lim = sm._filter_dets(lim)
        got_full = sm._filter_dets(full)
        assert set(got_lim.keys()) == set(got_full.keys()), \
            f"阶段{phase}: 跳过检测器后下游可见键 {sorted(got_lim)} != 全跑 {sorted(got_full)}"
        for k in got_lim:
            a, b = got_lim[k], got_full[k]
            assert abs(float(a.cx) - float(b.cx)) < 1e-6, f"阶段{phase} {k}.cx 不一致"
