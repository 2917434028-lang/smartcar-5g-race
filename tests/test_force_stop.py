# -*- coding: utf-8 -*-
"""视觉漏检的时间兜底（2026-11-21 用户要求）。

现场背景：这条跑道的人行道路面标记很淡，11-19/20 连续几版都出现过
"跑到跟前了但一帧都没认出来"，而规则里漏停人行道、闯红灯都是直接扣分。
所以加了两道**时间兜底**：

  · 进入阶段 1 满 cw_force_stop_sec(7s) 还没触发人行道 -> 强制停 10s
  · 进入阶段 3 满 signal_force_stop_sec(7s) 还没识别到灯 -> 强制停 8s（自带超时起步）

另外补了一条"整场只停一次"的保护：原来只挡 cw_done_ignore_sec(2s)，
停完 2 秒后如果斑马线还在画面里（车头压在上面），会立刻再停 10 秒。
"""
from __future__ import annotations

import yaml
import pytest

from mission.state_machine import MissionStateMachine, State
from tools.offline_drive_check import SilentAudio, advance, launch, perce


def _skip_if_disabled(sp):
    """兜底被临时关闭时（时间设成 9999 之类），这些用例没有意义，直接跳过。

    2026-11-23 15:57 用户要求"先给写死的人行道和红绿灯临时关闭一下"，
    现场把两个时间设成了 9999；跑 pytest 时不该因为"功能被关掉"而报红。
    """
    for name in ("cw_force_stop_sec", "signal_force_stop_sec"):
        if float(getattr(sp, name, 0.0) or 0.0) >= 900.0:
            pytest.skip(f"兜底已临时关闭（{name}={getattr(sp, name)}）")


def _cfg():
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    cfg["mission"]["cone_enable"] = True
    return cfg


def test_crosswalk_force_stop_when_vision_misses():
    """阶段 1 满 7 秒、全程没有任何 crosswalk 检出 -> 必须强制停车。"""
    sm = MissionStateMachine(_cfg(), audio=SilentAudio())
    _skip_if_disabled(sm.sp)
    t = launch(sm)
    assert sm.phase == 1, sm.phase
    limit = float(sm.sp.cw_force_stop_sec)
    _, outs, _ = advance(sm, t, limit + 1.0, lambda tt: perce(tt, {}))
    assert sm.state == State.CROSSWALK_STOP, f"没兜底停车: {sm.state}"
    # 2026-12-02：人行道现在真的会走反向脉冲（brake_pulse_sec_cw），
    #   脉冲段的 note 会带 "_pulse" 后缀，所以不能用等号。
    assert any(str(o.note).startswith("crosswalk_force_stop") for o in outs), "缺兜底日志"


def test_crosswalk_force_stop_not_triggered_before_limit():
    """没到 7 秒之前不许兜底（否则刚发车就白停）。"""
    sm = MissionStateMachine(_cfg(), audio=SilentAudio())
    t = launch(sm)
    limit = float(sm.sp.cw_force_stop_sec)
    _, outs, _ = advance(sm, t, limit - 1.0, lambda tt: perce(tt, {}))
    assert sm.state != State.CROSSWALK_STOP, sm.state


def test_crosswalk_stops_only_once():
    """人行道整场只停一次：停完 10s 回到巡航后，再看到斑马线也不许再停。"""
    sm = MissionStateMachine(_cfg(), audio=SilentAudio())
    t = launch(sm)
    cw = {"crosswalk": perce(0.0, {}).lane and None}  # 占位，下面用 det 造
    from tools.offline_drive_check import det
    cw = {"crosswalk": det("crosswalk", cy=0.85, w=0.50, dist=1.0)}
    # 第一次：靠检出停
    # 2026-12-05：现场关了视觉触发，实际靠 cw_force_stop_sec 兜底；等待要同时盖过它。
    _, _, t = advance(sm, t,
                      max(float(sm.sp.launch_ignore_cw_sec),
                          float(sm.sp.cw_force_stop_sec)) + 1.0,
                      lambda tt: perce(tt, cw))
    assert sm.state == State.CROSSWALK_STOP, f"第一次没停: {sm.state}"
    # 停满 10s 放行
    _, _, t = advance(sm, t, float(sm.sp.crosswalk_stop_sec) + 1.0,
                      lambda tt: perce(tt, cw))
    # 完全视觉版开启红绿灯视觉：人行道放行后可能立刻转入 SIGNAL_STOP，属正常流程。
    assert sm.state in (State.CRUISE, State.SIGNAL_STOP), f"没放行: {sm.state}"
    first_done = sm._t_cw_done
    # 绕过 cw_done_ignore_sec 的忽略窗（把完成时刻往前挪），再喂同样的检出
    sm._t_cw_done = first_done - float(sm.sp.cw_done_ignore_sec) - 1.0
    _, outs, _ = advance(sm, t, 3.0, lambda tt: perce(tt, cw))
    assert sm.state != State.CROSSWALK_STOP, "第二次又停了（重复触发）"


def test_signal_force_stop_when_no_light():
    """阶段 3 满 7 秒、一直没看到灯 -> 必须强制停车。"""
    sm = MissionStateMachine(_cfg(), audio=SilentAudio())
    _skip_if_disabled(sm.sp)
    t = launch(sm)
    sm.phase = 3
    sm._t_phase = t
    limit = float(sm.sp.signal_force_stop_sec)
    _, outs, _ = advance(sm, t, limit + 1.0, lambda tt: perce(tt, {}))
    assert sm.state == State.SIGNAL_STOP, f"红绿灯没兜底: {sm.state}"
    # 2026-12-02：红绿灯现在真的走反向脉冲（brake_pulse_sec 补进 dataclass 后生效），
    #   脉冲段的 note 会带 "_pulse"，不能用等号。
    assert any(str(o.note).startswith("signal_force_stop") for o in outs), "缺兜底日志"


def test_signal_force_stop_only_once_per_phase():
    """红绿灯兜底一个阶段只触发一次（否则停了又停）。"""
    sm = MissionStateMachine(_cfg(), audio=SilentAudio())
    _skip_if_disabled(sm.sp)
    t = launch(sm)
    sm.phase = 3
    sm._t_phase = t
    assert sm._sig_forced is False
    _, _, t = advance(sm, t, float(sm.sp.signal_force_stop_sec) + 1.0,
                      lambda tt: perce(tt, {}))
    assert sm._sig_forced is True, "标记没置位"


# ---------------------------------------------------------------------------
# 2026-11-21 08:49 用户要求的两条"静止期"：
#   · 起步 4s 内人行道不停车
#   · 人行道起步后 4s 内红绿灯不停车
# ---------------------------------------------------------------------------
def test_no_crosswalk_stop_within_launch_ignore():
    """发车后 launch_ignore_cw_sec 内，即使看到斑马线也不许停。"""
    from tools.offline_drive_check import det
    sm = MissionStateMachine(_cfg(), audio=SilentAudio())
    t = launch(sm)
    cw = {"crosswalk": det("crosswalk", cy=0.90, w=0.80, dist=0.5)}
    win = float(sm.sp.launch_ignore_cw_sec)
    # 2026-11-26：策略改成"进段 4s 没识别到就强制停"（cw_force_stop_sec=4.0）。
    # 忽略窗必须**短于**强制兜底，否则"4s 内识别到就正常停"做不到；
    # 同时不能太短，否则发车瞬间车头压着斑马线会立刻误停。
    assert win < float(sm.sp.cw_force_stop_sec), \
        f"launch_ignore_cw_sec({win}) 必须小于 cw_force_stop_sec({sm.sp.cw_force_stop_sec})"
    assert win >= 3.0, f"忽略窗过短（{win}s），发车瞬间车头压斑马线会误停"
    _, _, t = advance(sm, t, win - 0.5, lambda tt: perce(tt, cw))
    assert sm.state != State.CROSSWALK_STOP, f"{win - 0.5:.1f}s 就停了（忽略窗没生效）"
    # 2026-12-05：兜底时刻从 cw_force_stop_sec 算，别硬编码 1.5s（现场改成 5.0 后跑不到）。
    _rest = float(sm.sp.cw_force_stop_sec) - win + 1.0
    _, _, t = advance(sm, t, _rest, lambda tt: perce(tt, cw))
    assert sm.state == State.CROSSWALK_STOP, "忽略窗结束后仍不停"


def test_no_red_stop_within_4s_after_crosswalk():
    """人行道起步后 signal_min_after_cw_sec 内，高置信红灯也不许停。"""
    from tools.offline_drive_check import det
    sm = MissionStateMachine(_cfg(), audio=SilentAudio())
    t = launch(sm)
    sm.phase = 3
    sm._t_phase = t
    red = {"signal_red": det("signal_red", cy=0.90, w=0.40, conf=0.95)}
    # 起步 1s 后（护栏内）
    sm._t_cw_done = t - 1.0
    _, _, t2 = advance(sm, t, 2.0, lambda tt: perce(tt, red))
    assert sm.state != State.SIGNAL_STOP, "人行道起步 3s 内就被红灯停住了"
    # 起步 5s 后（护栏外）应正常红停
    sm._t_cw_done = t2 - 5.0
    _, _, _ = advance(sm, t2, 2.0, lambda tt: perce(tt, red))
    assert sm.state == State.SIGNAL_STOP, "护栏外红灯没停"
