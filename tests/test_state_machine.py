"""任务状态机单元测试：注入感知事件序列，校验状态转移与超时兜底。"""

from __future__ import annotations

import os
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import Detection, LaneInfo, Perception, SignalState  # noqa: E402
from mission.state_machine import MissionStateMachine, State  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
DT = 0.05


class FakeAudio:
    def __init__(self) -> None:
        self.busy = False
        self.spoken = []

    def speak(self, text: str) -> None:
        self.spoken.append(text)
        self.busy = True

    def finish(self) -> None:
        self.busy = False


def det(label, cx=0.5, cy=0.8, w=0.10, h=0.15, area=0.08, dist=1.0, conf=0.9) -> Detection:
    return Detection(label, cx, cy, w, h, area, dist, conf)


def perce(t: float, dets=None, lane_valid=True, signal=None, lane_error=0.0) -> Perception:
    return Perception(
        stamp=t,
        lane=LaneInfo(valid=lane_valid, error_px=lane_error, confidence=0.8),
        detections=dets or {},
        signal=signal or SignalState(),
        healthy=True,
    )


def run(sm, t: float, duration: float, fn, mode="AUTO"):
    """按 DT 推进，返回 (最后一个输出, 全部输出, 结束时间)。"""
    outs = []
    end = t + duration
    while t < end - 1e-9:
        t += DT
        outs.append(sm.step(t, mode, fn(t)))
    return outs[-1], outs, t


def launch(sm, t=0.0):
    """走完 挡板出现 -> 挡板移走 的发车流程。"""
    out, _, t = run(sm, t, 0.05, lambda tt: perce(tt, {"barrier": det("barrier", cy=0.7, area=0.1)}))
    out, _, t = run(sm, t, 0.40, lambda tt: perce(tt, {"barrier": det("barrier", cy=0.7, area=0.1)}))
    assert sm.state == State.WAIT_BARRIER_GONE
    out, _, t = run(sm, t, 0.50, lambda tt: perce(tt))
    assert sm.state == State.CRUISE
    return t


# --------------------------------------------------------------------- 基础


def test_remote_keeps_brake_and_never_arms():
    sm = MissionStateMachine(CFG, audio=FakeAudio())
    out, _, _ = run(sm, 0.0, 1.0, lambda t: perce(t), mode="REMOTE")
    assert out.mode == 2
    assert sm.state == State.INIT


def test_launch_after_barrier_removed():
    sm = MissionStateMachine(CFG, audio=FakeAudio())
    launch(sm)
    assert sm.state == State.CRUISE
    assert sm.phase == 1


def test_barrier_flicker_does_not_launch():
    sm = MissionStateMachine(CFG, audio=FakeAudio())
    t = 0.0
    _, _, t = run(sm, t, 0.20, lambda tt: perce(tt, {"barrier": det("barrier")}))
    _, _, t = run(sm, t, 0.10, lambda tt: perce(tt))
    _, _, t = run(sm, t, 0.20, lambda tt: perce(tt, {"barrier": det("barrier")}))
    assert sm.state == State.WAIT_BARRIER_SEEN

    # 感知断流时挡板按“仍在”处理：可以确认“已就位”，但绝不能发车
    _, outs, _ = run(sm, t, 1.0, lambda tt: perce(0.0))
    assert sm.state in (State.WAIT_BARRIER_SEEN, State.WAIT_BARRIER_GONE)
    assert all(o.mode == 2 for o in outs)


# --------------------------------------------------------------------- 人行横道


def test_crosswalk_stop_10s_then_arrow_window():
    audio = FakeAudio()
    sm = MissionStateMachine(CFG, audio=audio)
    t = launch(sm)

    out, _, t = run(sm, t, 0.10, lambda tt: perce(tt, {"crosswalk": det("crosswalk", dist=1.0)}))
    assert sm.state == State.CROSSWALK_STOP
    assert out.mode == 2
    assert audio.spoken, "进入横道应播报"

    out, _, t = run(sm, t, 9.0, lambda tt: perce(tt, {"crosswalk": det("crosswalk", dist=0.6)}))
    assert sm.state == State.CROSSWALK_STOP, "未满 10 s 不得发车"
    assert out.mode == 2

    audio.finish()
    out, _, t = run(sm, t, 1.5, lambda tt: perce(tt, {"crosswalk": det("crosswalk", dist=0.6)}))
    assert sm.state == State.LANE_CHANGE_WATCH
    assert out.mode == 1

    out, _, t = run(sm, t, 7.5, lambda tt: perce(tt))
    assert sm.state == State.CRUISE
    assert sm.phase == 3


def test_audio_blocking_is_bounded():
    """语音卡住不能把车永久钉在横道，18 s 兜底。"""
    audio = FakeAudio()
    sm = MissionStateMachine(CFG, audio=audio)
    t = launch(sm)
    _, _, t = run(sm, t, 0.10, lambda tt: perce(tt, {"crosswalk": det("crosswalk", dist=1.0)}))
    out, _, _ = run(sm, t, 19.0, lambda tt: perce(tt, {"crosswalk": det("crosswalk", dist=0.8)}))
    assert sm.state == State.LANE_CHANGE_WATCH
    assert out.mode == 1


def test_lane_change_exec_and_settle():
    audio = FakeAudio()
    sm = MissionStateMachine(CFG, audio=audio)
    t = launch(sm)
    _, _, t = run(sm, t, 0.10, lambda tt: perce(tt, {"crosswalk": det("crosswalk", dist=1.0)}))
    audio.finish()
    _, _, t = run(sm, t, 10.2, lambda tt: perce(tt, {"crosswalk": det("crosswalk", dist=0.8)}))
    assert sm.state == State.LANE_CHANGE_WATCH

    out, _, t = run(sm, t, 0.10, lambda tt: perce(tt, {"arrow_left": det("arrow_left", cx=0.4, area=0.02)}))
    assert sm.state == State.LANE_CHANGE_EXEC
    assert out.fixed_steer_deg == pytest.approx(CFG["mission"]["lane_change_steer_left"])

    out, _, t = run(sm, t, 1.4, lambda tt: perce(tt))
    assert sm.state == State.LANE_CHANGE_SETTLE

    out, _, t = run(sm, t, 0.9, lambda tt: perce(tt))
    assert sm.state == State.CRUISE
    assert sm.phase == 3


# --------------------------------------------------------------------- 红绿灯


def _to_signal_phase(sm):
    sm.phase = 3
    sm.state = State.CRUISE


def test_red_light_stops_and_green_releases():
    sm = MissionStateMachine(CFG, audio=FakeAudio())
    launch(sm)
    _to_signal_phase(sm)

    t = 20.0
    red = {"signal_red": det("signal_red", cy=0.25, w=0.09, area=0.02)}
    out, _, t = run(sm, t, 0.10, lambda tt: perce(tt, red, signal=SignalState(state="red", triggered=True)))
    assert sm.state == State.SIGNAL_STOP
    assert out.mode == 2

    out, _, t = run(sm, t, 0.20, lambda tt: perce(tt, {"signal_green": det("signal_green", cy=0.25, w=0.09)},
                                                   signal=SignalState(state="green", triggered=True)))
    assert sm.state == State.SIGNAL_STOP, "绿灯需连续 0.3 s 才放行"

    out, _, t = run(sm, t, 0.20, lambda tt: perce(tt, {"signal_green": det("signal_green", cy=0.25, w=0.09)},
                                                   signal=SignalState(state="green", triggered=True)))
    assert sm.state == State.SIGNAL_CREEP
    assert out.mode == 1


def test_red_light_stationary_guard_creeps():
    sm = MissionStateMachine(CFG, audio=FakeAudio())
    launch(sm)
    _to_signal_phase(sm)
    t = 20.0
    red = {"signal_red": det("signal_red", w=0.09)}
    _, _, t = run(sm, t, 0.10, lambda tt: perce(tt, red, signal=SignalState(state="red")))
    out, _, _ = run(sm, t, 19.0, lambda tt: perce(tt, red, signal=SignalState(state="red")))
    assert out.mode == 1, "停车超过 18 s 必须蠕行兜底"


def test_signal_skip_after_timeout():
    sm = MissionStateMachine(CFG, audio=FakeAudio())
    launch(sm)
    _to_signal_phase(sm)
    sm._t_crosswalk_done = 0.0
    out, _, _ = run(sm, 1.0, 41.0, lambda tt: perce(tt))
    assert sm.phase == 4
    assert out.note in ("skip_signal", "cone_slalom", "park_approach") or out.mode == 1


def test_crosswalk_skip_after_30s():
    sm = MissionStateMachine(CFG, audio=FakeAudio())
    t = launch(sm)
    out, _, _ = run(sm, t, 31.0, lambda tt: perce(tt))
    assert sm.phase in (3, 4)
    assert sm.state != State.CROSSWALK_STOP


# --------------------------------------------------------------------- 锥桶


def test_cone_slalom_biases_away_from_cone():
    sm = MissionStateMachine(CFG, audio=FakeAudio())
    launch(sm)
    sm.phase = 4

    left_cone = {"cone_red": det("cone_red", cx=0.20, cy=0.85, dist=1.5)}
    out, _, _ = run(sm, 20.0, 0.10, lambda tt: perce(tt, left_cone))
    assert sm.state == State.CONE_SLALOM
    assert out.steer_bias_px > 0, "锥桶在左应向右偏"

    sm.reset(30.0)
    launch(sm, 30.0)
    sm.phase = 4
    right_cone = {"cone_blue": det("cone_blue", cx=0.80, cy=0.85, dist=1.5)}
    out, _, _ = run(sm, 40.0, 0.10, lambda tt: perce(tt, right_cone))
    assert sm.state == State.CONE_SLALOM
    assert out.steer_bias_px < 0


def test_cone_slalom_counts_two_passes_and_parks():
    sm = MissionStateMachine(CFG, audio=FakeAudio())
    launch(sm)
    sm.phase = 4
    t = 20.0
    near = {"cone_red": det("cone_red", cx=0.2, cy=0.85, dist=0.9)}
    far = {"cone_red": det("cone_red", cx=0.3, cy=0.7, dist=2.5)}

    _, _, t = run(sm, t, 0.2, lambda tt: perce(tt, near))
    _, _, t = run(sm, t, 0.7, lambda tt: perce(tt, far))
    assert sm._cone_passed == 1
    _, _, t = run(sm, t, 0.2, lambda tt: perce(tt, near))
    _, _, t = run(sm, t, 0.7, lambda tt: perce(tt, far))
    assert sm._cone_passed == 2

    out, _, t = run(sm, t, 2.0, lambda tt: perce(tt, far))
    assert sm.state == State.PARK_APPROACH


# --------------------------------------------------------------------- 停车


def test_park_select_and_stop():
    sm = MissionStateMachine(CFG, audio=FakeAudio())
    launch(sm)
    sm.state = State.PARK_APPROACH
    sm._t_state = 60.0

    plate = {"sign_b": det("sign_b", cx=0.72, cy=0.8, area=0.09)}
    out, _, t = run(sm, 60.0, 0.10, lambda tt: perce(tt, plate))
    assert sm.state == State.PARK_SELECT

    out, _, t = run(sm, 61.0, 0.4, lambda tt: perce(tt, plate))
    assert sm.state == State.PARK_ALIGN
    assert sm._park_target == "sign_b"
    assert sm._park_dir > 0

    out, _, t = run(sm, t, 0.9, lambda tt: perce(tt, plate))
    assert sm.state == State.PARK_CREEP

    out, _, t = run(sm, t, 1.8, lambda tt: perce(tt, plate))
    assert sm.state == State.PARKED
    assert out.mode == 2


# --------------------------------------------------------------------- 安全


def test_estop_locks_brake():
    sm = MissionStateMachine(CFG, audio=FakeAudio())
    launch(sm)
    out, _, _ = run(sm, 10.0, 0.5, lambda tt: perce(tt), mode="ESTOP")
    assert sm.state == State.ESTOP
    assert out.mode == 2


def test_lane_lost_stops_after_6s():
    sm = MissionStateMachine(CFG, audio=FakeAudio())
    t = launch(sm)
    outs = run(sm, t, 8.0, lambda tt: perce(tt, lane_valid=False))[1]
    notes = [o.note for o in outs if o.mode == 2]
    assert "lane_lost_stop" in notes


def test_determinism():
    def script():
        sm = MissionStateMachine(CFG, audio=FakeAudio())
        t = launch(sm)
        seq = []
        seq.append(sm.step(t + 0.05, "AUTO", perce(t + 0.05, {"crosswalk": det("crosswalk", dist=1.0)})).state)
        seq.append(sm.state.value)
        return seq

    assert script() == script()
