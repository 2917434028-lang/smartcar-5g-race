"""整场赛程回归：脚本化感知驱动状态机，校验全流程顺序与关键时长。"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.simulate_race import simulate  # noqa: E402

EXPECTED = [
    "WAIT_BARRIER_SEEN",
    "WAIT_BARRIER_GONE",
    "CRUISE",
    "CROSSWALK_STOP",
    "LANE_CHANGE_WATCH",
    "LANE_CHANGE_EXEC",
    "LANE_CHANGE_SETTLE",
    "CRUISE",
    "SIGNAL_STOP",
    "SIGNAL_CREEP",
    "CRUISE",
    "CONE_SLALOM",
    "PARK_APPROACH",
    "PARK_SELECT",
    "PARK_ALIGN",
    "PARK_CREEP",
    "PARKED",
]


def _run():
    timeline, spoken = simulate(90.0)
    return timeline, spoken


def test_full_race_sequence():
    timeline, _ = _run()
    assert [s for _, s, _, _ in timeline] == EXPECTED


def test_crosswalk_stop_at_least_10s():
    timeline, spoken = _run()
    t_stop = next(t for t, s, _, _ in timeline if s == "CROSSWALK_STOP")
    t_go = next(t for t, s, _, _ in timeline if s == "LANE_CHANGE_WATCH")
    assert (t_go - t_stop) >= 10.0
    assert spoken, "人行横道必须播报"


def test_waiting_states_brake():
    timeline, _ = _run()
    for t, state, _, mode in timeline:
        if state in ("WAIT_BARRIER_SEEN", "WAIT_BARRIER_GONE", "CROSSWALK_STOP", "SIGNAL_STOP", "PARKED"):
            assert mode == 2, f"{state} @ {t}s 应为刹车"


def test_driving_states_not_braking():
    timeline, _ = _run()
    for t, state, _, mode in timeline:
        if state in ("CRUISE", "CONE_SLALOM", "SIGNAL_CREEP", "PARK_CREEP"):
            assert mode == 1, f"{state} @ {t}s 应为驱动"


def test_finishes_parked():
    timeline, _ = _run()
    assert timeline[-1][1] == "PARKED"
    assert timeline[-1][0] < 60.0, "整场流程不应超过 60 s"
