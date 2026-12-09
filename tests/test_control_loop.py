"""控制线程 / 看门狗测试：方向正确、指令超时刹车、心跳超时刹车。"""

from __future__ import annotations

import os
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import (  # noqa: E402
    Cmd,
    Heartbeat,
    LaneInfo,
    LatestSlot,
    MissionOutput,
    ModeManager,
    Perception,
)
from control.loop import ControlThread  # noqa: E402
from watchdog import WatchdogThread  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))


class FakeActuator:
    def __init__(self) -> None:
        self.calls = []
        self.brake_pwm = CFG["vehicle"]["brake_pwm"]
        self.brakes = 0

    def apply(self, steer_deg, throttle, mode):
        self.calls.append((float(steer_deg), float(throttle), int(mode)))

    def brake(self):
        self.brakes += 1
        self.calls.append((None, self.brake_pwm, 2))


def _perception(stamp: float, error_px: float, valid: bool = True) -> Perception:
    return Perception(stamp=stamp, lane=LaneInfo(valid=valid, error_px=error_px, confidence=0.9), healthy=True)


def _run_control(seconds: float, setup) -> FakeActuator:
    act = FakeActuator()
    hb = Heartbeat()
    modes = ModeManager()
    perc_slot, mission_slot, teleop_slot = LatestSlot(), LatestSlot(), LatestSlot()
    setup(modes, perc_slot, mission_slot, teleop_slot)
    th = ControlThread(CFG, act, perc_slot, mission_slot, teleop_slot, modes, hb)
    th.start()
    time.sleep(seconds)
    th.stop()
    th.join(timeout=2.0)
    return act


def test_positive_error_steers_left_in_auto():
    def setup(modes, perc_slot, mission_slot, teleop_slot):
        modes.request_auto()
        t = time.monotonic()
        perc_slot.publish(_perception(t, 150.0), t)
        mission_slot.publish(MissionOutput(state="CRUISE", mode=1, speed_pwm=13200, stamp=t), t)

    act = _run_control(0.35, setup)
    drv = [c for c in act.calls if c[2] == 1]
    assert drv, "AUTO 下应输出驱动"
    assert drv[-1][0] > 111.0, "车偏右（error>0）必须左打舵"


def test_bias_moves_target_right():
    def setup(modes, perc_slot, mission_slot, teleop_slot):
        modes.request_auto()
        t = time.monotonic()
        perc_slot.publish(_perception(t, 0.0), t)
        mission_slot.publish(MissionOutput(state="CONE_SLALOM", mode=1, speed_pwm=12500, steer_bias_px=110.0, stamp=t), t)

    act = _run_control(0.35, setup)
    drv = [c for c in act.calls if c[2] == 1]
    assert drv and drv[-1][0] < 111.0, "向右偏置必须右打舵"


def test_remote_without_cmd_brakes():
    def setup(modes, perc_slot, mission_slot, teleop_slot):
        modes.request_reset()  # 保持 REMOTE
        teleop_slot.publish(Cmd(mode=1, steering_deg=111.0, throttle_pwm=13000), time.monotonic() - 1.0)

    act = _run_control(0.25, setup)
    assert act.calls and act.calls[-1][2] == 2, "遥控心跳过期必须刹车"


def test_remote_applies_operator_command():
    def setup(modes, perc_slot, mission_slot, teleop_slot):
        modes.request_reset()
        teleop_slot.publish(Cmd(mode=1, steering_deg=120.0, throttle_pwm=12800), time.monotonic())

    act = _run_control(0.15, setup)
    assert any(c[2] == 1 and c[1] == 12800 for c in act.calls)


def test_stale_mission_output_brakes():
    def setup(modes, perc_slot, mission_slot, teleop_slot):
        modes.request_auto()
        t = time.monotonic()
        perc_slot.publish(_perception(t, 0.0), t)
        mission_slot.publish(MissionOutput(state="CRUISE", mode=1, speed_pwm=13200, stamp=t - 2.0), t - 2.0)

    act = _run_control(0.25, setup)
    assert act.calls[-1][2] == 2, "任务输出超过 0.4 s 必须刹车"


def test_unhealthy_perception_brakes_in_auto():
    def setup(modes, perc_slot, mission_slot, teleop_slot):
        modes.request_auto()
        t = time.monotonic()
        p = _perception(t, 0.0)
        p.healthy = False
        perc_slot.publish(p, t)
        mission_slot.publish(MissionOutput(state="CRUISE", mode=1, speed_pwm=13200, stamp=t), t)

    act = _run_control(0.25, setup)
    assert act.calls[-1][2] == 2, "感知不健康必须刹车"


def test_watchdog_brakes_when_control_silent():
    act = FakeActuator()
    hb = Heartbeat()
    modes = ModeManager()
    wd = WatchdogThread(CFG, act, hb, modes)
    wd.start()
    time.sleep(0.3)
    wd.stop()
    wd.join(timeout=2.0)
    assert act.brakes > 0


def test_watchdog_quiet_when_heartbeats_fresh():
    act = FakeActuator()
    hb = Heartbeat()
    modes = ModeManager()
    modes.request_auto()
    for name in ("control", "mission", "camera", "vision", "teleop"):
        hb.beat(name)  # 看门狗启动前先有心跳（实车启动顺序同理）
    wd = WatchdogThread(CFG, act, hb, modes)
    wd.start()
    deadline = time.monotonic() + 0.3
    while time.monotonic() < deadline:
        for name in ("control", "mission", "camera", "vision", "teleop"):
            hb.beat(name)
        time.sleep(0.01)
    wd.stop()
    wd.join(timeout=2.0)
    assert act.brakes == 0
