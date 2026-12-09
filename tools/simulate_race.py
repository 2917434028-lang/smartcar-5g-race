#!/usr/bin/env python3
"""整场赛程仿真：用脚本化感知驱动状态机，打印完整时间线。

不接相机、不写 PWM，只验证“感知事件 -> 状态转移 -> 模式/速度输出”是否符合
比赛流程，可作为改状态机后的第一道回归。

    python tools/simulate_race.py            # 打印时间线
    python tools/simulate_race.py --seconds 90
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import yaml  # noqa: E402

from common import Detection, LaneInfo, Perception, SignalState  # noqa: E402
from mission.state_machine import MissionStateMachine  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))


class FakeAudio:
    busy = False

    def __init__(self) -> None:
        self.spoken = []

    def speak(self, text: str) -> None:
        self.spoken.append(text)


def det(label, cx=0.5, dist=1.0, w=0.1, cy=0.8, area=0.08, conf=0.9) -> Detection:
    return Detection(label, cx, cy, w, 0.15, area, dist, conf)


def scene(t: float):
    """按时间给出脚本化感知。返回 (detections, signal_state)。"""
    dets = {}
    signal = SignalState()

    if t < 1.00:
        dets["barrier"] = det("barrier", cy=0.7, area=0.12, dist=0.5)

    if 8.0 <= t < 21.0:
        dets["crosswalk"] = det("crosswalk", dist=1.05, w=0.62, cy=0.75)

    if 22.0 <= t < 23.0:
        dets["arrow_left"] = det("arrow_left", cx=0.35, dist=0.8, area=0.02)

    if 26.0 <= t < 32.0:
        dets["signal_red"] = det("signal_red", cx=0.5, cy=0.25, w=0.09, dist=-1)
        signal = SignalState(state="red", triggered=True)
    elif 32.0 <= t < 34.0:
        dets["signal_green"] = det("signal_green", cx=0.5, cy=0.25, w=0.09, dist=-1)
        signal = SignalState(state="green", triggered=True)

    # 两个锥桶：距离随时间逼近（模拟车辆接近 -> 驶过）
    if 36.0 <= t < 37.0:
        k = (t - 36.0) / 1.0
        dets["cone_red"] = det("cone_red", cx=0.30, dist=1.60 - 0.75 * k, cy=0.78 + 0.10 * k)
    elif 37.0 <= t < 38.2:
        k = (t - 37.0) / 1.2
        dets["cone_blue"] = det("cone_blue", cx=0.72, dist=2.60 - 1.85 * k, cy=0.70 + 0.16 * k)
    elif 38.2 <= t < 39.2:
        k = (t - 38.2) / 1.0
        dets["cone_red"] = det("cone_red", cx=0.42, dist=1.60 - 0.80 * k, cy=0.78 + 0.10 * k)

    if t >= 41.0:
        dets["sign_b"] = det("sign_b", cx=0.72, dist=1.2, area=0.10, cy=0.80)

    return dets, signal


def simulate(seconds: float = 90.0, dt: float = 0.05):
    """返回 [(t, state, note, mode)] 的状态变化时间线。"""
    audio = FakeAudio()
    sm = MissionStateMachine(CFG, audio=audio)
    timeline = []
    last = ""
    t = 0.0
    while t < seconds:
        t = round(t + dt, 6)
        dets, signal = scene(t)
        perce = Perception(
            stamp=t,
            lane=LaneInfo(valid=True, error_px=0.0, confidence=0.9),
            detections=dets,
            signal=signal,
            healthy=True,
        )
        out = sm.step(t, "AUTO", perce)
        if out.state != last:
            timeline.append((t, out.state, out.note, out.mode))
            last = out.state
        if out.state == "PARKED":
            break
    return timeline, audio.spoken


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="整场赛程仿真")
    ap.add_argument("--seconds", type=float, default=90.0)
    args = ap.parse_args(argv)

    timeline, spoken = simulate(args.seconds)
    print(f"{'t(s)':>7}  {'state':<20} {'mode':>4}  note")
    for t, state, note, mode in timeline:
        print(f"{t:7.2f}  {state:<20} {mode:>4}  {note}")
    print(f"\n状态数: {len(timeline)}  播报: {spoken}")
    return 0 if timeline and timeline[-1][1] == "PARKED" else 1


if __name__ == "__main__":
    sys.exit(main())
