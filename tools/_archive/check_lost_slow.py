"""验证"丢线渐进降速"真的作用在 PWM 上（端到端，不看代码猜）。

直接驱动 ControlThread._drive_auto()，喂真实的 MissionOutput / Perception，
记录 actuator 实际收到的油门。判据：
  丢线 < lost_slow_sec        -> 仍是全速
  丢线 ~ lost_deep_sec 之后   -> 稳定在 neutral + 油门*lost_speed_scale
  视觉恢复后                  -> 平滑回到全速（不突跳）
  固定舵角（绕锥/锁直）期间    -> 不受影响
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import LaneInfo, MissionOutput, Perception          # noqa: E402
from config import load_config                                  # noqa: E402
from control.loop import ControlThread                          # noqa: E402


class FakeActuator:
    brake_pwm = 9000.0

    def __init__(self):
        self.rows = []

    def apply(self, steer, throttle, mode):
        self.rows.append((steer, throttle, mode))


class Slot:
    def __init__(self):
        self.v = None
        self.stamp = 0.0

    def set(self, v, t):
        self.v, self.stamp = v, t

    def get(self):
        return self.v, self.stamp, None


class Modes:
    mode = 1


class HB:
    def beat(self, _):
        pass


def build():
    cfg = load_config(str(ROOT / "config.yaml"))
    act = FakeActuator()
    ps, ms = Slot(), Slot()
    th = ControlThread(cfg, act, ps, ms, Slot(), Slot(), Modes(), HB())
    th._lane_ok_t = 0.0
    return cfg, act, th, ps, ms


def run_case(cfg, label, lost_from, lost_to, dt=0.02, pre=0.30, total=2.4):
    """0~pre 有视觉；pre~lost_to 丢线；之后恢复。返回 PDP(时间, 油门)。"""
    act = FakeActuator()
    ps, ms = Slot(), Slot()
    th = ControlThread(cfg, act, ps, ms, Slot(), Slot(), Modes(), HB())
    th._lane_ok_t = 0.0

    speed_cmd = 13200.0
    neutral = float(cfg["vehicle"]["neutral_pwm"])
    t = 0.0
    out = MissionOutput(state="CRUISE", mode=1, speed_pwm=speed_cmd, note="x")
    samples = []
    while t < total:
        valid = t < pre
        lane = (LaneInfo(valid=True, error_px=5.0, confidence=0.95,
                         center_px=155.0, left_px=30.0, right_px=280.0)
                if valid else LaneInfo())
        ps.set(Perception(stamp=t, lane=lane, healthy=True), t)
        ms.set(out, t)
        th._drive_auto(t, dt, ps.v, t)
        if act.rows:
            samples.append((t, act.rows[-1][1]))
        t += dt

    print(f"\n--- {label} ---")
    print(f"    命令油门={speed_cmd:.0f}  neutral={neutral:.0f}  "
          f"最低档应为 {neutral + (speed_cmd-neutral)*cfg['control']['lost_speed_scale']:.0f}")
    for tt in (0.10, 0.29, 0.45, 0.70, 1.00, 1.30, 1.60, 2.00, 2.30):
        hit = [p for t2, p in samples if abs(t2 - tt) < dt * 0.6]
        if hit:
            print(f"    t={tt:4.2f}s  油门={hit[0]:7.1f}")
    return samples, neutral, speed_cmd


def main() -> int:
    cfg, _, _, _, _ = build()
    c = cfg["control"]
    speed_cmd, neutral = 13200.0, float(cfg["vehicle"]["neutral_pwm"])
    scale = float(c["lost_speed_scale"])
    s, _, _ = run_case(cfg, "丢线 0.30s -> 2.4s 全丢", 0.30, 2.40)

    def at(t0):
        return [p for t2, p in s if abs(t2 - t0) < 0.011]

    ok = True
    p03 = at(0.19)[0]
    if abs(p03 - speed_cmd) > 1.0:
        print(f"  [FAIL] 丢线前应全速，实际 {p03:.0f}"); ok = False

    # 丢线从 0.30 起算，_lane_ok_t 停在 0.28 左右。
    # t=0.49 -> 已丢 0.21s < lost_slow_sec(0.4) -> 仍应全速（短丢线不打断节奏）
    p_slow = at(0.49)[0]
    if abs(p_slow - speed_cmd) > 1.0:
        print(f"  [FAIL] 丢线未满 {c['lost_slow_sec']}s 不该降速，实际 {p_slow:.0f}"); ok = False
    else:
        print(f"  [OK] 丢线 0.21s 仍全速 {p_slow:.0f}（阈值 {c['lost_slow_sec']}s）")

    # t=1.00 -> 已丢 0.72s，应明确低于全速
    p09 = at(0.99)[0]
    if not (neutral < p09 < speed_cmd - 30):
        print(f"  [FAIL] 丢线 0.7s 应已降速，实际 {p09:.0f}"); ok = False
    else:
        print(f"  [OK] 丢线 0.7s 已降速到 {p09:.0f}")

    p20 = at(1.99)[0]
    low = neutral + (speed_cmd - neutral) * scale
    if abs(p20 - low) > 40.0:
        print(f"  [FAIL] 深丢线应稳定在 {low:.0f}，实际 {p20:.0f}"); ok = False
    else:
        print(f"  [OK] 深丢线稳定在 {p20:.0f}（目标 {low:.0f}）")

    # 恢复：把预置段拉长，在中途恢复视觉
    s2 = []
    act = FakeActuator(); ps, ms = Slot(), Slot()
    th = ControlThread(cfg, act, ps, ms, Slot(), Slot(), Modes(), HB())
    th._lane_ok_t = 0.0
    out = MissionOutput(state="CRUISE", mode=1, speed_pwm=speed_cmd, note="x")
    t = 0.0
    while t < 3.0:
        valid = t < 0.3 or t >= 1.5      # 0.3~1.5 丢线，之后恢复
        lane = (LaneInfo(valid=True, error_px=5.0, confidence=0.95,
                         center_px=155.0, left_px=30.0, right_px=280.0)
                if valid else LaneInfo())
        ps.set(Perception(stamp=t, lane=lane, healthy=True), t)
        ms.set(out, t)
        th._drive_auto(t, dt=0.02, perc=ps.v, perc_stamp=t)
        if act.rows:
            s2.append((t, act.rows[-1][1]))
        t += 0.02
    print("\n--- 视觉恢复后的爬升 ---")
    for tt in (1.49, 1.55, 1.70, 1.90, 2.20, 2.60):
        hit = [p for t2, p in s2 if abs(t2 - tt) < 0.011]
        if hit:
            print(f"    t={tt:4.2f}s  油门={hit[0]:7.1f}")
    back = [p for t2, p in s2 if abs(t2 - 2.60) < 0.011]
    if back and abs(back[0] - speed_cmd) > 20.0:
        print(f"  [FAIL] 恢复 1.1s 后应回到全速，实际 {back[0]:.0f}"); ok = False
    else:
        print(f"  [OK] 恢复后回到全速 {back[0]:.0f}" if back else "  [SKIP]")

    # 固定舵角期间不受影响
    act = FakeActuator(); ps, ms = Slot(), Slot()
    th = ControlThread(cfg, act, ps, ms, Slot(), Slot(), Modes(), HB())
    th._lane_ok_t = 0.0
    out2 = MissionOutput(state="CONE_AVOID", mode=1, speed_pwm=12700.0,
                         note="cone", fixed_steer_deg=119.0)
    t = 0.0
    while t < 2.0:
        ps.set(Perception(stamp=t, lane=LaneInfo(), healthy=True), t)
        ms.set(out2, t)
        th._drive_auto(t, 0.02, ps.v, t)
        t += 0.02
    final = act.rows[-1][1]
    if abs(final - 12700.0) > 1.0:
        print(f"  [FAIL] 固定舵角期间不该降速，实际 {final:.0f}"); ok = False
    else:
        print(f"  [OK] 固定舵角期间油门保持 {final:.0f}（未降速）")

    print("\n结果:", "全部通过" if ok else "有失败项")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
