#!/usr/bin/env python3
"""直线急刹测试 —— 只改下面 6 个数，然后直接跑。

    python3 tools/brake_test.py

跑完量一下"起点线 → 车头"，就是滑行距离。
觉得刹不住就加大 PULSE_SEC（时间）或减小 PULSE_PWM（力度）。
"""
import os
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from control.pwm import PwmActuator  # noqa: E402

# ================== 改这里 ==================
CRUISE_PWM = 12300      # 前进油门（越大越快）
RUN_SEC = 5.0           # 前进多少秒（留出加速时间）
PULSE_PWM = 6000        # 反脉冲力度（越小越狠；12000=停，6000=极限反转）
PULSE_SEC = 3.5         # 反脉冲多少秒  ← 刹不住先加这个
BRAKE_PWM = 11200       # 脉冲之后保持的刹车值
HOLD_SEC = 1.2          # 刹车保持多少秒
# ============================================

cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
NEUTRAL = float(cfg["vehicle"]["neutral_pwm"])

print(f"前进 {CRUISE_PWM:.0f} × {RUN_SEC:.2f}s")
print(f"反脉冲 {PULSE_PWM:.0f} × {PULSE_SEC:.2f}s   （{(PULSE_PWM - NEUTRAL) / NEUTRAL * 100:+.0f}% vs 中位）")
print(f"刹车 {BRAKE_PWM:.0f} × {HOLD_SEC:.2f}s")
print()
for i in (3, 2, 1):
    print(f"  {i}...")
    time.sleep(1.0)

act = PwmActuator(cfg)
try:
    act.set_throttle(NEUTRAL)
    time.sleep(0.6)

    t0 = time.perf_counter()
    act.set_throttle(CRUISE_PWM)
    time.sleep(RUN_SEC)

    t1 = time.perf_counter()
    act.set_throttle(PULSE_PWM)
    time.sleep(PULSE_SEC)

    t2 = time.perf_counter()
    act.set_throttle(BRAKE_PWM)
    time.sleep(HOLD_SEC)

    t3 = time.perf_counter()
    act.set_throttle(NEUTRAL)

    print(f"前进 {t1 - t0:.2f}s | 反脉冲 {t2 - t1:.2f}s | 刹车 {t3 - t2:.2f}s")
    print("量一下 起点线 → 车头")
except KeyboardInterrupt:
    print("\n中断，立即刹停")
finally:
    try:
        act.brake()
        act.set_throttle(NEUTRAL)
    except Exception:
        pass
    print("已回中位")
