#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 绿灯直接起步 自检（按车上 SignalState 实际字段构造，缺字段不报错）
import os, sys
R = os.path.expanduser("~/5G")
sys.path.insert(0, R)
os.chdir(R)
from common import Detection, LaneInfo, Perception, SignalState, MODE_AUTO
from mission.state_machine import MissionStateMachine as M, State

F = set(getattr(SignalState, "__dataclass_fields__", {}))
print("SignalState 字段:", sorted(F) or "(非 dataclass)")
print("state_machine 有 signal_green_launch:",
      "signal_green_launch" in open(R + "/mission/state_machine.py", encoding="utf-8").read())

def sig(**kw):
    return SignalState(**{k: v for k, v in kw.items() if k in F})

def det(label, w):
    return Detection(label, 0.5, 0.4, w, 0.05, 0.02, -1.0, 0.9)

a = M({"vehicle": {"neutral_pwm": 1500000, "brake_pwm": 11200},
       "mission": {"signal_green_confirm_sec": 0.45},
       "speed": {"cruise": 12600, "approach": 12550, "creep": 12350}})
a._active = True
a.state = State.CRUISE
a.phase = 3
a._t_state = a._t_phase = 0.0
t = 0.0
for _ in range(20):
    t += 0.05
    a.step(t, MODE_AUTO,
           Perception(stamp=t, healthy=True, lane=LaneInfo(valid=True),
                      signal=sig(state="red", triggered=True, lamp_w=0.30),
                      detections={"signal_red": det("signal_red", 0.30)}))
    if a.state is State.SIGNAL_STOP:
        break
if a.state is not State.SIGNAL_STOP:
    print("FAIL 红灯没刹停 state=%s" % a.state.name)
    sys.exit(2)
print("红灯刹停 OK（%.2fs 进 SIGNAL_STOP）" % t)

t0 = t
for _ in range(60):
    t += 0.05
    o = a.step(t, MODE_AUTO,
               Perception(stamp=t, healthy=True, lane=LaneInfo(valid=True),
                          signal=sig(state="green"),
                          detections={"signal_green": det("signal_green", 0.05)}))
    if o.note in ("green_launch", "green_creep", "signal_green_passed"):
        ok = o.note == "green_launch" and a.phase == 4
        print("绿灯后 %.2fs  %s  PWM=%.0f  phase=%d -> %s"
              % (t - t0, o.note, o.speed_pwm, a.phase, "PASS" if ok else "FAIL"))
        sys.exit(0 if ok else 2)
print("FAIL 60 帧内没放行 末态=%s" % a.state.name)
sys.exit(2)
