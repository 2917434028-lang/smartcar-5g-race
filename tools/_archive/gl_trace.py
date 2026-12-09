#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 绿灯诊断：打印车上 _st_signal_stop 源码 + runtime launch 值 + 逐帧 state/note
import os, sys, yaml
R = os.path.expanduser("~/5G")
sys.path.insert(0, R)
os.chdir(R)
from common import Detection, LaneInfo, Perception, SignalState, MODE_AUTO
from mission.state_machine import MissionStateMachine as M, State

src = open("mission/state_machine.py", encoding="utf-8").read().splitlines()
i = next(k for k, l in enumerate(src) if "def _st_signal_stop(" in l)
print("---- 车上 _st_signal_stop 源码 ----")
for n, l in enumerate(src[i:i + 20], i + 1):
    print("%4d| %s" % (n, l))
print("----------------------------------")

F = set(getattr(SignalState, "__dataclass_fields__", {}))

def sig(**kw):
    return SignalState(**{k: v for k, v in kw.items() if k in F})

def det(l, w):
    return Detection(l, .5, .4, w, .05, .02, -1., .9)

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
print("cfg mission.launch=%s confirm=%s" % (
    cfg.get("mission", {}).get("signal_green_launch", "MISSINGKEY"),
    cfg.get("mission", {}).get("signal_green_confirm_sec", "MISSINGKEY")))
a = M(cfg)
print("runtime launch=%s confirm=%.2f" % (
    getattr(a.sp, "signal_green_launch", "MISSING"), a.sp.signal_green_confirm_sec))
a._active = True
a.state = State.CRUISE
a.phase = 3
a._t_state = a._t_phase = 0.0
t = 0.0
for _ in range(10):
    t += .05
    a.step(t, MODE_AUTO, Perception(stamp=t, healthy=True, lane=LaneInfo(valid=True),
           signal=sig(state="red", triggered=True, lamp_w=.3),
           detections={"signal_red": det("signal_red", .3)}))
print("红灯后 state=%s" % a.state.name)
t0 = t
for _ in range(16):
    t += .05
    o = a.step(t, MODE_AUTO, Perception(stamp=t, healthy=True, lane=LaneInfo(valid=True),
               signal=sig(state="green"),
               detections={"signal_green": det("signal_green", .05)}))
    print("  +%.2fs %-12s note=%-14s phase=%d pwm=%.0f gd=%.2f"
          % (t - t0, a.state.name, o.note or "-", a.phase, o.speed_pwm,
             getattr(a, "_green_dur", -1)))
