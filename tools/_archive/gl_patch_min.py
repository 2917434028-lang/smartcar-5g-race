#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 绿灯直接起步 车端补丁（幂等）。用法: python3 tools/gl_patch_min.py [--revert]
import os, re, sys, glob, shutil, time, py_compile
R = os.path.expanduser("~/5G")
SM = R + "/mission/state_machine.py"
CFG = R + "/config.yaml"

def sub(s, old, new, name):
    if old not in s:
        sys.exit("[中止] 锚点缺失: %s（车上版本不一致，别硬改）" % name)
    return s.replace(old, new, 1)

def check():
    sys.path.insert(0, R); os.chdir(R)
    from common import Perception, SignalState, LaneInfo, MODE_AUTO
    from mission.state_machine import MissionStateMachine as M, State
    a = M({"vehicle": {"neutral_pwm": 1500000, "brake_pwm": 11200},
           "mission": {"signal_green_confirm_sec": 0.45}, "speed": {"cruise": 12600}})
    a._active = True; a.state = State.CRUISE; a.phase = 3
    a._t_state = a._t_phase = 0.0
    t = 0.0
    for i in range(40):
        t += 0.05
        a.step(t, MODE_AUTO, Perception(stamp=t, healthy=True, lane=LaneInfo(valid=True),
               signal=SignalState(state="red", board_w=0.02 + 0.43 * i / 39.0)))
        if a.state is State.SIGNAL_STOP:
            break
    if a.state is not State.SIGNAL_STOP:
        print("自检 FAIL 红灯没刹停 state=%s" % a.state.name); return 2
    t0 = t
    for _ in range(40):
        t += 0.05
        o = a.step(t, MODE_AUTO, Perception(stamp=t, healthy=True, lane=LaneInfo(valid=True),
                   signal=SignalState(state="green", board_w=0.45)))
        if o.note == "green_launch":
            ok = a.phase == 4 and abs(o.speed_pwm - 12600) < 1
            print("自检 %.2fs 后 green_launch PWM=%.0f phase=%d -> %s" % (
                t - t0, o.speed_pwm, a.phase, "PASS" if ok else "FAIL"))
            return 0 if ok else 2
    print("自检 FAIL 没触发 green_launch 末态=%s" % a.state.name); return 2

def main():
    if "--revert" in sys.argv:
        b = sorted(glob.glob(SM + ".bak.gl.*"))
        if not b:
            sys.exit("没有备份可回滚")
        shutil.copy2(b[-1], SM)
        for c in sorted(glob.glob(CFG + ".bak.gl.*")):
            shutil.copy2(c, CFG)
        print("已回滚 " + os.path.basename(b[-1])); return 0
    sm = open(SM, encoding="utf-8").read()
    cfg = open(CFG, encoding="utf-8").read()
    if "signal_green_launch" in sm:
        print("state_machine.py 已含 signal_green_launch，跳过改动"); return check()
    # 1 参数开关
    sm = sub(sm, "    announcement: str",
             "    # 绿灯放行：True=确认即直接起步（phase4+巡航速度）；False=旧的先蠕行 2s\n"
             "    signal_green_launch: bool = True\n    announcement: str", "dataclass 字段")
    # 2 构造参数
    sm = sub(sm, 'signal_slow_approach=bool(m.get("signal_slow_approach", False)),\n',
             'signal_slow_approach=bool(m.get("signal_slow_approach", False)),\n'
             '            signal_green_launch=bool(m.get("signal_green_launch", True)),\n', "构造参数")
    # 3 确认门限 > 改 >=
    sm = sub(sm, "if now - self._t_green > self.sp.signal_green_confirm_sec:",
             "if now - self._t_green >= self.sp.signal_green_confirm_sec:", "确认门限")
    # 4 unknown 也要清零
    sm = sub(sm, 'note="signal_red_far")\n            if not handled:',
             'note="signal_red_far")\n'
             '                else:\n'
             '                    self._t_green = 0.0   # unknown：确认窗必须连续，断一帧重来\n'
             '            if not handled:', "unknown 清零")
    # 5 绿灯直接起步
    sm = sub(sm, "            if self._green_dur >= self.sp.signal_green_confirm_sec:\n"
                 "                self._enter(State.SIGNAL_CREEP, now)\n"
                 '                return self._out(now, 1, self.speed_creep, note="green_creep")',
             "            if self._green_dur >= self.sp.signal_green_confirm_sec:\n"
             "                self._green_dur = 0.0\n"
             "                if self.sp.signal_green_launch:\n"
             "                    # 确认窗满 -> 直接 phase4 + 巡航速度，不再蠕行 creep_sec(2s)\n"
             "                    self._set_phase(4, now)\n"
             "                    self._t_signal_passed = now\n"
             "                    self._enter(State.CRUISE, now)\n"
             '                    return self._out(now, 1, self.speed_cruise, note="green_launch")\n'
             "                self._enter(State.SIGNAL_CREEP, now)\n"
             '                return self._out(now, 1, self.speed_creep, note="green_creep")', "绿灯起步")
    # 6 config
    if "signal_green_launch" not in cfg:
        m = re.search(r"^  signal_creep_sec:.*\n", cfg, re.M)
        if not m:
            sys.exit("[中止] config.yaml 找不到 signal_creep_sec")
        cfg = cfg[:m.end()] + "  signal_green_launch: true  # 绿灯确认后直接起步；false=旧的先蠕行 2s\n" + cfg[m.end():]
    m = re.search(r"^(  signal_green_confirm_sec:\s*)([0-9.]+)", cfg, re.M)
    if m and abs(float(m.group(2)) - 0.3) < 1e-6:
        cfg = cfg[:m.start(2)] + "0.45" + cfg[m.end(2):]
    b1 = SM + ".bak.gl." + time.strftime("%Y%m%d_%H%M%S")
    b2 = CFG + ".bak.gl." + time.strftime("%Y%m%d_%H%M%S")
    shutil.copy2(SM, b1); shutil.copy2(CFG, b2)
    try:
        open(SM, "w", encoding="utf-8", newline="\n").write(sm)
        open(CFG, "w", encoding="utf-8", newline="\n").write(cfg)
        py_compile.compile(SM, doraise=True)
    except Exception as e:
        shutil.copy2(b1, SM); shutil.copy2(b2, CFG)
        sys.exit("[失败已回滚] %r" % e)
    print("PATCH_OK 备份=%s" % os.path.basename(b1))
    print(re.search(r"^  signal_green_confirm_sec:.*$", cfg, re.M).group(0).split("#")[0].strip())
    print(re.search(r"^  signal_green_launch:.*$", cfg, re.M).group(0).split("#")[0].strip())
    return check()

if __name__ == "__main__":
    sys.exit(main())
