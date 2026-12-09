import re
import os
import datetime

sm_path = "/home/pi/5G/mission/state_machine.py"
os.system(f"cp {sm_path} {sm_path}.bak.{int(datetime.datetime.now().timestamp())}")

with open(sm_path, "r", encoding="utf-8") as f:
    code = f.read()

old_block = """        if self.phase == 3:
            if self._xwf_signal is not None:
                self._signal_seen = True
                sig_state = getattr(self._xwf_signal, "state", "unknown")
                triggered = bool(getattr(self._xwf_signal, "triggered", False))
                if sig_state == "green":
                    if getattr(self, "_t_green", 0.0) == 0.0:
                        self._t_green = now
                    if now - self._t_green > self.sp.signal_green_confirm_sec:
                        self._t_green = 0.0
                        self._set_phase(4, now)
                        self._enter(State.CRUISE, now)
                        return self._out(now, 1, self.speed_cruise, note="signal_green_passed")
                elif sig_state == "red":
                    self._t_green = 0.0
                    lamp_w = float(getattr(self._xwf_signal, "lamp_w", 0.0))
                    if triggered:
                        self._enter(State.SIGNAL_STOP, now)
                        return self._out(now, 2, self.brake_pwm, note="signal_red_stop")
                    if lamp_w >= self.sp.signal_lamp_slow_w and (now - self._t_phase) >= self.sp.signal_creep_delay_sec:
                        return self._out(now, 1, self.speed_creep, note="signal_red_creep")
                    if self.sp.signal_slow_approach and (now - self._t_phase) >= self.sp.signal_creep_delay_sec:
                        return self._out(now, 1, self.speed_creep, note="signal_red_far_slow")
                    return self._out(now, 1, self.speed_approach, note="signal_red_far")"""

new_block = """        if self.phase == 3:
            # 🔥 修复：直接从 perce.signal 获取状态
            sig_state = "unknown"
            triggered = False
            lamp_w = 0.0
            
            if perce is not None and hasattr(perce, "signal") and perce.signal is not None:
                sig_state = getattr(perce.signal, "state", "unknown")
                triggered = bool(getattr(perce.signal, "triggered", False))
                lamp_w = float(getattr(perce.signal, "lamp_w", 0.0))
                
            if sig_state != "unknown":
                self._signal_seen = True
                
            if sig_state == "green" or "signal_green" in dets:
                if getattr(self, "_t_green", 0.0) == 0.0:
                    self._t_green = now
                if now - self._t_green > self.sp.signal_green_confirm_sec:
                    self._t_green = 0.0
                    self._set_phase(4, now)
                    self._enter(State.CRUISE, now)
                    return self._out(now, 1, self.speed_cruise, note="signal_green_passed")
            elif sig_state == "red" or sig_state == "box" or "signal_red" in dets:
                self._t_green = 0.0
                if triggered or lamp_w > 0.22 or ("signal_red" in dets and getattr(dets["signal_red"], "w", 0) > 0.22):
                    self._enter(State.SIGNAL_STOP, now)
                    return self._out(now, 2, self.brake_pwm, note="signal_red_stop")
                if lamp_w >= self.sp.signal_lamp_slow_w and (now - self._t_phase) >= self.sp.signal_creep_delay_sec:
                    return self._out(now, 1, self.speed_creep, note="signal_red_creep")
                return self._out(now, 1, self.speed_approach, note="signal_red_far")"""

code = code.replace(old_block, new_block)
with open(sm_path, "w", encoding="utf-8") as f:
    f.write(code)
print("✅ 状态机红绿灯逻辑已打通！")
