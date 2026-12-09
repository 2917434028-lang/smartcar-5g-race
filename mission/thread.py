"""任务线程：20 Hz 驱动状态机，把 Mode/Speed/Bias 发布给控制线程。"""

from __future__ import annotations

import logging
import time

from common import Heartbeat, LatestSlot, Rate, StoppableThread
from mission.state_machine import MissionStateMachine

log = logging.getLogger("mission")


class MissionThread(StoppableThread):
    def __init__(
        self,
        cfg: dict,
        perception_slot: LatestSlot,
        mission_slot: LatestSlot,
        signal_slot: LatestSlot,
        modes,
        heartbeat: Heartbeat,
        audio=None,
        logger=None,
        on_error=None,
    ) -> None:
        super().__init__("mission", on_error)
        self.sm = MissionStateMachine(cfg, audio=audio)
        self.perception_slot = perception_slot
        self.mission_slot = mission_slot
        self.signal_slot = signal_slot
        self.modes = modes
        self.hb = heartbeat
        self.logger = logger
        self._last_state = ""
        self._last_qr = ""

    def run_loop(self) -> None:
        rate = Rate(20)
        while not self.stopped:
            now = time.monotonic()
            perce, _, _ = self.perception_slot.get()
            # 红绿灯数据源：signal_slot（第二路相机专用通道）优先，否则用本帧视觉快照。
            # FIX(2026-11-08c): 全工程没有任何一处 publish signal_slot，所以这里
            # `sig_state` 恒为 None -> _xwf_signal 恒为 None、main.py 日志恒显示
            # "红绿灯: None"。用 perce.signal 兜底并回填 slot，日志与状态机才看得到真实值。
            sig_state, sig_stamp, _ = self.signal_slot.get()
            vis_sig = getattr(perce, "signal", None) if perce is not None else None
            stale = sig_state is None or (now - float(sig_stamp or 0.0)) > 0.5
            if vis_sig is not None and stale:
                sig_state = vis_sig
                self.signal_slot.publish(vis_sig, now)
            # r4 状态机不消费 _xwf_signal（红绿灯判定走 perce.signal 的板宽权重），
            # 旧调试补丁往 sm 上挂这个属性会直接 AttributeError 崩线程，
            # 只留线程内部引用供下方日志使用。
            self._sig_last = sig_state

            out = self.sm.step(now, self.modes.mode, perce)
            # 如果进入锥桶/停车区 (phase 4/5)，在 note 里打上暗号
            if getattr(self.sm, 'phase', 1) >= 4:
                if not str(out.note).startswith("p45_"):
                    out.note = f"p45_{out.note}"
            
            self.mission_slot.publish(out, now)

            qr = getattr(perce, "qr_text", "") if perce is not None else ""
            if qr and qr != self._last_qr:
                self._last_qr = qr
                log.info("识别到二维码: %s", qr)
                if self.logger is not None:
                    self.logger.event("qr", qr)
            self.hb.beat("mission")

            # 状态切换时高亮打印
            if out.state != self._last_state:
                self._last_state = out.state
                if self.logger is not None:
                    self.logger.event("state", out.state, out.note)
                log.info("🔥 状态切换 -> %s (%s)", out.state, out.note)
            
            # 日志去重：状态/动作/识别结果有变化才打印，并标注当前状态已持续多久
            now_t = time.monotonic()
            if not hasattr(self, "_state_enter_t"):
                self._state_enter_t = now_t
            vsig = perce.signal.state if perce is not None else "?"
            _sl = getattr(self, "_sig_last", None)
            xsig = _sl.state if _sl is not None else "-"
            seen = "/".join(sorted(perce.detections.keys())) if perce is not None else ""
            key = (out.state, str(out.note), vsig, xsig, seen)
            if not hasattr(self, "_last_log_key"):
                self._last_log_key = None
            if key != self._last_log_key:
                self._last_log_key = key
                held = now_t - self._state_enter_t
                log.info(
                    "⏱️ %s(已持续%.1fs) | 动作: %s | 速度: %.0f | 偏置: %.1f | 视觉灯: %s | 传感器灯: %s | 识别: %s",
                    out.state, held, out.note, out.speed_pwm, out.steer_bias_px,
                    vsig, xsig, seen or "-",
                )

            if not rate.wait(self._stop_evt):
                break
