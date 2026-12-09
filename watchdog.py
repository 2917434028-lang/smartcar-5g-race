"""看门狗线程：50 Hz 检查心跳，超时直接写刹车（绕过控制线程）。"""

from __future__ import annotations

import logging
import time

from common import MODE_REMOTE, Heartbeat, Rate, StoppableThread

log = logging.getLogger("watchdog")


class WatchdogThread(StoppableThread):
    def __init__(self, cfg: dict, actuator, heartbeat: Heartbeat, modes, on_error=None) -> None:
        super().__init__("watchdog", on_error)
        self.actuator = actuator
        self.hb = heartbeat
        self.modes = modes
        self.control_timeout = float(cfg["vehicle"]["cmd_timeout_sec"])
        self.perception_timeout = float(cfg["mission"]["perception_timeout_sec"])
        self.teleop_timeout = float(cfg["network"]["heartbeat_timeout_sec"])
        self.degraded = False
        self._last_log = {}

    # ---------------------------------------------------------------
    def _throttled_log(self, key: str, msg: str, period: float = 1.0) -> None:
        now = time.monotonic()
        if now - self._last_log.get(key, 0.0) >= period:
            self._last_log[key] = now
            log.warning(msg)

    def run_loop(self) -> None:
        rate = Rate(50)
        while not self.stopped:
            self.hb.beat("watchdog")

            if self.hb.age("control") > self.control_timeout:
                self.actuator.brake()
                self._throttled_log("control", "控制线程心跳超时，强制刹车")

            if self.hb.age("mission") > self.control_timeout + 0.1:
                self.actuator.brake()
                self._throttled_log("mission", "任务线程心跳超时，强制刹车")

            cam_age = self.hb.age("camera")
            vis_age = self.hb.age("vision")
            degrade = cam_age > self.perception_timeout or vis_age > self.perception_timeout
            if degrade != self.degraded:
                self.degraded = degrade
                if degrade:
                    log.warning("感知降级：camera=%.2fs vision=%.2fs", cam_age, vis_age)
                else:
                    log.info("感知恢复")

            if self.modes.mode == MODE_REMOTE and self.hb.age("teleop") > self.teleop_timeout:
                self.actuator.brake()
                self._throttled_log("teleop", "REMOTE 下遥控心跳超时，保持刹车", 5.0)

            if not rate.wait(self._stop_evt):
                break
