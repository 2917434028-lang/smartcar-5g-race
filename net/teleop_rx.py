"""5G 遥控接收：UDP 20 Hz JSON，序号丢包统计，AUTO 后强制丢弃。"""

from __future__ import annotations

import json
import logging
import socket
import time

from common import MODE_AUTO, Cmd, Heartbeat, LatestSlot, StoppableThread

log = logging.getLogger("teleop")


class TeleopLink(StoppableThread):
    def __init__(self, cfg: dict, cmd_slot: LatestSlot, modes, heartbeat: Heartbeat, on_error=None) -> None:
        super().__init__("teleop", on_error)
        n = cfg["network"]
        self.port = int(n["teleop_port"])
        self.hb_timeout = float(n["heartbeat_timeout_sec"])
        self.cmd_slot = cmd_slot
        self.modes = modes
        self.hb = heartbeat
        self.sock: "socket.socket | None" = None
        self.last_seq = -1
        self.rx = 0
        self.lost = 0
        self.dropped_auto = 0
        self._last_drop_log = 0.0
        self._last_latency_log = 0.0

    # ---------------------------------------------------------------
    def _bind(self) -> bool:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("0.0.0.0", self.port))
            s.settimeout(0.05)
            self.sock = s
            log.info("遥控端口已监听 UDP %d", self.port)
            return True
        except Exception as exc:
            log.error("遥控端口绑定失败 %d: %s", self.port, exc)
            return False

    def run_loop(self) -> None:
        if not self._bind():
            return
        while not self.stopped:
            try:
                data, _ = self.sock.recvfrom(2048)
            except socket.timeout:
                continue
            except Exception as exc:
                if self.stopped:
                    break
                log.warning("遥控收包异常: %s", exc)
                continue
            self._handle_packet(data)
        if self.sock is not None:
            self.sock.close()

    # ---------------------------------------------------------------
    def _handle_packet(self, data: bytes) -> None:
        try:
            pkt = json.loads(data.decode("utf-8", "ignore"))
        except Exception:
            return
        if not isinstance(pkt, dict):
            return

        now = time.monotonic()
        self.rx += 1
        self.hb.beat("teleop", now)

        seq = int(pkt.get("seq", -1))
        if self.last_seq >= 0 and seq >= 0 and seq > self.last_seq + 1:
            self.lost += seq - self.last_seq - 1
        if seq >= 0:
            self.last_seq = seq

        cmd = str(pkt.get("cmd", "")).lower()
        if cmd in ("auto", "enable"):
            if self.modes.request_auto():
                log.warning("操作手切入 AUTO（遥控指令从此丢弃）")
                self.cmd_slot.publish(Cmd(mode=2, seq=seq), now)
            return
        if cmd == "reset":
            if self.modes.request_reset():
                log.warning("RESET -> REMOTE")
                self.cmd_slot.publish(Cmd(mode=2, seq=seq), now)
            return
        if cmd in ("estop", "stop"):
            self.modes.estop()
            log.error("收到急停 ESTOP")
            self.cmd_slot.publish(Cmd(mode=2, seq=seq), now)
            return

        mode = self.modes.mode
        if mode != "REMOTE":
            self.dropped_auto += 1
            if mode == MODE_AUTO and (now - self._last_drop_log) > 1.0:
                self._last_drop_log = now
                log.warning("AUTO 阶段收到遥控指令，已丢弃（累计 %d 条）", self.dropped_auto)
            return

        try:
            steer = float(pkt.get("steer", 111.0))
            throttle = float(pkt.get("throttle", 5600.0))
            drv_mode = int(pkt.get("mode", 2))
        except (TypeError, ValueError):
            return

        steer = max(86.0, min(130.0, steer))
        throttle = max(0.0, min(40000.0, throttle))
        drv_mode = drv_mode if drv_mode in (0, 1, 2) else 2
        self.cmd_slot.publish(Cmd(steering_deg=steer, throttle_pwm=throttle, mode=drv_mode, seq=seq), now)

        t_send = pkt.get("t")
        if isinstance(t_send, (int, float)) and (now - self._last_latency_log) > 5.0:
            self._last_latency_log = now
            latency = time.time() - float(t_send)
            log.info("遥控单向延迟估计 %.0f ms（含两端时钟差）", latency * 1000.0)
