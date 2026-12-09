"""维特智能 WitMotion IMU + GPS（同一路串口，/dev/ttyUSB0 @ 9600）。"""

from __future__ import annotations

import logging
import struct
import time
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple
from collections import deque
from common import StoppableThread

log = logging.getLogger("imu")

FRAME_LEN = 11
HEADER = 0x55

@dataclass
class ImuState:
    stamp: float = 0.0
    ok: bool = False
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    acc: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    gyro: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    lon: float = 0.0
    lat: float = 0.0
    alt_m: float = 0.0
    speed_mps: float = 0.0
    heading: float = 0.0
    fix: bool = False
    hz: float = 0.0
    frames: int = 0
    bad_frames: int = 0
    last_rx: float = 0.0
    
    @property
    def yaw_rate(self) -> float:
        return float(self.gyro[2])

    @property
    def stationary(self) -> bool:
        ax, ay, az = self.acc
        g = (ax * ax + ay * ay + az * az) ** 0.5
        wx, wy, wz = self.gyro
        return abs(g - 1.0) < 0.08 and abs(wx) < 3.0 and abs(wy) < 3.0 and abs(wz) < 3.0


def checksum_ok(frame: bytes) -> bool:
    return len(frame) == FRAME_LEN and (sum(frame[:10]) & 0xFF) == frame[10]


def decode_frame(frame: bytes) -> Optional[Tuple[int, tuple]]:
    if len(frame) != FRAME_LEN or frame[0] != HEADER or not checksum_ok(frame):
        return None
    flag = frame[1]
    try:
        if flag == 0x51:
            ax, ay, az = struct.unpack("<hhh", frame[2:8])
            return flag, tuple(v / 32768.0 * 16.0 for v in (ax, ay, az))
        if flag == 0x52:
            wx, wy, wz = struct.unpack("<hhh", frame[2:8])
            return flag, tuple(v / 32768.0 * 2000.0 for v in (wx, wy, wz))
        if flag == 0x53:
            roll, pitch, yaw = struct.unpack("<hhh", frame[2:8])
            return flag, tuple(v / 32768.0 * 180.0 for v in (roll, pitch, yaw))
        if flag == 0x57:
            lon, lat = struct.unpack("<ii", frame[2:10])
            return flag, (lon / 1e7, lat / 1e7)
        if flag == 0x58:
            speed, heading, height = struct.unpack("<hhh", frame[2:8])
            return flag, (speed / 100.0, heading / 100.0, height / 100.0)
    except struct.error:
        return None
    return None


class FrameParser:
    """字节流 -> ImuState。优化后的帧同步逻辑，不再将普通垃圾数据算作坏帧。"""

    def __init__(self, gps_enable: bool = True) -> None:
        self.buf: Deque[int] = deque()
        self.state = ImuState()
        self.bad = 0
        self.gps_enable = gps_enable

    def feed(self, data: bytes) -> List[Tuple[int, tuple]]:
        self.buf.extend(data)
        out: List[Tuple[int, tuple]] = []
        
        while len(self.buf) >= FRAME_LEN:
            # 1. 寻找帧头，跳过前面所有非 0x55 的垃圾数据，且不计入坏帧
            if self.buf[0] != HEADER:
                while self.buf and self.buf[0] != HEADER:
                    self.buf.popleft()
                continue

            # 2. 如果遇到 0x55，但数据不够 11 字节，等待下次读取
            if len(self.buf) < FRAME_LEN:
                break

            frame = bytes(list(self.buf)[:FRAME_LEN])
            got = decode_frame(frame)
            if got is None:
                # 3. 校验失败！这才是真正的坏帧
                self.bad += 1
                self.buf.popleft()
                continue

            # 4. 成功解析出一个有效帧，移除这 11 个字节
            for _ in range(FRAME_LEN):
                self.buf.popleft()
            out.append(got)
            
        return out

    def apply(self, got: List[Tuple[int, tuple]]) -> ImuState:
        st = self.state
        for flag, val in got:
            if flag == 0x51:
                st.acc = val
            elif flag == 0x52:
                st.gyro = val
            elif flag == 0x53:
                st.roll, st.pitch, st.yaw = val
            elif flag == 0x57 and self.gps_enable:
                st.lon, st.lat = val
                st.fix = abs(st.lon) > 1e-6 or abs(st.lat) > 1e-6
            elif flag == 0x58 and self.gps_enable:
                st.speed_mps, st.heading, st.alt_m = val
        if got:
            st.frames += len(got)
            st.bad_frames = self.bad
            st.last_rx = time.monotonic()
        return st


class ImuReader(StoppableThread):
    def __init__(self, cfg: dict, slot, on_error=None, serial_factory=None) -> None:
        super().__init__("imu", on_error)
        s = cfg.get("sensor", {}) or {}
        imu = s.get("imu", {}) or {}
        self.enable = bool(imu.get("enable", True))
        self.port = str(imu.get("port", "/dev/ttyUSB0"))
        self.baud = int(imu.get("baud", 9600))
        self.retry_sec = float(imu.get("retry_sec", 2.0))
        self.slot = slot
        gp = s.get("gps", {}) or {}
        self.gps_enable = bool(gp.get("enable", True))
        self.parser = FrameParser(gps_enable=self.gps_enable)
        self._serial_factory = serial_factory
        self._ser = None
        self._hz_t = time.monotonic()
        self._hz_n = 0
        self._hz = 0.0
        self.log_every = float(imu.get("log_every_sec", 10.0))
        self._last_log = 0.0
        self.last_state = ImuState()

    def _open(self):
        if self._serial_factory is not None:
            try:
                return self._serial_factory(self.port, self.baud)
            except Exception as exc:
                log.warning("IMU 串口打不开 %s: %s（%.1fs 后重试）", self.port, exc, self.retry_sec)
                return None
        try:
            import serial  # type: ignore
        except Exception:
            log.error("没有 pyserial（sudo apt install python3-serial），IMU 关闭")
            self.enable = False
            return None
        try:
            ser = serial.Serial(self.port, self.baud, timeout=0.1)
            ser.reset_input_buffer()
            log.info("IMU 已连接 %s @ %d", self.port, self.baud)
            return ser
        except Exception as exc:
            log.warning("IMU 串口打不开 %s: %s（%.1fs 后重试）", self.port, exc, self.retry_sec)
            return None

    def _publish(self, st: ImuState) -> None:
        st.ok = (time.monotonic() - st.last_rx) < 0.5
        st.hz = self._hz
        self.last_state = st
        if self.slot is not None:
            self.slot.publish(st, st.last_rx)

    def _tick_hz(self, now: float, n_frames: int) -> None:
        self._hz_n += n_frames
        dt = now - self._hz_t
        if dt >= 1.0:
            self._hz = self._hz_n / dt
            self._hz_t, self._hz_n = now, 0

    def run_loop(self) -> None:
        try:
            self._loop()
        except Exception as exc:
            log.exception("IMU 线程异常退出（不影响主链路）: %s", exc)

    def _loop(self) -> None:
        while not self.stopped:
            if not self.enable:
                self._publish(self.parser.state)
                time.sleep(0.5)
                continue
            if self._ser is None:
                self._ser = self._open()
                if self._ser is None:
                    self._publish(self.parser.state)
                    self._stop_evt.wait(self.retry_sec)
                    continue
                self._hz_t = time.monotonic()
                self._hz_n = 0
            try:
                # 优化：如果 in_waiting 为 0，读 1 个字节，防止死等；如果不为 0，全读出来
                wait_bytes = getattr(self._ser, "in_waiting", 0)
                data = self._ser.read(max(1, wait_bytes or 1))
            except Exception as exc:
                log.warning("IMU 读取失败: %s，重连", exc)
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
                continue
            if not data:
                self._publish(self.parser.state)
                continue
            
            got = self.parser.feed(data)
            st = self.parser.apply(got)
            now = time.monotonic()
            self._tick_hz(now, len(got))
            self._publish(st)

            if self.log_every > 0 and now - self._last_log >= self.log_every:
                self._last_log = now
                log.info(
                    "IMU yaw=%.1f° roll=%.1f° pitch=%.1f° gyro_z=%.1f°/s %.0fHz 坏帧=%d GPS=%s",
                    st.yaw, st.roll, st.pitch, st.gyro[2], st.hz, st.bad_frames,
                    "有" if st.fix else "无",
                )

    def close(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
