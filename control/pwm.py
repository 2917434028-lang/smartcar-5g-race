"""sysfs PWM 输出（不经过单片机/串口）。

换算关系：
    duty_ns = units / range * period_ns
    舵机 50Hz/range=1000  -> 1 unit = 20 us  （72.446 * 20 = 1448.92 us）
    电调 200Hz/range=40000 -> 1 unit = 0.125 us（12000 * 0.125 = 1500 us）
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional

log = logging.getLogger("pwm")

SYSFS_PWM = "/sys/class/pwm"


class SysfsPwm:
    """单路 PWM。写入失败重试并告警，绝不静默忽略。"""

    def __init__(
        self,
        chip: int,
        channel: int,
        freq_hz: float,
        range_units: int,
        base: str = SYSFS_PWM,
        dry_run: bool = False,
        enable: bool = True,
    ) -> None:
        self.chip = int(chip)
        self.channel = int(channel)
        self.freq_hz = float(freq_hz)
        self.range_units = int(range_units)
        self.period_ns = int(round(1e9 / self.freq_hz))
        self.base = base
        self.dry_run = bool(dry_run)
        self.fault = False
        self._lock = threading.Lock()
        self._path = os.path.join(self.base, f"pwmchip{self.chip}", f"pwm{self.channel}")
        self._enabled = bool(enable)
        if not self.dry_run:
            self._setup(enable=self._enabled)

    # ----------------------------------------------------------- 初始化
    def _setup(self, enable: bool = True) -> None:
        chip_dir = os.path.join(self.base, f"pwmchip{self.chip}")
        if not os.path.isdir(chip_dir):
            log.error("PWM 控制器不存在: %s，进入降级模式", chip_dir)
            self.fault = True
            self.dry_run = True
            return
        if not os.path.isdir(self._path):
            self._write(os.path.join(chip_dir, "export"), self.channel, required=False)
            for _ in range(20):
                if os.path.isdir(self._path):
                    break
                time.sleep(0.01)
        if not os.path.isdir(self._path):
            log.error("PWM 通道导出失败: %s", self._path)
            self.fault = True
            self.dry_run = True
            return
        # 先关使能，再设周期/占空比，避免 duty > period 报 EINVAL
        self._write(os.path.join(self._path, "enable"), 0, required=False)
        self._write(os.path.join(self._path, "polarity"), "normal", required=False)
        self._write(os.path.join(self._path, "period"), self.period_ns)
        self._write(os.path.join(self._path, "duty_cycle"), self._units_to_ns(0))
        if enable:
            self._write(os.path.join(self._path, "enable"), 1)

    def enable_output(self) -> None:
        """延迟使能：两路都配置完安全值后再一起开，避免中途输出上一轮的残留占空比。"""
        with self._lock:
            if self.dry_run:
                return
            self._write(os.path.join(self._path, "enable"), 1)
            self._enabled = True

    # ----------------------------------------------------------- 底层写
    def _write(self, path: str, value, required: bool = True) -> bool:
        for attempt in range(3):
            try:
                with open(path, "w", encoding="ascii") as f:
                    f.write(str(value))
                return True
            except Exception as exc:
                if attempt == 2:
                    if required:
                        self.fault = True
                        log.error("PWM 写入失败 %s <- %s: %s", path, value, exc)
                    return False
                time.sleep(0.002)
        return False

    def _units_to_ns(self, units: float) -> int:
        units = max(0.0, min(float(self.range_units), float(units)))
        return int(round(units / self.range_units * self.period_ns))

    # ----------------------------------------------------------- 输出
    def write_units(self, units: float) -> None:
        with self._lock:
            if self.dry_run:
                return
            self._write(os.path.join(self._path, "duty_cycle"), self._units_to_ns(units))

    def write_us(self, us: float) -> None:
        self.write_units(float(us) / (self.period_ns / 1e3) * self.range_units)

    def close(self, release: bool = False) -> None:
        """默认**保持**当前占空比，不关输出。

        这一点很关键：进程退出（Ctrl+C / 崩溃 / 比赛急停）后如果 enable=0，
        电调会失去 PWM 信号，行为退化成自由滑行——看起来就是“刹车刹不住”。
        只有明确要断开输出时才传 release=True。
        """
        with self._lock:
            if not self.dry_run and release:
                self._write(os.path.join(self._path, "enable"), 0, required=False)


class PwmActuator:
    """舵机 + 电调组合，供控制线程与看门狗共同使用（内部加锁）。"""

    def __init__(self, cfg: dict, dry_run: Optional[bool] = None) -> None:
        v = cfg["vehicle"]
        self.center_us = float(v["servo_center_us"])
        self.us_per_deg = float(v["servo_us_per_deg"])
        self.center_deg = float(cfg["control"]["center_deg"])
        # 舵机机械零偏（2026-11-15 加）：车在 111° 直行时会往一边偏，这是
        # **机械/舵机中位**问题，不是视觉也不是 kp —— 闭环只能靠"长期保留一个
        # 偏差角"去抵消它（e_ss = 偏置/kp，err 恒同号），要么偏一边，要么蛇形。
        # 这里在**脉宽层**加一个固定偏置，遥控和自动驾驶同时生效，所以
        # "遥控打正开直线"就能直接标定它。
        # 符号：正值 = 往左打（和 >center_deg 同向）。
        # 标定：遥控打正、直线开 3m，往右偏就设正值，往左偏就设负值，
        #       1° ≈ 轮角 0.7° ≈ 3m 内横移 3.5cm（先给 1~2°，别一次给大）。
        self.trim_deg = float(cfg["control"].get("steer_trim_deg", 0.0) or 0.0)
        self.steer_min = float(v["steer_min_deg"])
        self.steer_max = float(v["steer_max_deg"])
        self.brake_pwm = float(v["brake_pwm"])
        self.neutral_pwm = float(v["neutral_pwm"])
        # 反转脉冲（需电调支持双向）：刹车瞬间反向驱动，缩短滑行距离
        self.brake_reverse_pwm = float(v.get("brake_reverse_pwm", 0) or 0)
        self.brake_reverse_sec = float(v.get("brake_reverse_sec", 0.15) or 0)
        # 预置"已在刹车"状态：启动后的第一次刹车直接给刹车值，不打反转脉冲。
        # 否则上电后控制线程第一次 apply(mode=2) 会被当成新的刹车动作，
        # 打出 brake_reverse_pwm 反转脉冲，静止的车会窜一下。
        self._braking = True
        self._brake_t0 = time.monotonic() - self.brake_reverse_sec
        self.motor_range = float(v["motor_range"])
        self._lock = threading.Lock()
        self._last_throttle = self.brake_pwm
        self._last_steer = self.center_deg

        dry = bool(v.get("dry_run", False)) if dry_run is None else bool(dry_run)
        # 先不使能：两路都写好安全值再一起开。
        # 否则第二路还没配置完时，PWM 控制器已经因为第一路的 enable 开始输出，
        # 电调会收到上一轮残留的占空比 —— 表现就是“有时候 --servo 会让电机动一下”。
        self.servo = SysfsPwm(
            v["pwm_chip"], v["servo_channel"], v["servo_freq"], v.get("servo_range", 1000),
            dry_run=dry, enable=False,
        )
        self.motor = SysfsPwm(
            v["pwm_chip"], v["motor_channel"], v["motor_freq"], v["motor_range"],
            dry_run=dry, enable=False,
        )
        self.servo.write_us(self.center_us)      # 舵机先摆正
        self.motor.write_units(self.neutral_pwm)  # 电调先给中位（不动，也不刹）
        self.servo.enable_output()
        self.motor.enable_output()

    # -----------------------------------------------------------
    def deg_to_us(self, deg: float) -> float:
        deg = max(self.steer_min, min(self.steer_max, float(deg)))
        return self.center_us + (deg - self.center_deg + self.trim_deg) * self.us_per_deg

    def set_steer(self, deg: float) -> None:
        with self._lock:
            deg = max(self.steer_min, min(self.steer_max, float(deg)))
            self._last_steer = deg
            self.servo.write_us(self.deg_to_us(deg))

    def set_throttle(self, units: float) -> None:
        with self._lock:
            units = max(0.0, min(self.motor_range, float(units)))
            self._last_throttle = units
            self.motor.write_units(units)

    def brake(self) -> None:
        """安全值。可被看门狗线程直接调用。"""
        with self._lock:
            self._last_throttle = self.brake_pwm
            self.motor.write_units(self.brake_pwm)

    def _apply_brake(self) -> None:
        """刹车：先给一段反转脉冲，再回到刹车值。

        反转能让电机主动制动，比单纯给刹车值停得更快；但高速反转电流极大，
        所以只持续 `brake_reverse_sec`（默认 0.15 s），之后立刻回到常规刹车值。
        `brake_reverse_pwm = 0` 时行为与以前完全一致。
        """
        now = time.monotonic()
        if not self._braking:
            self._braking = True
            self._brake_t0 = now
        if self.brake_reverse_pwm > 0 and (now - self._brake_t0) < self.brake_reverse_sec:
            self.set_throttle(self.brake_reverse_pwm)
        else:
            self.set_throttle(self.brake_pwm)

    def apply(self, steer_deg: float, throttle_units: float, mode: int) -> None:
        """mode: 0=coast 1=drive 2=brake。"""
        self.set_steer(steer_deg)
        if mode == 2:
            self._apply_brake()
        elif mode == 0:
            self._braking = False
            self.set_throttle(self.neutral_pwm)
        else:
            self._braking = False
            # 🔥 直调极速：在底层强制卡死最高 PWM 不超过 12300
            # 如果你想更慢，把 12300 改成 12250 或 12200
            MAX_PWM_LIMIT = 12300
            safe_throttle = min(throttle_units, MAX_PWM_LIMIT)
            self.set_throttle(safe_throttle)

    def close(self, release: bool = False) -> None:
        with self._lock:
            self.motor.write_units(self.brake_pwm)   # 退出时保持刹车信号
            try:
                self.servo.write_us(self.center_us)  # 舵机回中位，避免顶在一侧发热
            except Exception:
                pass
            self.servo.close(release=release)
            self.motor.close(release=release)
