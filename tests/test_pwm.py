"""PWM / 执行器单元测试：占空比换算、限幅、刹车语义（全部 dry-run，不碰 sysfs）。"""

from __future__ import annotations

import os
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from control.pwm import PwmActuator, SysfsPwm  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))


class FakePwm:
    def __init__(self) -> None:
        self.units = []
        self.us = []
        self.closed = False

    def write_units(self, units: float) -> None:
        self.units.append(float(units))

    def write_us(self, us: float) -> None:
        self.us.append(float(us))

    def close(self) -> None:
        self.closed = True


def test_servo_period_and_range():
    servo = SysfsPwm(0, 0, 50, 1000, dry_run=True)
    assert servo.period_ns == 20_000_000
    # 1500 us -> 75/1000 -> 1.5 ms
    assert servo._units_to_ns(75) == 1_500_000


def test_motor_period_and_range():
    motor = SysfsPwm(0, 1, 200, 40000, dry_run=True)
    assert motor.period_ns == 5_000_000
    # 12000 / 40000 * 5 ms = 1.5 ms = 1500 us
    assert motor._units_to_ns(12000) == 1_500_000
    # 刹车 5600 -> 700 us
    assert motor._units_to_ns(5600) == 700_000


def test_units_clamped_to_range():
    motor = SysfsPwm(0, 1, 200, 40000, dry_run=True)
    assert motor._units_to_ns(-100) == 0
    assert motor._units_to_ns(999999) == motor.period_ns


def test_actuator_angle_to_pulse():
    act = PwmActuator(CFG, dry_run=True)
    assert act.deg_to_us(111.0) == pytest.approx(1448.92, abs=0.01)
    assert act.deg_to_us(130.0) == pytest.approx(1448.92 + 19 * 11.1, abs=0.01)
    # 限幅：超出机械范围按边界夹住
    assert act.deg_to_us(200.0) == pytest.approx(act.deg_to_us(130.0))
    assert act.deg_to_us(10.0) == pytest.approx(act.deg_to_us(86.0))


def test_apply_mode_semantics():
    act = PwmActuator(CFG, dry_run=True)
    servo, motor = FakePwm(), FakePwm()
    act.servo, act.motor = servo, motor

    act.apply(120.0, 13200, 1)
    assert servo.us[-1] == pytest.approx(act.deg_to_us(120.0))
    assert motor.units[-1] == pytest.approx(13200)

    act.apply(111.0, 13200, 2)  # brake 覆盖油门
    assert motor.units[-1] == pytest.approx(CFG["vehicle"]["brake_pwm"])

    act.apply(111.0, 13200, 0)  # coast -> 中位
    assert motor.units[-1] == pytest.approx(CFG["vehicle"]["neutral_pwm"])


def test_brake_is_idempotent_and_safe():
    act = PwmActuator(CFG, dry_run=True)
    motor = FakePwm()
    act.motor = motor
    for _ in range(3):
        act.brake()
    assert motor.units == [CFG["vehicle"]["brake_pwm"]] * 3


def test_close_disables_outputs():
    act = PwmActuator(CFG, dry_run=True)
    servo, motor = FakePwm(), FakePwm()
    act.servo, act.motor = servo, motor
    act.close()
    assert motor.units[-1] == CFG["vehicle"]["brake_pwm"]
    assert servo.closed and motor.closed


def test_missing_sysfs_degrades_instead_of_crashing():
    """桌面上没有 /sys/class/pwm 时必须降级为 dry-run，而不是抛异常。"""
    act = PwmActuator(CFG, dry_run=False)
    assert act.motor.dry_run is True
    assert act.motor.fault is True
    act.apply(111.0, 12000, 1)  # 不抛异常
