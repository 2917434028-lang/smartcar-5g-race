"""PD 控制单元测试：限幅、斜率、方向、单调性。"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from control.pd import PDController  # noqa: E402

DT = 0.02


def make() -> PDController:
    return PDController(kp=0.14, kd=0.10, center_deg=111.0, error_limit_px=260.0, steer_rate_deg_s=240.0)


def test_positive_error_turns_left():
    pd = make()
    out = 0.0
    for _ in range(50):
        out = pd.update(260.0, DT)
    assert out > 111.0


def test_negative_error_turns_right():
    pd = make()
    out = 0.0
    for _ in range(50):
        out = pd.update(-260.0, DT)
    assert out < 111.0


def test_output_clamped():
    pd = make()
    for _ in range(200):
        hi = pd.update(1e6, DT)
        lo = pd.update(-1e6, DT)
    assert 86.0 <= hi <= 130.0
    assert 86.0 <= lo <= 130.0


def test_error_limit_applied():
    a = make()
    b = make()
    for _ in range(100):
        va = a.update(260.0, DT)
        vb = b.update(9999.0, DT)
    assert va == pytest.approx(vb, abs=1e-6)


def test_slew_rate_limit():
    pd = make()
    prev = pd.steer_deg
    for _ in range(100):
        cur = pd.update(260.0, DT)
        assert abs(cur - prev) <= 240.0 * DT + 1e-6
        prev = cur


def test_monotonic_ramp():
    pd = make()
    seq = [pd.update(120.0, DT) for _ in range(30)]
    assert all(b >= a - 1e-9 for a, b in zip(seq, seq[1:]))


def test_returns_to_center_when_error_zero():
    pd = make()
    for _ in range(60):
        pd.update(200.0, DT)
    for _ in range(120):
        out = pd.update(0.0, DT)
    assert out == pytest.approx(111.0, abs=0.5)


def test_hold_respects_slew():
    pd = make()
    prev = pd.steer_deg
    for _ in range(40):
        cur = pd.hold(130.0, DT)
        assert abs(cur - prev) <= 240.0 * DT + 1e-6
        prev = cur
    assert cur == pytest.approx(130.0, abs=0.1)
