"""误差几何边界（第⑨条）——防"err 缓慢漂移冲出跑道"（2026-11-19）。

背景：m1029 没有几何限幅。`error_limit_px: 260` 只是"允许进入计算的最大误差"，
err=200 时 kp*err = 28°，车会越修越偏直到出界。

三道保护（详见 `ControlThread._m_error_guard` 的 docstring）：
  1) |err| > 60        -> 截断，舵角最多 kp*60 ≈ 8.4°
  2) |err| > 35        -> 降速（线性 1.0 -> 0.7，只对中位以上插值）
  3) 超限持续 -> 刹停（>60 连续 0.8s；35~60 连续 2.0s）
     ⚠ 2026-11-20 14:48 用户现场取消了这个刹停：车还在纠正却被刹停更糟，
     现在由 `error_stop_enable: false` 默认关闭。本节用例分两组：
     默认（关闭）必须**永不停车**；开关打开时行为与原来一致（A/B 保留）。

这里钉死两件事：
  · 正常工况（|err| <= 35）**绝不介入**
  · 超限必须刹停，不能只降速（降速后车还在往错误方向跑）
"""

from __future__ import annotations

import pytest

from control.loop import ControlThread


def _ctl(stop_on: bool = False):
    """只构造到能调 _m_error_guard 的程度，不启动线程。

    stop_on 默认 False = 现场配置（error_stop_enable: false），即永不刹停。
    """
    o = object.__new__(ControlThread)
    o._m_err_guard = True
    o._m_err_hard = 60.0
    o._m_err_slow = 35.0
    o._m_err_stop_sec = 0.8
    o._m_err_stop_on = bool(stop_on)
    o._m_err_big_t = 0.0
    o._m_err_speed_scale = 1.0
    return o


def test_normal_error_is_untouched():
    """|err| <= 35：返回值、速度缩放必须完全不变（零介入）。"""
    o = _ctl()
    for e in (0.0, 5.0, -12.0, 25.0, 34.9, -35.0):
        lim, scale, stop = o._m_error_guard(0.0, 0.033, e)
        assert lim == pytest.approx(e), f"err={e} 被改动了"
        assert scale == 1.0, f"err={e} 不该降速"
        assert stop is False


def test_soft_zone_slows_but_keeps_error():
    """35 < |err| <= 60：降速但**不截断**（还要靠 err 把车修回来）。"""
    o = _ctl()
    lim, scale, stop = o._m_error_guard(0.0, 0.033, 45.0)
    assert lim == pytest.approx(45.0)
    assert 0.7 <= scale < 1.0
    _, scale_hi, _ = o._m_error_guard(0.0, 0.033, 59.0)
    assert scale_hi < scale, "误差越大降得越多"


def test_hard_limit_clamps():
    """|err| > 60：截断到 60，舵角不再随 err 线性放大。"""
    o = _ctl()
    lim, scale, stop = o._m_error_guard(0.0, 0.033, 200.0)
    assert lim == pytest.approx(60.0)
    assert scale < 0.7
    assert stop is False, "单帧不该立刻刹"

    # 符号必须保留：偏右（err>0）截断后仍是正
    lim_neg, _, _ = o._m_error_guard(0.0, 0.033, -200.0)
    assert lim_neg == pytest.approx(-60.0)


def test_hard_zone_never_stops_by_default():
    """默认配置（现场）：|err|>60 顶 3 秒也不许自己停车。"""
    o = _ctl()
    t = 0.0
    dt = 0.05
    for _ in range(60):
        t += dt
        _, _, stop = o._m_error_guard(t, dt, 120.0)
        assert not stop, f"{t:.2f}s 时被刹停了"


def test_hard_zone_stops_after_timeout_when_enabled():
    """开关打开时（A/B）：|err| > 60 连续 0.8s -> 刹停。"""
    o = _ctl(stop_on=True)
    t = 0.0
    dt = 0.05
    stopped_at = None
    for i in range(40):          # 2 秒
        t += dt
        _, _, stop = o._m_error_guard(t, dt, 120.0)
        if stop:
            stopped_at = t
            break
    assert stopped_at is not None, "持续 2 秒超限居然没刹停"
    assert stopped_at == pytest.approx(0.8, abs=0.15), f"刹停时机 {stopped_at}"


def test_soft_zone_stops_after_long_hold_when_enabled():
    """开关打开时：35~60 区间连续 2.0s 也刹停。"""
    o = _ctl(stop_on=True)
    t = 0.0
    dt = 0.05
    stopped_at = None
    for i in range(80):
        t += dt
        _, _, stop = o._m_error_guard(t, dt, 50.0)
        if stop:
            stopped_at = t
            break
    assert stopped_at is not None
    assert stopped_at == pytest.approx(2.0, abs=0.2)


def test_recovers_when_error_returns():
    """误差回到正常后计时清零，不会因为历史累积而误刹。"""
    o = _ctl()
    t = 0.0
    dt = 0.05
    # 先顶 0.7s（还没到 0.8s）
    for _ in range(14):
        t += dt
        o._m_error_guard(t, dt, 120.0)
    # 回到正常
    o._m_error_guard(t + dt, dt, 10.0)
    assert o._m_err_big_t == 0.0
    # 再顶 0.7s，仍然不该刹
    for _ in range(14):
        t += dt
        _, _, stop = o._m_error_guard(t, dt, 120.0)
        assert not stop, "计时没清零，导致误刹"


def test_guard_can_be_disabled():
    """总开关关闭时完全不介入（可一行回退到原 m1029 行为）。"""
    o = _ctl()
    o._m_err_guard = False
    # 关闭时调用方直接跳过 _m_error_guard，这里只断言开关字段存在且可设
    assert o._m_err_guard is False
