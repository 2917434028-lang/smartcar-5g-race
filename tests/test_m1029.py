"""m1029 控制路径的单元测试（2026-11-19 用户方案）。

覆盖四件事，每件都对应一个现场故障：
  1. 纯 PD 与 1029 原版逐行等价（D 项不除 dt、不滤波、不限幅、无积分）
  2. 45px 跳变保护：+70 -> -80 这种单帧突跳不直接喂给 PD
  3. 3 帧中值滤波：单个野值不污染输出（平均值会）
  4. m1029_gate_error 的状态机：跳变后 last_valid 不被污染
"""

from __future__ import annotations

from collections import deque

import pytest

from control.loop import _median_of, m1029_gate_error
from control.pd import PDController


# --------------------------------------------------------------- 纯 PD
def test_pure_pd_matches_1029_formula():
    """1029: raw = center + kp*e + kd*(e - last_e)，D 项不除 dt。"""
    pd = PDController(kp=0.14, kd=0.10, center_deg=111.0,
                      error_limit_px=260.0, steer_rate_deg_s=9999.0,
                      steer_min_deg=86.0, steer_max_deg=130.0,
                      pure_pd=True)
    e0, e1 = 40.0, 60.0
    # 第一帧：last_error=0
    want0 = 111.0 + 0.14 * e0 + 0.10 * (e0 - 0.0)
    assert pd.update(e0, 0.02) == pytest.approx(want0)
    # 第二帧：D 项只与相邻帧差有关，与 dt 无关
    want1 = 111.0 + 0.14 * e1 + 0.10 * (e1 - e0)
    assert pd.update(e1, 0.02) == pytest.approx(want1)


def test_pure_pd_d_term_independent_of_dt():
    """同一 err 序列、不同 dt，最终舵角必须相同。

    1029 的 D 项是 kd*(e-last_e)（每帧变化量），不含 dt；
    若误写成 kd*(e-last_e)/dt，两路会差出几度。
    """
    a = PDController(kp=0.14, kd=0.10, steer_rate_deg_s=1e6, pure_pd=True)
    b = PDController(kp=0.14, kd=0.10, steer_rate_deg_s=1e6, pure_pd=True)
    for e in (10.0, 30.0, 25.0):
        a.update(e, 0.02)
        b.update(e, 0.05)
    assert a.steer_deg == pytest.approx(b.steer_deg)


def test_pure_pd_has_no_integral():
    """纯 PD 模式下反复同号误差不应产生积分项累积。"""
    pd = PDController(ki=0.5, pure_pd=True, steer_rate_deg_s=9999.0)
    for _ in range(100):
        pd.update(10.0, 0.02)
    assert pd._i == 0.0
    assert pd.steer_deg == pytest.approx(111.0 + 0.14 * 10.0)


def test_pure_pd_respects_error_limit():
    """error_limit_px=260 时，err=400 被钳到 260，不会把舵打到机械限位外。"""
    pd = PDController(kp=0.14, kd=0.10, error_limit_px=260.0,
                      steer_rate_deg_s=9999.0, steer_max_deg=130.0, pure_pd=True)
    for _ in range(50):
        out = pd.update(400.0, 0.02)
    assert out == pytest.approx(130.0)


# --------------------------------------------------------------- 跳变保护
def test_jump_guard_rejects_single_frame_flip():
    """+70 -> -80 的单帧翻转必须被挡（现场最常见的误检形态）。"""
    hist = deque(maxlen=3)
    used, last, cnt, jumped = m1029_gate_error(70.0, 0.0, 0, hist, 45.0)
    assert (used, last, cnt, jumped) == (70.0, 70.0, 1, False)
    used, last, cnt, jumped = m1029_gate_error(-80.0, last, cnt, hist, 45.0)
    assert jumped is True
    assert last == 70.0, "跳变帧不能污染 last_valid"
    assert used == 70.0


def test_jump_guard_allows_gradual_change():
    """每帧 30px 的连续变化是真实横移，必须放行。"""
    hist = deque(maxlen=3)
    last, cnt = 0.0, 0
    for e in (30.0, 60.0, 90.0):
        used, last, cnt, jumped = m1029_gate_error(e, last, cnt, hist, 45.0)
        assert jumped is False
    assert last == 90.0


# --------------------------------------------------------------- 中值
def test_median_window_suppresses_outlier():
    """中值窗口 3：一个野值不该把输出拽走（平均值会）。"""
    hist = deque(maxlen=3)
    for e in (10.0, 12.0):
        m1029_gate_error(e, 0.0, 1, hist, 1000.0)
    used, *_ = m1029_gate_error(11.0, 0.0, 1, hist, 1000.0)
    assert used == pytest.approx(11.0)


def test_median_of_even_and_odd():
    assert _median_of([3.0, 1.0, 2.0]) == 2.0
    assert _median_of([4.0, 1.0, 3.0, 2.0]) == 2.5
    assert _median_of([]) == 0.0


def test_gate_output_is_median_not_mean():
    """野值经过中值后不应出现"半个野值"（平均的典型症状）。"""
    hist = deque(maxlen=3)
    used, last, cnt, _ = m1029_gate_error(0.0, 0.0, 0, hist, 200.0)
    m1029_gate_error(10.0, last, cnt, hist, 200.0)
    used, *_ = m1029_gate_error(12.0, last, cnt, hist, 200.0)
    # 三个值 0/10/12 -> 中值 10；平均是 7.33
    assert used == pytest.approx(10.0)


# ------------------------------------------------- 恢复循迹时 D 项踢舵（2026-11-19 用户指出）
def test_hold_then_update_kicks_without_seed():
    """对照：hold() 之后不播种，第一帧会多出 kd*err 的假微分。"""
    pd = PDController(kp=0.14, kd=0.10, steer_rate_deg_s=1e6, pure_pd=True)
    pd.hold(111.0, 0.02)          # 模拟起步回中 / 丢线保持
    out = pd.update(50.0, 0.02)
    # 纯 P 应是 111 + 7 = 118；实际多了 0.10*50 = 5°
    assert out == pytest.approx(111.0 + 0.14 * 50.0 + 0.10 * 50.0)


def test_seed_error_removes_first_frame_kick():
    """播种后第一帧退化成纯 P，不该有那 5° 踢舵。"""
    pd = PDController(kp=0.14, kd=0.10, steer_rate_deg_s=1e6, pure_pd=True)
    pd.hold(111.0, 0.02)
    pd.seed_error(50.0)
    out = pd.update(50.0, 0.02)
    assert out == pytest.approx(111.0 + 0.14 * 50.0)


def test_seed_error_only_affects_first_frame():
    """第二帧起 D 项必须恢复，否则等于把 D 关了。"""
    pd = PDController(kp=0.14, kd=0.10, steer_rate_deg_s=1e6, pure_pd=True)
    pd.seed_error(50.0)
    pd.update(50.0, 0.02)
    out = pd.update(70.0, 0.02)   # 误差真的涨了 20px，D 该项贡献 2°
    assert out == pytest.approx(111.0 + 0.14 * 70.0 + 0.10 * 20.0)


# ------------------------------------------------- 停车重置后的跳变保护
def test_gate_after_reset_accepts_large_error():
    """停车重置后 valid_cnt=0：首帧即使 |err|=120 也不能被判成跳变。

    这是用户 2026-11-19 担心的场景。m1029_gate_error 的前置条件是
    valid_cnt > 0，重置时清零即可，不需要额外逻辑。
    """
    hist = deque(maxlen=3)
    used, last, cnt, jumped = m1029_gate_error(120.0, 0.0, 0, hist, 45.0)
    assert jumped is False
    assert used == pytest.approx(120.0)
    assert last == pytest.approx(120.0)
    assert cnt == 1
