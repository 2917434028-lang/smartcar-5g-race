"""过红灯起步后收紧限幅（2026-11-19 用户要求）。

口径（用户原话 + AskUserQuestion 确认）：
  · **过了红绿灯起步 3 秒后，err 一直限 15px**（不是只在 3s 内限）
  · 只在"过红绿灯重新起步"之后生效，第一次发车不受影响
  · 主动横移量（避障/泊车）照旧加在窗口上，不能被卡死

对应实现：control.loop.post_signal_clamp（纯函数）
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from control.loop import post_signal_clamp


def test_no_signal_launch_keeps_base():
    """没停过红灯（t0<0）：无论多久都保持基础上限 25。"""
    assert post_signal_clamp(25.0, now=100.0, t0=-1.0, delay=3.0, strict_px=15.0) == 25.0
    assert post_signal_clamp(25.0, now=999.0, t0=-1.0, delay=3.0, strict_px=15.0) == 25.0


def test_first_three_seconds_keep_base():
    """起步 3s 内还是 25（用户要的是 3s 之后才收紧）。"""
    assert post_signal_clamp(25.0, now=10.0, t0=10.0, delay=3.0, strict_px=15.0) == 25.0
    assert post_signal_clamp(25.0, now=12.9, t0=10.0, delay=3.0, strict_px=15.0) == 25.0


def test_after_three_seconds_strict_15_forever():
    """3s 之后一直 15 —— 不是窗口，是永久收紧。"""
    assert post_signal_clamp(25.0, now=13.0, t0=10.0, delay=3.0, strict_px=15.0) == 15.0
    assert post_signal_clamp(25.0, now=60.0, t0=10.0, delay=3.0, strict_px=15.0) == 15.0
    assert post_signal_clamp(25.0, now=600.0, t0=10.0, delay=3.0, strict_px=15.0) == 15.0


def test_active_bias_keeps_window_shifted():
    """避障/泊车要横移 55px 时，窗口 = 15 + 55，不能被 15 卡死。"""
    assert post_signal_clamp(80.0, now=60.0, t0=10.0, delay=3.0,
                             strict_px=15.0, extra_abs=55.0) == 70.0


def test_clamp_disabled_or_strict_zero_is_noop():
    """限幅关闭（<=0）或 strict 设 0/>=base 时不改变行为。"""
    assert post_signal_clamp(0.0, now=60.0, t0=10.0, delay=3.0, strict_px=15.0) == 0.0
    assert post_signal_clamp(25.0, now=60.0, t0=10.0, delay=3.0, strict_px=0.0) == 25.0
    assert post_signal_clamp(25.0, now=60.0, t0=10.0, delay=3.0, strict_px=30.0) == 25.0


def test_launch_guard_window():
    """起步豁免窗口：任一启动时刻在 guard_sec 内都算"刚起步"。"""
    from control.loop import launch_guard_active

    # 首次发车 t=10，离开人行道 t=50
    starts = (10.0, 50.0)
    assert launch_guard_active(11.0, starts, 3.0) is True     # 发车 1s
    assert launch_guard_active(51.5, starts, 3.0) is True     # 人行道起步 1.5s
    assert launch_guard_active(53.5, starts, 3.0) is False    # 超过 3s 恢复回正
    assert launch_guard_active(20.0, starts, 3.0) is False    # 中途巡航


def test_launch_guard_disabled_and_unset():
    from control.loop import launch_guard_active
    assert launch_guard_active(11.0, (10.0,), 0.0) is False   # 0 = 关闭
    assert launch_guard_active(11.0, (-1.0, None), 3.0) is False  # 没有启动记录
