# -*- coding: utf-8 -*-
"""误差保护的两个回归（2026-11-20 14:48 现场事故）。

run_20261120_144800 崩在：

    ERROR  【1029】误差持续超限 2.0s（|err|>35）-> 刹停等接管
    UnboundLocalError: cannot access local variable 'state_name'
        control/loop.py:738  in _drive_auto_m1029

两个独立问题：
  1) `state_name` 定义在函数中段，而 SAFE_STOP 锁存分支在它之前就要用 ——
     只要误差锁存一触发，control 线程直接退出（车失去控制）。
  2) 用户现场要求取消"误差持续超限 -> 刹停等接管"：车明明还在纠正，
     被刹停比继续纠更糟。现在只剩截断 + 降速。
"""
import ast
import inspect
import textwrap
from types import SimpleNamespace

from control.loop import ControlThread


def test_state_name_is_defined_before_any_use():
    """_drive_auto_m1029 里 state_name 必须先赋值后使用（AST 静态检查）。

    这就是 14:48 崩溃的直接原因：日志能复现，但不是每场都触发
    （只有 err 锁存那条路径会走到），所以只能用静态检查兜住。
    """
    src = textwrap.dedent(inspect.getsource(ControlThread._drive_auto_m1029))
    tree = ast.parse(src)
    stores, loads = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "state_name":
            (stores if isinstance(node.ctx, ast.Store) else loads).append(node.lineno)
    assert stores, "函数里应该给 state_name 赋值"
    assert loads, "函数里应该用到 state_name"
    assert min(stores) < min(loads), (
        f"state_name 第一次使用在第 {min(loads)} 行，但第一次赋值在第 {min(stores)} 行")


def _guard(stop_on: bool, err: float, frames: int = 120, dt: float = 1 / 30.0):
    """用轻量替身调用 _m_error_guard，只跑误差边界这一段逻辑。"""
    fake = SimpleNamespace(
        _m_err_slow=35.0, _m_err_hard=60.0, _m_err_stop_sec=0.8,
        _m_err_stop_on=stop_on, _m_err_big_t=0.0,
    )
    last = (err, 1.0, False)
    for _ in range(frames):
        last = ControlThread._m_error_guard(fake, 0.0, dt, err)
    return last


def test_no_stop_when_disabled_even_after_minutes():
    """error_stop_enable=false：|err|=80 跑 4 秒（120 帧）也绝不停车。"""
    _e, _s, stop = _guard(False, 80.0)
    assert stop is False


def test_no_stop_in_slow_band_when_disabled():
    """35~60px 区间同样不许停（现场被刹停的就是 err=-53）。"""
    _e, _s, stop = _guard(False, 53.0)
    assert stop is False


def test_clamp_and_slowdown_still_active():
    """取消刹停不等于取消保护：大误差仍要截断到 60 并降速。"""
    e, scale, stop = _guard(False, 200.0, frames=1)
    assert abs(e) == 60.0 and scale < 1.0 and stop is False


def test_stop_still_available_as_switch():
    """开关打开时必须能复现原行为（A/B 用，不要把它删干净）。"""
    _e, _s, stop = _guard(True, 80.0)
    assert stop is True
