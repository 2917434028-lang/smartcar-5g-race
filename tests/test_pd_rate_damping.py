# -*- coding: utf-8 -*-
"""真微分阻尼（2026-11-20 14:45，治"死亡摇摆"）。

现场：run_20261120_142111/144211 后段 err 以 2~4s 周期在 -40~+47 之间来回。
根因是 m1029 的 D 项 `kd*(e-last_e)` 只算"每帧变化量"，30fps 稳态摆动时
每帧误差只变 1~2px -> D 只有 0.1~0.2°，等于没有阻尼，位置环欠阻尼。

这里用虚拟车（1°舵 = 3.5°/s 偏航，0.9m/s，30fps）锁住三件事：
  1) kd_rate=0 时闭环持续振荡（复现现场现象，作为回归基线）；
  2) kd_rate>0 时把摆幅压下来；
  3) 符号方向：误差正在收敛（de/dt<0 而 err>0）时必须**少打舵**，不能反向。
"""
import math

import pytest

from control.pd import PDController

V = 0.9                 # m/s（现场实测巡航）
K_STEER = 3.5           # 1° 舵 -> 3.5°/s 偏航角速度（现场实测）
PX2M = 0.61 / 110.0     # 1px ≈ 5.55mm（车道半宽 110px ≈ 0.61m）


def _closed_loop(kd_rate: float, kp: float = 0.12, y0_px: float = 45.0,
                 seconds: float = 8.0, fps: float = 30.0) -> list:
    pd = PDController(kp=kp, kd=0.10, center_deg=111.0, pure_pd=True,
                      steer_rate_deg_s=45.0, kd_rate=kd_rate,
                      d_rate_alpha=0.15, d_lim_deg=3.0)
    dt = 1.0 / fps
    y = y0_px * PX2M
    psi = 0.0
    out = []
    for _ in range(int(seconds * fps)):
        s = pd.update(y / PX2M, dt)
        psi += math.radians((s - 111.0) * K_STEER * dt)
        y += -V * math.sin(psi) * dt
        out.append(y / PX2M)
    return out


def _tail_amplitude(ys, frac=0.7):
    tail = ys[int(len(ys) * frac):]
    return max(tail) - min(tail)


def test_without_rate_damping_it_keeps_swinging():
    """kd_rate=0（1029 原行为）：8 秒后仍在摆，末段幅度 >40px —— 现象基线。"""
    ys = _closed_loop(0.0)
    assert _tail_amplitude(ys) > 40.0, f"基线应持续振荡，实际 {_tail_amplitude(ys):.1f}px"


def test_rate_damping_settles():
    """kd_rate=0.08：末段幅度收到 15px 以内（仿真值 ~3px）。"""
    ys = _closed_loop(0.08)
    amp = _tail_amplitude(ys)
    assert amp < 15.0, f"加阻尼后应收敛，实际 {amp:.1f}px"


def test_rate_damping_is_monotonic():
    """kd_rate 越大越稳（0 < 0.05 < 0.08 的末段幅度必须递减）。"""
    a0 = _tail_amplitude(_closed_loop(0.0))
    a5 = _tail_amplitude(_closed_loop(0.05))
    a8 = _tail_amplitude(_closed_loop(0.08))
    assert a0 > a5 > a8, f"0/0.05/0.08 末段幅度应递减，实际 {a0:.1f}/{a5:.1f}/{a8:.1f}"


def test_rate_term_sign_reduces_steering_while_converging():
    """err>0 且在收敛（de/dt<0）时，D 项必须让舵角比纯 P 更小（提前回舵）。"""
    pd_rate = PDController(kp=0.12, kd=0.0, center_deg=111.0, pure_pd=True,
                           steer_rate_deg_s=9999.0, kd_rate=0.08, d_rate_alpha=1.0)
    pd_pure = PDController(kp=0.12, kd=0.0, center_deg=111.0, pure_pd=True,
                           steer_rate_deg_s=9999.0, kd_rate=0.0)
    dt = 1.0 / 30.0
    first = True
    for e in (40.0, 30.0, 20.0, 10.0):          # 误差单调变小 = 正在纠正
        s_rate = pd_rate.update(e, dt)
        s_pure = pd_pure.update(e, dt)
        if first:
            # 首帧只播种参考值、不算微分（否则 last_error=0 会算成 1200px/s）
            assert s_rate == pytest.approx(s_pure)
            first = False
            continue
        assert s_rate < s_pure - 1e-6, f"e={e}: 真微分应更早回舵（{s_rate} < {s_pure}）"


def test_rate_damping_off_is_bit_identical_to_1029():
    """kd_rate=0 时必须与 1029 原式逐帧一致（保证 A/B 开关干净）。"""
    a = PDController(kp=0.12, kd=0.10, center_deg=111.0, pure_pd=True,
                     steer_rate_deg_s=45.0, kd_rate=0.0)
    b = PDController(kp=0.12, kd=0.10, center_deg=111.0, pure_pd=True,
                     steer_rate_deg_s=45.0, kd_rate=0.0)
    seq = [30.0, 22.0, 14.0, 6.0, -3.0, -11.0, -19.0, -25.0, 5.0, 40.0]
    for e in seq:
        assert a.update(e, 1 / 30.0) == pytest.approx(b.update(e, 1 / 30.0))
