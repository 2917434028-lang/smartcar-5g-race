"""闭环误检注入 + 感知信任门的回归用例（2026-11-14）。

和离线巡线用例的区别：这里把"车的运动"接进来，让错误舵角真的改变下一帧
的 err，所以能验证"一次误检会不会把车带走"——视频回放测不出这件事。

物理参数全部是假设值（见 tools/closed_loop_fault_inject.py 的 PHYS），
因此这些用例只证明**逻辑与时序**，不证明实车行为。
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config  # noqa: E402
from control.pd import PDController  # noqa: E402
from control.trust import LaneTrustGate  # noqa: E402
from tools.closed_loop_fault_inject import (  # noqa: E402
    scen_three_frames,
    scen_one_frame,
    run,
    run_bare,
)

CFG = load_config(os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "config.yaml"))

# 2026-11-26 17:15：现场按用户要求把三层跳变保护全关了（config 里 9999）。
# 本文件所有用例验的就是这些保护本身，必须显式恢复默认门限，否则全部假红。
CFG.setdefault("vision", {})["max_err_jump_px"] = 25.0
CFG["vision"]["centroid_jump_limit_px"] = 50
CFG.setdefault("control", {}).setdefault("m1029", {})["jump_limit_px"] = 45.0


def _cfg(**over):
    import copy
    c = copy.deepcopy(CFG)
    c["control"].update(over)
    return c


def _pipe(cfg=None):
    from tools.closed_loop_fault_inject import make_pipe
    return make_pipe(cfg or CFG)


# ---------------------------------------------------------------- 阶跃门
def test_step_gate_rejects_isolated_frame():
    """孤立单帧 +60px 必须被整帧拒绝，filtered_error 不动。"""
    p = _pipe()
    p.filtered_error = 0.0
    p._jump_hits, p._jump_dir = 0, 0
    _, _, tag0 = p.gate_error(0.0)
    err, conf_scale, tag = p.gate_error(60.0)
    assert tag == "+HOLD"
    assert abs(err) < 1e-9, f"孤立跳变不应改变 filtered_error，实际 {err}"
    assert conf_scale == pytest.approx(p.hold_conf_scale)


def test_step_gate_follows_sustained_trend():
    """连续同向超限（真实急弯）必须在 2 帧内放行，不能永久冻结。"""
    p = _pipe()
    p.filtered_error = 0.0
    p._jump_hits, p._jump_dir = 0, 0
    tags = []
    for raw in (40.0, 70.0, 100.0):
        _, _, tag = p.gate_error(raw)
        tags.append(tag)
    assert tags[0] == "+HOLD"
    assert tags[1] == "+JUMP_TRACK", f"第 2 帧应放行，实际 {tags}"
    assert p.filtered_error > 10.0, "持续同向应逐步跟上，不能一直冻结"


def test_step_gate_ignores_direction_reversal():
    """正负来回跳（引擎符号打架）每次都应被拒绝。"""
    p = _pipe()
    p.filtered_error = 0.0
    p._jump_hits, p._jump_dir = 0, 0
    tags = [p.gate_error(v)[2] for v in (60.0, -60.0, 60.0, -60.0)]
    assert tags == ["+HOLD", "+HOLD", "+HOLD", "+HOLD"], tags
    assert abs(p.filtered_error) < 1e-9


# ---------------------------------------------------------------- 信任门
def test_trust_gate_low_conf_holds():
    """置信度低于 conf_low 时授权为 0（保持舵角，而不是回中）。"""
    g = LaneTrustGate(CFG["control"])
    d = g.update(err=30.0, conf=0.10, steer_deg=111.0, dual_line=True, now=0.0)
    assert d.kp_scale == 0.0
    assert d.force_center is False


def test_trust_gate_scales_between_thresholds():
    g = LaneTrustGate(CFG["control"])
    lo = g.update(err=10.0, conf=0.30, steer_deg=111.0, dual_line=True, now=0.0)
    hi = g.update(err=10.0, conf=0.55, steer_deg=111.0, dual_line=True, now=0.0)
    assert 0.0 <= lo.kp_scale < 0.05
    assert hi.kp_scale == pytest.approx(1.0)


def test_trust_gate_single_line_discount():
    g = LaneTrustGate(CFG["control"])
    d = g.update(err=10.0, conf=0.95, steer_deg=111.0, dual_line=False, now=0.0)
    assert d.kp_scale == pytest.approx(g.single_scale)
    assert d.reason == "single_line"


def test_large_err_slows_down_after_timeout():
    """|err| 持续超阈值 1s 后降速；降到阈值以下立刻恢复。"""
    g = LaneTrustGate(CFG["control"])
    t = 0.0
    first = g.update(err=70.0, conf=0.95, steer_deg=111.0, dual_line=True, now=t)
    assert first.speed_scale == pytest.approx(1.0), "刚超阈值不该立刻降速"
    t += 1.2
    later = g.update(err=70.0, conf=0.95, steer_deg=111.0, dual_line=True, now=t)
    assert later.speed_scale == pytest.approx(g.large_err_speed_scale)
    t += 0.05
    back = g.update(err=5.0, conf=0.95, steer_deg=111.0, dual_line=True, now=t)
    assert back.speed_scale == pytest.approx(1.0)


def test_trust_gate_no_rescue_for_real_curve():
    """真弯道（高置信 + 双线 + err 增大）不许触发自救 —— 否则等于放弃转向。"""
    g = LaneTrustGate(CFG["control"])
    rescued = False
    t = 0.0
    for i in range(60):
        d = g.update(err=20.0 + i * 1.0, conf=0.95, steer_deg=120.0,
                     dual_line=True, now=t)
        rescued = rescued or d.force_center
        t += 0.02
    assert not rescued, "高置信双线的大误差属于控制不足，不该回正"


# ---------------------------------------------------------------- D 项限幅
def test_d_term_is_capped():
    pd = PDController(kp=0.11, kd=0.13, center_deg=111.0, d_lim_deg=3.0,
                      steer_rate_deg_s=1e6, steer_min_deg=86.0, steer_max_deg=130.0)
    # 模拟 hold() 后 last_error 归零，这一帧 e 突跳到 120px
    out = pd.update(120.0, 0.02)
    assert out - 111.0 <= 0.11 * 120.0 + 3.0 + 1e-6, \
        f"D 项未被限幅，舵角跳到 {out - 111.0:.2f}°"


# ---------------------------------------------------------------- 闭环对照
def test_closed_loop_single_frame_fault_is_halved():
    """单帧误检：新版最大横向偏差应显著小于旧版（限速追随）。"""
    old = run(CFG, use_gate=False, use_trust=False, legacy_pd=True,
              inject_fn=scen_one_frame)
    new = run(CFG, use_gate=True, use_trust=True, legacy_pd=False,
              inject_fn=scen_one_frame)
    assert new["max_abs"] < old["max_abs"] * 0.7, \
        f"旧 {old['max_abs']*100:.1f}cm -> 新 {new['max_abs']*100:.1f}cm，改善不足"


def test_closed_loop_three_frame_fault_returns_to_center():
    bare = run_bare(CFG, scen_three_frames)
    new = run(CFG, use_gate=True, use_trust=True, legacy_pd=False,
              inject_fn=scen_three_frames)
    assert new["max_abs"] < bare["max_abs"] * 0.7
    assert new["tail_abs"] < 0.06, f"末段仍偏 {new['tail_abs']*100:.1f}cm"
