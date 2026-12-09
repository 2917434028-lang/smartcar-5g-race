"""离线回归：巡线误差链路（合成帧，不需要相机 / PWM）。

全部断言实现在 tools/offline_drive_check.py，pytest 与车上独立脚本共用同一份用例。
"""
from __future__ import annotations

import pytest

from tools.offline_drive_check import (  # noqa: E402
    check_engine_sign,
    check_fusion,
    check_lost_hold,
    check_pd_integral,
    check_pipeline_defensive,
    check_track_detector_sign,
    check_virtual_car,
    load_cfg,
)

CFG = load_cfg()
pytestmark = pytest.mark.offline


@pytest.mark.parametrize("shift", [30.0, -30.0])
def test_lane_error_sign_is_consistent(shift):
    """车道中心右移 -> err<0；四个引擎与融合输出必须同号。"""
    check_engine_sign(CFG)
    check_fusion(CFG)


def test_pipeline_fusion_both_hough_modes():
    check_fusion(CFG)


def test_short_lane_loss_keeps_last_error():
    check_lost_hold(CFG)


def test_all_detectors_enabled_survive_blank_frames():
    check_pipeline_defensive(CFG)


def test_standalone_track_detector_sign():
    check_track_detector_sign(CFG)


def test_pd_virtual_car_converges_without_overshoot():
    check_virtual_car(CFG)


def test_inverted_error_diverges():
    """反号对照：证明上面的收敛用例确实能抓住 err 符号 Bug。"""
    from tools.offline_drive_check import virtual_car

    assert max(virtual_car(CFG, error_sign=-1.0)) > 300.0


def test_pd_clears_integral_on_sign_flip():
    check_pd_integral(CFG)


def test_control_config_is_sane():
    c = CFG["control"]
    # 2026-11-19：algo=m1029 时刻意恢复 1029 的 error_limit_px=260（> 半宽），
    # 靠"误差侧"的跳变保护 + 3 帧中值挡误检，而不是靠限幅。
    # 所以判据分两种：m1029 允许大限幅但必须配保护；legacy 仍不许超半宽。
    algo = str(c.get("algo", "legacy")).lower()
    if algo == "m1029":
        m = c.get("m1029") or {}
        assert float(m.get("jump_limit_px", 0)) > 0, "m1029 大限幅必须配跳变保护"
        assert int(m.get("median_window", 0)) >= 3, "m1029 大限幅必须配中值滤波"
    else:
        assert c["error_limit_px"] <= CFG["camera"]["width"] / 2.0, \
            "误差限幅超过画面半宽，噪声可以把舵打满"
    assert 0.0 < c["d_alpha"] <= 1.0
    assert c["ki"] >= 0.0


def test_debug_dir_unwritable_degrades_instead_of_crashing():
    """实车回归：logs/debug 被 sudo 跑过变 root:root 时，pi 建子目录会被拒。

    旧代码直接抛 PermissionError 把整个启动打挂（2026-11-14 21:04 车上实际发生）。
    现在必须自动把 debug 关掉继续跑。
    """
    import os
    from unittest import mock

    from vision.pipeline import VisionPipeline

    v = dict(CFG["camera"])
    v["lane_half_width_px"] = CFG["control"]["lane_half_width_px"]
    v.update(CFG["vision"])
    v["debug"] = True

    real = os.makedirs

    def fake(path, *a, **kw):
        if "debug" in str(path).lower():
            raise PermissionError(13, "Permission denied")
        return real(path, *a, **kw)

    with mock.patch("os.makedirs", side_effect=fake):
        pipe = VisionPipeline(v)
    assert pipe.debug_mode is False, "debug 目录不可写时应自动降级，而不是抛异常"
