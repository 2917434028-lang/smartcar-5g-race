"""配置校验测试：错参数必须在启动前被挡住。"""

from __future__ import annotations

import copy
import os
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import ConfigError, load_config, validate  # noqa: E402

BASE = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))


def cfg_copy() -> dict:
    return copy.deepcopy(BASE)


def test_shipped_config_is_valid():
    validate(BASE)
    assert load_config(os.path.join(ROOT, "config.yaml"))["vehicle"]["pwm_chip"] == 0


def test_missing_section_rejected():
    c = cfg_copy()
    del c["network"]
    with pytest.raises(ConfigError, match="缺少段"):
        validate(c)


def test_missing_key_rejected():
    c = cfg_copy()
    del c["vehicle"]["servo_center_us"]
    with pytest.raises(ConfigError, match="servo_center_us"):
        validate(c)


def test_steer_range_order():
    c = cfg_copy()
    c["vehicle"]["steer_min_deg"] = 140
    with pytest.raises(ConfigError, match="steer_min_deg"):
        validate(c)


def test_center_outside_range():
    c = cfg_copy()
    c["control"]["center_deg"] = 200
    with pytest.raises(ConfigError, match="center_deg"):
        validate(c)


def test_pulse_out_of_500_2500():
    c = cfg_copy()
    c["vehicle"]["servo_us_per_deg"] = 60.0
    with pytest.raises(ConfigError, match="脉宽"):
        validate(c)


def test_brake_must_be_below_neutral():
    c = cfg_copy()
    c["vehicle"]["brake_pwm"] = 13000
    c["vehicle"]["neutral_pwm"] = 12000
    with pytest.raises(ConfigError, match="brake_pwm"):
        validate(c)


def test_speed_below_brake_rejected():
    c = cfg_copy()
    c["speed"]["creep"] = 100.0
    with pytest.raises(ConfigError, match="speed.creep"):
        validate(c)


def test_video_device_must_be_by_id():
    c = cfg_copy()
    c["camera"]["device"] = "/dev/video0"
    with pytest.raises(ConfigError, match="by-id"):
        validate(c)


def test_video_enable_requires_host():
    c = cfg_copy()
    c["network"]["video_enable"] = True
    c["network"]["video_host"] = ""
    with pytest.raises(ConfigError, match="video_host"):
        validate(c)


def test_stationary_must_cover_crosswalk_stop():
    c = cfg_copy()
    # 2026-11-26：现场把 crosswalk_stop_sec 从 10 调到 5（测试用），
    # 硬编码 5.0 就不再违规。改成相对配置值，保持这条契约的测试有效性。
    c["mission"]["max_stationary_sec"] = float(c["mission"]["crosswalk_stop_sec"]) - 1.0
    with pytest.raises(ConfigError, match="max_stationary_sec"):
        validate(c)


def test_bad_type_rejected():
    c = cfg_copy()
    c["control"]["kp"] = "0.14"
    with pytest.raises(ConfigError, match="必须是数字"):
        validate(c)


def test_missing_file():
    with pytest.raises(ConfigError, match="不存在"):
        load_config(os.path.join(ROOT, "no_such_config.yaml"))
