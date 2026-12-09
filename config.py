"""配置加载与校验：宁可在启动时报错，也不要带着错参数上车。"""

from __future__ import annotations

from typing import Any, Dict

import yaml

REQUIRED_SECTIONS = ("vehicle", "camera", "control", "speed", "mission", "network")


class ConfigError(ValueError):
    """配置缺项或取值不合理。"""


def _need(cfg: Dict[str, Any], path: str, default=None):
    cur: Any = cfg
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            if default is not None:
                return default
            raise ConfigError(f"配置缺少 {path}")
        cur = cur[part]
    return cur


def _num(cfg: Dict[str, Any], path: str, lo=None, hi=None) -> float:
    val = _need(cfg, path)
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        raise ConfigError(f"{path} 必须是数字，当前为 {val!r}")
    if lo is not None and val < lo:
        raise ConfigError(f"{path}={val} 小于下限 {lo}")
    if hi is not None and val > hi:
        raise ConfigError(f"{path}={val} 大于上限 {hi}")
    return float(val)


def load_config(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except FileNotFoundError:
        raise ConfigError(f"配置文件不存在: {path}")
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML 解析失败: {exc}")
    if not isinstance(cfg, dict):
        raise ConfigError("配置文件顶层必须是字典")
    validate(cfg)
    return cfg


def validate(cfg: Dict[str, Any]) -> None:
    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ConfigError("配置缺少段: " + ", ".join(missing))

    # ---- 执行器 ----
    _num(cfg, "vehicle.pwm_chip", 0)
    _num(cfg, "vehicle.servo_channel", 0)
    _num(cfg, "vehicle.motor_channel", 0)
    _num(cfg, "vehicle.servo_freq", 1)
    _num(cfg, "vehicle.motor_freq", 1)
    _num(cfg, "vehicle.motor_range", 1)
    center_us = _num(cfg, "vehicle.servo_center_us", 500, 2500)
    us_per_deg = _num(cfg, "vehicle.servo_us_per_deg", 1)
    lo = _num(cfg, "vehicle.steer_min_deg", 0, 180)
    hi = _num(cfg, "vehicle.steer_max_deg", 0, 180)
    if not (lo < hi):
        raise ConfigError("steer_min_deg 必须小于 steer_max_deg")
    if not (lo <= _num(cfg, "control.center_deg", 0, 180) <= hi):
        raise ConfigError("control.center_deg 必须落在 steer_min_deg~steer_max_deg 之间")
    for deg in (lo, hi):
        pulse = center_us + (deg - _num(cfg, "control.center_deg")) * us_per_deg
        if not (500 <= pulse <= 2500):
            raise ConfigError(f"舵角 {deg}° 对应脉宽 {pulse:.0f}us 超出 500~2500us")

    brake = _num(cfg, "vehicle.brake_pwm", 0)
    neutral = _num(cfg, "vehicle.neutral_pwm", 0)
    motor_range = _num(cfg, "vehicle.motor_range", 1)
    if brake >= motor_range or neutral >= motor_range:
        raise ConfigError("brake_pwm/neutral_pwm 必须小于 motor_range")
    if brake >= neutral:
        raise ConfigError("brake_pwm 应小于 neutral_pwm（刹车脉宽低于中位）")
    for key in ("cruise", "approach", "slalom", "park", "creep"):
        val = _num(cfg, f"speed.{key}", 0, motor_range)
        if val <= brake:
            raise ConfigError(f"speed.{key}={val} 不得低于刹车值 {brake}")

    # ---- 相机 ----
    _num(cfg, "camera.width", 16)
    _num(cfg, "camera.height", 16)
    _num(cfg, "camera.capture_width", 16)
    _num(cfg, "camera.capture_height", 16)
    _num(cfg, "camera.fps", 1, 240)
    source = str(_need(cfg, "camera.source", "v4l2")).lower()
    if source not in ("v4l2", "libcamera"):
        raise ConfigError("camera.source 只能是 v4l2 或 libcamera")
    dev = _need(cfg, "camera.device")
    if not isinstance(dev, str) or not dev:
        raise ConfigError("camera.device 必须是非空字符串")
    if source == "v4l2" and dev.startswith("/dev/video"):
        raise ConfigError("camera.device 不要用 /dev/videoN（编号会变），请用 /dev/v4l/by-id/")

    # ---- 控制 ----
    _num(cfg, "control.kp", 0)
    _num(cfg, "control.kd", 0)
    _num(cfg, "control.steer_rate_deg_s", 1)
    _num(cfg, "control.error_limit_px", 1)
    _num(cfg, "control.lane_half_width_px", 1)

    # ---- 任务 ----
    for key in ("barrier_seen_sec", "barrier_gone_sec", "crosswalk_stop_sec",
                "signal_green_confirm_sec", "cone_trigger_m", "park_creep_sec",
                "max_stationary_sec", "perception_timeout_sec"):
        _num(cfg, f"mission.{key}", 0.01)
    if _num(cfg, "mission.max_stationary_sec") < _num(cfg, "mission.crosswalk_stop_sec"):
        raise ConfigError("max_stationary_sec 不能小于 crosswalk_stop_sec")

    # ---- 网络 ----
    port = int(_num(cfg, "network.teleop_port", 1, 65535))
    if port != _num(cfg, "network.teleop_port"):
        raise ConfigError("network.teleop_port 必须是整数")
    _num(cfg, "network.heartbeat_timeout_sec", 0.01)
    _num(cfg, "network.video_bitrate", 1000, 20000000)
    enc = str(_need(cfg, "network.video_encoder", "auto")).lower()
    if enc not in ("auto", "v4l2", "x264", "mpp"):
        raise ConfigError("network.video_encoder 只能是 auto/v4l2/x264/mpp")
    if bool(_need(cfg, "network.video_enable", True)):
        host = _need(cfg, "network.video_host", "")
        if not isinstance(host, str) or not host:
            raise ConfigError("开启视频回传时必须填写 network.video_host")
        _num(cfg, "network.video_port", 1, 65535)

    # ---- 兜底时间 ----
    if _num(cfg, "mission.lane_lost_retry_sec") <= _num(cfg, "mission.lane_lost_stop_sec"):
        raise ConfigError("lane_lost_retry_sec 必须大于 lane_lost_stop_sec")
    if _num(cfg, "mission.crosswalk_skip_sec") <= _num(cfg, "mission.crosswalk_stop_sec"):
        raise ConfigError("crosswalk_skip_sec 必须大于 crosswalk_stop_sec")
