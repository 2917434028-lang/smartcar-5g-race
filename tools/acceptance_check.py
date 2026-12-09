#!/usr/bin/env python3
"""赛前自检（树莓派 4B）：30 秒内确认“这辆车现在能不能上电跑”。

只读检查，不写 PWM、不动车。额外检查树莓派专属项：板卡型号、SoC 温度、欠压记录、
CPU governor、硬件编码器 /dev/video11、libcamera。

    python3 tools/acceptance_check.py
    python3 tools/acceptance_check.py --camera 3      # 额外开相机测 3 秒帧率
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402

from config import ConfigError, load_config  # noqa: E402

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
_rows = []


def add(level: str, name: str, detail: str = "") -> None:
    _rows.append((level, name, detail))


def _width(text: str) -> int:
    """终端显示宽度：中文按 2 列算，保证表格对齐。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _width(text))


def check_config() -> dict:
    try:
        cfg = load_config(os.path.join(ROOT, "config.yaml"))
        add(PASS, "配置校验", "角度/脉宽/速度/端口均合法")
        return cfg
    except ConfigError as exc:
        add(FAIL, "配置校验", str(exc))
        return {}


def check_pwm(cfg: dict) -> None:
    v = cfg.get("vehicle", {})
    chip = v.get("pwm_chip", 0)
    base = f"/sys/class/pwm/pwmchip{chip}"
    if not os.path.isdir(base):
        add(FAIL, "PWM 控制器", f"{base} 不存在（检查 dtoverlay / 设备树）")
        return
    add(PASS, "PWM 控制器", base)
    for name, ch in (("舵机", v.get("servo_channel", 0)), ("电调", v.get("motor_channel", 1))):
        node = os.path.join(base, f"pwm{ch}")
        if os.path.isdir(node):
            add(PASS, f"PWM {name}通道", f"已导出 {node}")
        else:
            add(WARN, f"PWM {name}通道", f"{node} 未导出（程序启动时会自动 export）")


def check_camera(cfg: dict) -> None:
    c = cfg.get("camera", {})
    source = str(c.get("source", "v4l2")).lower()
    if source == "libcamera":
        binary = str(c.get("libcamera_bin", "libcamera-vid"))
        if shutil.which(binary):
            add(PASS, "相机来源", f"libcamera（{binary}）")
        else:
            add(FAIL, "相机来源", f"{binary} 未安装：sudo apt install libcamera-apps")
        return
    dev = str(c.get("device", ""))
    if dev and os.path.exists(dev):
        add(PASS, "相机设备", dev)
    else:
        add(FAIL, "相机设备", f"{dev} 不存在（ls -l /dev/v4l/by-id/）")


def check_disk(cfg: dict) -> None:
    log_dir = cfg.get("log", {}).get("dir", "./logs")
    path = os.path.join(ROOT, log_dir) if not os.path.isabs(log_dir) else log_dir
    try:
        os.makedirs(path, exist_ok=True)
        free_gb = shutil.disk_usage(path).free / 1e9
        add(PASS if free_gb >= 1.0 else WARN, "磁盘空间", f"{free_gb:.1f} GB 可用 -> {path}")
    except Exception as exc:
        add(FAIL, "日志目录", str(exc))


def check_teleop_port(cfg: dict) -> None:
    port = int(cfg.get("network", {}).get("teleop_port", 9000))
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind(("0.0.0.0", port))
        add(PASS, "遥控端口", f"UDP {port} 可绑定")
    except OSError as exc:
        add(FAIL, "遥控端口", f"UDP {port} 绑定失败: {exc}")
    finally:
        s.close()


def check_audio(cfg: dict) -> None:
    eng = cfg.get("audio", {}).get("engine", "espeak-ng")
    if shutil.which(eng):
        add(PASS, "语音引擎", eng)
    else:
        add(WARN, "语音引擎", f"{eng} 未安装（播报静默，不阻塞流程）")


def check_video(cfg: dict) -> None:
    n = cfg.get("network", {})
    if not n.get("video_enable", True):
        add(WARN, "视频回传", "已禁用")
        return
    if not shutil.which("gst-launch-1.0"):
        add(WARN, "视频回传", "无 gst-launch-1.0，视频关闭（不影响行驶）")
        return
    for elem in ("mpph264enc", "v4l2h264enc", "x264enc"):
        try:
            r = subprocess.run(["gst-inspect-1.0", elem], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=3)
        except Exception:
            r = None
        if r is not None and r.returncode == 0:
            add(PASS, "视频编码器", elem)
            return
    add(WARN, "视频编码器", "无可用 H.264 编码器")


def check_camera_live(cfg: dict, seconds: float) -> None:
    c = cfg.get("camera", {})
    if str(c.get("source", "v4l2")).lower() == "libcamera":
        add(WARN, "相机实采", "libcamera 模式请用 libcamera-hello --timeout 3000 验证")
        return
    cap = cv2.VideoCapture(str(c.get("device", "")), cv2.CAP_V4L2)
    if not cap.isOpened():
        add(FAIL, "相机实采", "打不开设备")
        return
    t0 = time.monotonic()
    n = 0
    while time.monotonic() - t0 < seconds:
        ok, frame = cap.read()
        if ok and frame is not None:
            n += 1
    cap.release()
    fps = n / max(1e-3, time.monotonic() - t0)
    add(PASS if fps >= 20 else WARN, "相机实采", f"{fps:.1f} fps / 目标 {c.get('fps', 30)}")


def check_rpi() -> None:
    """树莓派专属：板卡、温度、欠压、调频、硬编设备。"""
    model = ""
    try:
        with open("/proc/device-tree/model", "rb") as f:
            model = f.read().decode("utf-8", "ignore").strip("\x00")
    except Exception:
        pass
    if "Raspberry Pi" in model:
        add(PASS, "板卡", model)
    else:
        add(WARN, "板卡", model or "未识别为树莓派")

    vcgencmd = shutil.which("vcgencmd")
    if vcgencmd:
        try:
            out = subprocess.run([vcgencmd, "measure_temp"], capture_output=True, text=True, timeout=3).stdout
            temp = float(out.split("=")[1].split("'")[0])
            add(PASS if temp < 80 else FAIL, "SoC 温度", f"{temp:.1f} ℃（>80 ℃ 会降频）")
        except Exception:
            add(WARN, "SoC 温度", "读取失败")
        try:
            out = subprocess.run([vcgencmd, "get_throttled"], capture_output=True, text=True, timeout=3).stdout
            hexval = out.strip().split("=")[-1]
            val = int(hexval, 16)
            # bit16=曾欠压 bit0=当前欠压 bit2=当前降频
            if val == 0:
                add(PASS, "供电状态", "throttled=0x0")
            elif val & 0x1 or val & 0x10000:
                add(FAIL, "供电状态", f"throttled={hexval} 欠压，换 5V/3A 电源")
            else:
                add(WARN, "供电状态", f"throttled={hexval}")
        except Exception:
            add(WARN, "供电状态", "读取失败")
    else:
        add(WARN, "vcgencmd", "不可用（无法读温度/欠压）")

    gov_path = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
    try:
        with open(gov_path, "r", encoding="ascii") as f:
            gov = f.read().strip()
        add(PASS if gov == "performance" else WARN, "CPU 调频",
            f"{gov}（建议 performance，systemd 单元已处理）")
    except Exception:
        add(WARN, "CPU 调频", "读取失败")

    if os.path.exists("/dev/video11"):
        add(PASS, "硬件编码器", "/dev/video11（bcm2835-codec）")
    else:
        add(WARN, "硬件编码器", "无 /dev/video11，视频将用 x264 软编（很吃 CPU）")


def check_python() -> None:
    add(PASS, "Python", sys.version.split()[0])
    add(PASS, "OpenCV", cv2.__version__)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="赛前自检")
    ap.add_argument("--camera", type=float, default=0.0, help="额外开相机采集 N 秒")
    args = ap.parse_args(argv)

    cfg = check_config()
    if cfg:
        check_python()
        check_pwm(cfg)
        check_camera(cfg)
        check_disk(cfg)
        check_teleop_port(cfg)
        check_audio(cfg)
        check_video(cfg)
        check_rpi()
        if args.camera > 0:
            check_camera_live(cfg, args.camera)

    width = max((_width(r[1]) for r in _rows), default=10)
    print(f"\n{'结果':<5} {_pad('检查项', width)}  说明")
    print("-" * (width + 34))
    for level, name, detail in _rows:
        print(f"{level:<5} {_pad(name, width)}  {detail}")

    fails = sum(1 for r in _rows if r[0] == FAIL)
    warns = sum(1 for r in _rows if r[0] == WARN)
    print(f"\n{len(_rows)} 项检查：{len(_rows) - fails - warns} 通过 / {warns} 警告 / {fails} 失败")
    if fails:
        print("存在 FAIL，禁止上车。")
        return 1
    print("可以上车。仍须先做“驱动轮离地 + 低速”测试。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
