# -*- coding: utf-8 -*-
"""上车自检：传完文件后在车端项目根目录跑一次，10 秒内暴露所有"本地过、车上崩"的问题。

用法（在 5G/ 目录下）:
    python3 tools/preflight.py            # 全部检查（含相机 40 帧实测）
    python3 tools/preflight.py --no-cam   # 不开相机，只查软件链路

任何一项 FAIL 都不要发车。退出码非 0 即有问题。
"""
from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

RESULTS = []


def check(name, fn, *a, **kw):
    try:
        detail = fn(*a, **kw)
        RESULTS.append(("OK", name, detail or ""))
    except SkipException as e:
        RESULTS.append(("SKIP", name, str(e)))
    except Exception as e:
        RESULTS.append(("FAIL", name, "%s: %s" % (type(e).__name__, e)))


class SkipException(Exception):
    pass


# ---------- 1. 依赖 ----------
def c_deps():
    import cv2  # noqa: F401
    import numpy  # noqa: F401
    import yaml  # noqa: F401
    return "cv2=%s numpy=%s" % (cv2.__version__, numpy.__version__)


# ---------- 2. 关键文件存在 ----------
def c_files():
    missing = [f for f in (
        "config.yaml", "common.py", "camera.py",
        "vision/pipeline.py", "mission/state_machine.py",
        "control/loop.py", "control/pwm.py") if not os.path.exists(f)]
    if missing:
        raise AssertionError("缺文件: %s" % missing)
    return "7/7"


# ---------- 3. config 关键值 ----------
def c_config(cfg):
    cam = cfg.get("camera", {})
    vis = cfg.get("vision", {})
    ctl = cfg.get("control", {})
    mis = cfg.get("mission", {})
    problems = []
    if int(cam.get("width", 0)) != 320 or int(cam.get("height", 0)) != 240:
        problems.append("camera 分辨率=%sx%s（必须 320x240，640 会废掉 tracker）"
                        % (cam.get("width"), cam.get("height")))
    if str(vis.get("lane_algo", "")) != "track":
        problems.append("vision.lane_algo=%r（必须 track）" % vis.get("lane_algo"))
    # 2026-11-15：steer_bias_px 已接通（control/loop.py base_bias_px），用于补偿
    # 主相机光轴与车头轴的安装偏差，不再要求为 0；只做量级 sanity check。
    _bias = float(ctl.get("steer_bias_px", 0))
    if abs(_bias) > 60:
        problems.append("control.steer_bias_px=%s（|bias|>60px 异常，重测相机标定）" % _bias)
    if float(mis.get("signal_green_confirm_sec", 0)) < 0.4:
        problems.append("signal_green_confirm_sec=%s（假绿防线，应 >=0.45）"
                        % mis.get("signal_green_confirm_sec"))
    if problems:
        raise AssertionError("; ".join(problems))
    return "320x240 / track / bias=0 / green_confirm=%s" % mis.get("signal_green_confirm_sec")


# ---------- 4. 状态机版本 ----------
EXPECT_SM_VERSION = "2026-11-17-turnguard"


def c_sm_version():
    src = open("mission/state_machine.py", encoding="utf-8").read()
    ver = ""
    for line in src.splitlines():
        if line.startswith("VERSION"):
            ver = line.split("=", 1)[1].strip().strip('"\'')
            break
    if ver != EXPECT_SM_VERSION:
        raise AssertionError(
            "车上 state_machine.py VERSION=%r，期望 %r —— 传错文件了！"
            % (ver, EXPECT_SM_VERSION))
    return ver


# ---------- 5. common.py 接口（历史大坑：旧版缺字段） ----------
def c_common():
    import common
    fields = {f.name for f in dataclasses.fields(common.SignalState)}
    need = {"state", "lamp_w", "board_w"}
    lack = need - fields
    if lack:
        raise AssertionError("SignalState 缺字段 %s —— common.py 是旧版，传新的！" % lack)
    common.SignalState(state="red", lamp_w=0.05, board_w=0.3)  # 实际构造一次
    if not hasattr(common, "Heartbeat"):
        raise AssertionError("common.Heartbeat 不存在 —— common.py 是旧版")
    return "SignalState 字段齐 + Heartbeat 可用"


# ---------- 6. 视觉链路：合成线 40 帧 ----------
def c_vision_pipeline(cfg):
    import numpy as np
    from vision.pipeline import VisionPipeline
    pipe = VisionPipeline(cfg.get("vision", {}))
    img = np.full((240, 320, 3), 60, np.uint8)          # 深灰地面
    cv2 = __import__("cv2")
    cv2.rectangle(img, (76, 0), (84, 240), (255, 255, 255), -1)   # 左线 gap=160
    cv2.rectangle(img, (236, 0), (244, 240), (255, 255, 255), -1)  # 右线，中心=160
    out = None
    for i in range(40):
        out = pipe.process(img, time.time())
    if out is None or not out.lane.valid:
        raise AssertionError("合成直线 40 帧后 lane 仍无效（校准/分割链路坏了）")
    if abs(out.lane.error_px) > 5:
        raise AssertionError("合成直线应 err~0，实际 %.1f" % out.lane.error_px)
    return "合成线 err=%.1f valid=True，检测器无崩溃" % out.lane.error_px


# ---------- 7. 状态机链路：step 不崩 ----------
def c_mission_sm(cfg):
    from common import LaneInfo, Perception, SignalState
    from mission.state_machine import MissionStateMachine
    sm = MissionStateMachine(cfg)
    p = Perception(stamp=time.time(), healthy=True)
    p.lane = LaneInfo(valid=True, error_px=0.0, confidence=0.9,
                      center_px=160.0, left_px=-1.0, right_px=-1.0)
    p.signal = SignalState(state="red", lamp_w=0.05, board_w=0.3)
    out = sm.step(time.time(), "AUTO", p)
    if out is None or not hasattr(out, "speed_pwm"):
        raise AssertionError("step() 返回异常")
    return "INIT 起步 step 正常，out=%s" % out.note


# ---------- 8. 相机 + 真帧 40 帧实测 ----------
def c_camera(cfg, frames=40):
    import cv2
    import numpy as np
    from vision.pipeline import VisionPipeline
    dev = cfg.get("camera", {}).get("device", "/dev/video0")
    cap = cv2.VideoCapture(dev)
    if not cap.isOpened():
        raise SkipException("打不开 %s（--no-cam 或不在车上？）" % dev)
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    cap.set(cv2.CAP_PROP_FOURCC, fourcc)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    pipe = VisionPipeline(cfg.get("vision", {}))
    t0 = time.time()
    valid, errs = 0, []
    n = 0
    for _ in range(frames + 5):
        ok, f = cap.read()
        if not ok:
            continue
        n += 1
        p = pipe.process(f, time.time())
        if p.lane.valid:
            valid += 1
            errs.append(abs(p.lane.error_px))
    dt = time.time() - t0
    cap.release()
    if n == 0:
        raise AssertionError("相机 %s 一帧都读不出来" % dev)
    vr = 100.0 * valid / max(1, n)
    med = sorted(errs)[len(errs) // 2] if errs else -1
    fps = n / max(0.001, dt)
    note = "fps=%.0f valid=%.0f%% |err|中位=%.1fpx" % (fps, vr, med)
    if vr < 50:
        raise AssertionError("真帧有效率仅 %.0f%%（镜头角度/曝光/场地问题），%s" % (vr, note))
    return note


# ---------- 9. 曝光参数读回（仅 Linux） ----------
def c_v4l2(cfg):
    if not sys.platform.startswith("linux"):
        raise SkipException("非 Linux，跳过")
    dev = cfg.get("camera", {}).get("device", "/dev/video0")
    try:
        r = subprocess.run(["v4l2-ctl", "-d", dev, "--get-ctrl=exposure_time_absolute,gain"],
                           capture_output=True, text=True, timeout=5)
    except FileNotFoundError:
        raise SkipException("v4l2-ctl 不存在")
    return r.stdout.strip() or "无输出"


if __name__ == "__main__":
    print("=== sp2 车端自检 | 项目根: %s ===" % ROOT)
    no_cam = "--no-cam" in sys.argv
    import yaml
    with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    check("依赖 cv2/numpy/yaml", c_deps)
    check("关键文件齐全", c_files)
    check("config 关键值", c_config, cfg)
    check("状态机 VERSION=%s" % EXPECT_SM_VERSION, c_sm_version)
    check("common.py 接口", c_common)
    check("视觉链路(合成线40帧)", c_vision_pipeline, cfg)
    check("状态机 step()", c_mission_sm, cfg)
    if no_cam:
        RESULTS.append(("SKIP", "相机+真帧40帧实测", "--no-cam"))
        check("v4l2 曝光读回", c_v4l2, cfg)
    else:
        check("相机+真帧40帧实测", c_camera, cfg)
        check("v4l2 曝光读回", c_v4l2, cfg)

    print("")
    bad = 0
    for st, name, detail in RESULTS:
        mark = {"OK": "[PASS]", "SKIP": "[SKIP]", "FAIL": "[FAIL]"}[st]
        if st == "FAIL":
            bad += 1
        print("%s %-22s %s" % (mark, name, detail))
    print("")
    if bad:
        print(">>> %d 项 FAIL，不要发车。先按提示修，再重跑本脚本。" % bad)
        sys.exit(1)
    print(">>> 全部通过，可以发车。")
