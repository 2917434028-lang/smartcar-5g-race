#!/usr/bin/env python3
"""赛前全面体检：上车前 3 分钟跑一遍，避免到了现场才发现问题。

用法（在车上）：
    python3 tools/precheck.py                        # 安全体检（不碰电机舵机）
    python3 tools/precheck.py --with-actuators \
        --i-confirm-wheels-off-ground                # 加测舵机/电机（必须垫起车轮！）

检查项：
  1. 配置校验         2. 相机取流 + 实测帧率    3. 视觉管线合成图自检
  4. IMU 数据流       5. 遥控端口绑定           6. 音频引擎
  7. 磁盘空间/日志可写 8. （可选）舵机行程/电机转动+刹车
"""
from __future__ import annotations

import argparse
import os
import shutil
import socket
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

OK, WARN, FAIL = "[OK]  ", "[WARN]", "[FAIL]"
results = []


def report(level, name, detail=""):
    print(f"{level} {name}  {detail}")
    results.append((level, name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-actuators", action="store_true", help="加测舵机/电机")
    ap.add_argument("--i-confirm-wheels-off-ground", action="store_true",
                    help="确认车轮已离地（电机测试前提）")
    ap.add_argument("-c", "--config", default=os.path.join(BASE, "config.yaml"))
    args = ap.parse_args()

    print("=" * 60)
    print("赛前全面体检", time.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 60)

    # ---------- 1. 配置 ----------
    try:
        from config import load_config
        cfg = load_config(args.config)
        report(OK, "配置校验", args.config)
    except Exception as exc:
        report(FAIL, "配置校验", str(exc))
        sys.exit(1)

    # ---------- 1b. 控制参数合理性 ----------
    try:
        veh, spd, ctl = cfg["vehicle"], cfg["speed"], cfg["control"]
        problems = []
        if not (veh["steer_min_deg"] < ctl["center_deg"] < veh["steer_max_deg"]):
            problems.append(f"舵机中位 {ctl['center_deg']} 不在 [{veh['steer_min_deg']},{veh['steer_max_deg']}] 内")
        if veh["brake_pwm"] >= veh["neutral_pwm"]:
            problems.append("brake_pwm 应小于 neutral_pwm")
        if not (veh["neutral_pwm"] < spd["creep"] < spd["cruise"]):
            problems.append("速度链应为 neutral < creep < cruise")
        if float(veh["cmd_timeout_sec"]) > float(cfg["mission"]["perception_timeout_sec"]):
            problems.append("cmd_timeout 大于感知超时，停车响应会滞后")
        if problems:
            report(FAIL, "控制参数合理性", "; ".join(problems))
        else:
            report(OK, "控制参数合理性",
                   f"舵 {veh['steer_min_deg']}~{veh['steer_max_deg']}° 中位 {ctl['center_deg']}°  "
                   f"刹车 {veh['brake_pwm']} < 怠速 {veh['neutral_pwm']} < 蠕行 {spd['creep']} < 巡航 {spd['cruise']}")
    except Exception as exc:
        report(FAIL, "控制参数合理性", str(exc))

    # ---------- 2. 相机 ----------
    cam_cfg = cfg.get("camera", {})
    cap = None
    try:
        import cv2
        src = cam_cfg.get("device") or cam_cfg.get("source")
        if isinstance(src, str) and src.startswith("/dev"):
            cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        else:
            cap = cv2.VideoCapture(0)
        # 必须和 camera.py 一致设 MJPG：否则协商成 YUYV，USB2 带宽只够 ~5fps（假警报）
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.get("capture_width", 1280))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.get("capture_height", 720))
        n = 0
        t0 = time.monotonic()
        while n < 30 and time.monotonic() - t0 < 3.0:
            ret, _ = cap.read()
            n += ret
        dt = time.monotonic() - t0
        if n >= 25:
            report(OK, "相机取流", f"{n}帧/{dt:.2f}s ≈ {n/dt:.0f}fps")
        elif n > 0:
            report(WARN, "相机取流偏慢", f"{n}帧/{dt:.2f}s ≈ {n/dt:.0f}fps")
        else:
            report(FAIL, "相机取流", "一帧都读不到，检查 USB / 带宽")
    except Exception as exc:
        report(FAIL, "相机取流", str(exc))
    finally:
        if cap is not None:
            cap.release()

    # ---------- 3. 视觉管线合成图自检 ----------
    try:
        import cv2
        import numpy as np
        from vision.pipeline import VisionPipeline
        vcfg = dict(cfg["camera"])
        vcfg["lane_half_width_px"] = cfg["control"].get("lane_half_width_px", 96.0)
        vcfg.update(cfg.get("vision", {}) or {})
        vcfg["video_enable"] = False
        pipe = VisionPipeline(vcfg)
        # 合成"赛道"（按各检测器真实判据设计，改图前先看检测器阈值）：
        # - 挡板: barrier.py 要求蓝 H105-118/S150/V110、area>=500、cy>=0.15
        #   BGR(255,80,20) 的 H≈112 落在区间内
        # - 斑马线: crosswalk.py 要求 ROI(0.45~0.95h) 内 >=5 个白条、
        #   bw>=15/bh4~60/aspect 1.2~8、上下对齐 8%、总宽 >=20%w，
        #   且不能碰到车道线（会被拉成长条被 aspect 淘汰）
        # - 红灯: signal.py 要求暗环/圆形/白芯，位置 cy 0.02~0.68
        img = np.full((240, 320, 3), (60, 40, 40), np.uint8)  # 暗红底
        cv2.line(img, (70, 0), (90, 240), (255, 255, 255), 6)
        cv2.line(img, (240, 0), (260, 240), (255, 255, 255), 6)
        cv2.rectangle(img, (40, 140), (80, 190), (255, 80, 20), -1)      # 蓝挡板 H≈112
        for bx in (90, 122, 154, 186, 218):                              # 5 条斑马线白块
            cv2.rectangle(img, (bx, 170), (bx + 24, 178), (255, 255, 255), -1)
        cv2.rectangle(img, (100, 225), (200, 240), (60, 220, 235), -1)   # 黄胶带
        cv2.rectangle(img, (150, 25), (170, 45), (90, 90, 255), -1)      # 亮红灯
        cv2.circle(img, (160, 35), 6, (255, 255, 255), -1)               # 白芯
        p = pipe.process(img, time.monotonic())
        labels = set(p.detections.keys())
        expect = {"crosswalk", "barrier", "park_tape", "signal_red"}
        missing = expect - labels
        if not missing:
            report(OK, "视觉自检", f"检出 {sorted(labels)}  耗时 {pipe.last_total_ms:.0f}ms")
        else:
            report(FAIL, "视觉自检", f"缺 {sorted(missing)}，实得 {sorted(labels)}")
        pipe.close()
    except Exception as exc:
        report(FAIL, "视觉自检", str(exc))

    # ---------- 4. IMU ----------
    try:
        from sensor.imu import ImuReader
        import threading
        slot = type("S", (), {"publish": lambda self, v, t=None: None})()
        imu = ImuReader(cfg, slot, on_error=lambda *a: None)
        imu.start()
        time.sleep(1.2)
        imu.stop()
        state = getattr(imu, "last_state", None)
        if state is not None and hasattr(state, "yaw"):
            report(OK, "IMU 数据流", f"yaw={getattr(state,'yaw',0):.1f}")
        else:
            report(WARN, "IMU 数据流", "1.2s 内无数据，现场检查接线")
    except Exception as exc:
        report(WARN, "IMU 数据流", str(exc))

    # ---------- 5. 遥控端口 ----------
    try:
        port = int(cfg.get("network", {}).get("teleop_port", 9000))
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("0.0.0.0", port))
        s.close()
        report(OK, f"遥控端口 {port}", "可绑定")
    except OSError as exc:
        report(FAIL, "遥控端口", f"被占用？{exc}")

    # ---------- 6. 音频 ----------
    eng = shutil.which("espeak-ng")
    if cfg.get("audio", {}).get("enable", False):
        report(OK if eng else WARN, "音频 espeak-ng", "已安装" if eng else "未安装，播报任务会失败(+10s)")

    # ---------- 7. 磁盘 / 日志 ----------
    free_mb = shutil.disk_usage(BASE).free / 1e6
    report(OK if free_mb > 500 else WARN, "磁盘空间", f"{free_mb:.0f}MB 剩余")
    try:
        logdir = os.path.join(BASE, cfg.get("log", {}).get("dir", "./logs"))
        os.makedirs(logdir, exist_ok=True)
        tf = os.path.join(logdir, ".write_test")
        with open(tf, "w") as f:
            f.write("x")
        os.remove(tf)
        report(OK, "日志目录可写", logdir)
    except Exception as exc:
        report(FAIL, "日志目录可写", str(exc))

    # ---------- 7b. 发车链路仿真（纯逻辑，不碰硬件） ----------
    # 验证：挡板确认 -> 移走发车 -> 起步稳速段(creep) -> 正常巡航，
    # 以及挡板漏检时 3s 兜底发车。发车漂移的"起步稳速"就在这条链上。
    try:
        import types as _types
        from mission.state_machine import MissionStateMachine
        from common import Perception, Detection, LaneInfo, SignalState as _Sig

        def _det(**kw):
            base = dict(label="barrier", cx=0.5, cy=0.5, w=0.3, h=0.3,
                        area_ratio=0.06, distance_m=1.0, confidence=0.9)
            base.update(kw)
            return Detection(**base)

        def _perce(now, dets=None, lane=True):
            return Perception(stamp=now, lane=LaneInfo(valid=lane, error_px=0.0),
                              detections=dets or {}, signal=_Sig(), healthy=True)

        sm = MissionStateMachine(cfg, audio=None)
        sm.reset(0.0)
        t, launched_at, stabilized = 0.0, None, False
        while t < 6.0:
            if t < 1.0:
                dets = {"barrier": _det()}
            else:
                dets = {}
            out = sm.step(t, "AUTO", _perce(t, dets))
            if out.note == "launch" and launched_at is None:
                launched_at = t
            if out.note == "launch_stabilize":
                stabilized = True
            t += 0.02
        if launched_at is None:
            report(FAIL, "发车链路仿真", "6s 内未发车——挡板状态/兜底配置有问题")
        else:
            detail = f"{launched_at:.1f}s 发车" + ("，起步稳速段生效" if stabilized else "，未走起步稳速段!")
            report(OK if (launched_at < 4.0 and stabilized) else WARN, "发车链路仿真", detail)
    except Exception as exc:
        report(FAIL, "发车链路仿真", str(exc))

    # ---------- 8. 执行器（可选） ----------
    if args.with_actuators:
        if not args.i_confirm_wheels_off_ground:
            report(WARN, "舵机/电机测试", "跳过：需 --i-confirm-wheels-off-ground 且垫起车轮")
        else:
            try:
                from control.pwm import PwmActuator
                act = PwmActuator(cfg, dry_run=False)
                cd = float(cfg["control"]["center_deg"])
                print("  ... 舵机中位 1s")
                act.apply(cd, 0, 2); time.sleep(1.0)
                print("  ... 舵机左满舵 0.8s")
                act.apply(float(cfg["vehicle"]["steer_max_deg"]), 0, 2); time.sleep(0.8)
                print("  ... 舵机右满舵 0.8s")
                act.apply(float(cfg["vehicle"]["steer_min_deg"]), 0, 2); time.sleep(0.8)
                act.apply(cd, 0, 2)
                print("  ... 电机蠕行 0.5s -> 刹车")
                act.apply(cd, float(cfg["speed"]["creep"]), 1); time.sleep(0.5)
                act.brake()
                act.close()
                report(OK, "舵机行程 + 电机转动/刹车", "目视确认方向和行程是否正确")
            except Exception as exc:
                report(FAIL, "执行器测试", str(exc))

    # ---------- 汇总 ----------
    n_fail = sum(1 for lv, _ in results if lv == FAIL)
    n_warn = sum(1 for lv, _ in results if lv == WARN)
    print("=" * 60)
    print(f"体检完成：{len(results)-n_fail-n_warn} 通过 / {n_warn} 警告 / {n_fail} 失败")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
