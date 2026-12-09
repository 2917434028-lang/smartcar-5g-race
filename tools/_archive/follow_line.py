#!/usr/bin/env python3
"""纯巡线调试/运行工具（直写底层PWM修复+平滑丢线版）"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from control.pd import PDController
from vision.track import TrackDetector, draw

# ==========================================
# 🏆 终极硬件控制（底层直写 sysfs）
# ==========================================
PWM_CHIP = "/sys/class/pwm/pwmchip0"

def write_sysfs(path, value):
    try:
        with open(os.path.join(PWM_CHIP, path), "w") as f:
            f.write(str(value))
    except Exception:
        pass

def init_pwm():
    for ch in [0, 1]:
        if not os.path.exists(f"{PWM_CHIP}/pwm{ch}"):
            try: write_sysfs("export", ch)
            except: pass
        write_sysfs(f"pwm{ch}/period", 20000000) # 50Hz
        write_sysfs(f"pwm{ch}/enable", 0)
    
    # 初始防飞车：连续压死刹车和居中
    for _ in range(5):
        write_sysfs("pwm0/duty_cycle", 1500000) # 舵机中位 1500us
        write_sysfs("pwm1/duty_cycle", 1510000) # 电调空挡 1510us
        time.sleep(0.1)
    write_sysfs("pwm0/enable", 1)
    write_sysfs("pwm1/enable", 1)

def set_servo(us):
    write_sysfs("pwm0/duty_cycle", int(us))

def set_motor(us):
    write_sysfs("pwm1/duty_cycle", int(us))

def stop_motor():
    # 极限刹车 1380us，稍作停留后回空挡 1510us
    set_motor(1380000)
    time.sleep(0.1)
    set_motor(1510000)

# ==========================================

def _open_source(args, cfg):
    """修复视频读取和摄像头打开的语法错误"""
    src = args.video
    if src:
        if isinstance(src, str) and src.isdigit():
            cap = cv2.VideoCapture(int(src))
        else:
            cap = cv2.VideoCapture(src)
        return cap, None
    
    # 默认使用 config 里的相机
    cam = cfg["camera"]
    cap = cv2.VideoCapture(str(cam["device"]), cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*str(cam.get("fourcc", "MJPG"))[:4]))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam.get("capture_width", 1280)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam.get("capture_height", 720)))
    cap.set(cv2.CAP_PROP_FPS, int(cam.get("fps", 30)))
    return cap, cam


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="纯巡线调试工具")
    ap.add_argument("-c", "--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--video", help="图片或视频文件；不给则用 config 里的相机")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--save", default="", help="调试图保存目录（默认 logs/follow_<时间>）")
    ap.add_argument("--drive", action="store_true", help="真正输出 PWM 沿线行驶")
    ap.add_argument("--wheels-up", action="store_true", help="确认驱动轮离地（--drive 必填）")
    ap.add_argument("--lane-width", type=float, default=None, help="期望车道宽（像素）")
    ap.add_argument("--thresh-c", type=float, default=16.0)
    ap.add_argument("--white-v", type=int, default=150)
    ap.add_argument("--no-geometry", action="store_true", help="关闭左右边界平行校验")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    w_proc = int(cfg["camera"]["width"])
    h_proc = int(cfg["camera"]["height"])
    lane_w = args.lane_width or float(cfg["control"].get("lane_half_width_px", 96)) * 2

    det = TrackDetector(
        width=w_proc, height=h_proc,
        half_width_px=float(cfg["control"].get("lane_half_width_px", 96)),
        lane_width_px=lane_w,
        thresh_c=args.thresh_c,
        white_v=args.white_v,
        geometry_check=not args.no_geometry,
    )

    if args.drive and not args.wheels_up:
        print("拒绝执行：--drive 必须同时加 --wheels-up（确认驱动轮离地）", file=sys.stderr)
        return 2

    cap, cam = _open_source(args, cfg)
    if cap is None or not cap.isOpened():
        print("打不开视频源", file=sys.stderr)
        return 2

    save_dir = args.save or os.path.join(
        ROOT, "logs", "follow_" + time.strftime("%Y%m%d_%H%M%S")
    )
    os.makedirs(save_dir, exist_ok=True)

    pd = None
    if args.drive:
        init_pwm()
        pd = PDController(
            kp=float(cfg["control"]["kp"]),
            kd=float(cfg["control"]["kd"]),
            center_deg=float(cfg["control"]["center_deg"]),
            error_limit_px=float(cfg["control"]["error_limit_px"]),
            steer_rate_deg_s=float(cfg["control"]["steer_rate_deg_s"]),
            steer_min_deg=float(cfg["vehicle"]["steer_min_deg"]),
            steer_max_deg=float(cfg["vehicle"]["steer_max_deg"]),
        )
        print(">>> 驱动模式：直写底层PWM (中位1500, 前进1590, 刹车1380) <<<")
    else:
        print("只看不跑：不会输出 PWM")

    print(f"调试图目录: {save_dir}   处理分辨率: {w_proc}x{h_proc}   期望车道宽: {lane_w:.0f}px")

    t0 = time.monotonic()
    last_print = 0.0
    last_save = 0.0
    last_t = time.monotonic()
    frames = 0
    valid_cnt = 0
    
    # 丢线保护计时器
    last_valid_time = time.monotonic()
    last_valid_steer = 1500000 # 记住最后一次转向

    try:
        while time.monotonic() - t0 < args.seconds:
            ok, frame = cap.read()
            if not ok or frame is None:
                if args.video: break
                time.sleep(0.05)
                continue
            frames += 1
            now = time.monotonic()
            dt = max(1e-3, now - last_t)
            last_t = now

            small = cv2.resize(frame, (w_proc, h_proc), interpolation=cv2.INTER_AREA)
            
            info = det.detect(small)
            valid_cnt += int(info.valid)

            # ==========================================
            # 核心：底层直写（毫秒级响应 + 丢线平滑）
            # ==========================================
            if args.drive and pd is not None:
                if info.valid:
                    last_valid_time = now
                    # 1. 视觉识别到线，计算转向
                    steer_deg = pd.update(info.error_px, dt)
                    # 将角度转为微秒 (1500us 为 111度，每度 11.1us)
                    servo_us = 1500000 + (steer_deg - 111.0) * 11100
                    last_valid_steer = servo_us
                    
                    set_servo(servo_us)
                    set_motor(1590000) # 前进 1590us
                else:
                    lost_time = now - last_valid_time
                    if lost_time < 0.5:
                        # 丢线 0.5 秒内：保持上一次的转向，电机给空挡滑行（不猛刹）
                        set_servo(last_valid_steer)
                        set_motor(1510000) 
                    else:
                        # 丢线超过 0.5 秒：强制刹车回正
                        set_servo(1500000) 
                        stop_motor() 

            # --- 调试打印 ---
            if now - last_print >= 0.2:
                last_print = now
                fps = frames / max(1e-3, now - t0)
                steer_txt = f" steer={pd.steer_deg:5.1f}" if pd is not None else ""
                print(
                    f"[{now - t0:5.1f}s] valid={info.valid!s:5} err={info.error_px:+7.1f} "
                    f"conf={info.confidence:.2f} w={info.width_px:5.1f} k={info.curvature:+.4f} "
                    f"{info.reason:<8}{steer_txt} fps={fps:4.1f}"
                )

            # --- 调试存图 ---
            if now - last_save >= 0.5:
                last_save = now
                vis = draw(small, info)
                # 获取掩码并拼接
                mask = det._mask(small)[int(round(det.roi_top * h_proc)):]
                mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                
                # 确保 mask 缩放后高度等于 (h_proc - mask.shape[0])
                target_h = h_proc - mask.shape[0]
                if target_h > 0:
                    mask_resized = cv2.resize(mask_bgr, (w_proc, target_h))
                    combo = np.vstack([vis, mask_resized])
                else:
                    combo = vis
                    
                cv2.putText(combo, f"{now - t0:6.2f}s", (w_proc - 60, 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imwrite(os.path.join(save_dir, f"{frames:05d}.jpg"), combo)
                
    except KeyboardInterrupt:
        print("\n中断")
    finally:
        cap.release()
        if args.drive:
            stop_motor()

    rate = valid_cnt / max(1, frames)
    print(f"\n共 {frames} 帧，有效 {valid_cnt} 帧（{rate:.0%}），调试图在 {save_dir}")
    if rate < 0.8:
        print("有效率偏低：先看调试图里的掩码，再调 --thresh-c / --white-v / --lane-width")
    return 0


if __name__ == "__main__":
    sys.exit(main())