#!/usr/bin/env python3
"""纯巡线调试/运行工具（去影子+直线检测掩码版）"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import yaml

from control.pd import PDController
from vision.track import TrackDetector

# ==========================================
# 🏆 终极硬件控制函数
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
    
    for _ in range(5):
        write_sysfs("pwm0/duty_cycle", 1500000) # 舵机中位
        write_sysfs("pwm1/duty_cycle", 1510000) # 电调空挡
        time.sleep(0.1)
        
    write_sysfs("pwm0/enable", 1)
    write_sysfs("pwm1/enable", 1)

def set_motor(us):
    write_sysfs("pwm1/duty_cycle", int(us))

def set_servo(us):
    write_sysfs("pwm0/duty_cycle", int(us))

def stop_motor():
    set_motor(1510000)
    write_sysfs("pwm1/enable", 0)
    write_sysfs("pwm0/enable", 0)

# ==========================================
# 🔥 自定义画线函数
# ==========================================
def custom_draw(img, info):
    vis = img.copy()
    
    # 画 ROI 提示线 (避开天空，底边稍微抬升避开车头)
    roi_y = int(img.shape[0] * 0.40)
    roi_b = int(img.shape[0] * 0.85)
    cv2.line(vis, (0, roi_y), (img.shape[1], roi_y), (0, 255, 0), 1)
    cv2.line(vis, (0, roi_b), (img.shape[1], roi_b), (0, 255, 0), 1)
    
    valid = getattr(info, 'valid', False)
    if valid:
        cx = int(getattr(info, 'center_px', img.shape[1]//2))
        err_val = getattr(info, 'error_px', 0.0)
        cv2.line(vis, (cx, img.shape[0]), (cx, img.shape[0]-30), (0,0,255), 2)
        cv2.putText(vis, f"err:{err_val:.0f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
    else:
        cv2.putText(vis, "LANE LOST", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
    return vis

# ==========================================
# 🚀 新掩码算法：极宽容忍 + 竖向形态学连接
# ==========================================
def generate_better_mask(img):
    h, w = img.shape[:2]
    mask_final = np.zeros((h, w), dtype=np.uint8)
    
    # 1. ROI 裁剪
    roi_top = int(h * 0.40)
    roi_bottom = int(h * 0.85)
    roi_img = img[roi_top:roi_bottom, 0:w]
    
    # 2. 放宽的 HSV 提取
    hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
    # V 降到了 110，S 放宽到了 100，抵抗光照突变
    lower_white = np.array([0, 0, 110])
    upper_white = np.array([180, 100, 255])
    white_mask = cv2.inRange(hsv, lower_white, upper_white)
    
    # 3. 竖向长条形闭运算：把远处断断续续的虚线直接连成实线，而不是腐蚀掉
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15)) 
    clean_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel_close)
    
    # 4. 轮廓过滤：剔除横向干扰线和面积太小的噪点
    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_mask = np.zeros_like(clean_mask)
    
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        # 宽大于高的 3 倍视为干扰，面积小于 20 视为噪点
        if cw > ch * 3.0 or area < 20:
            continue
        cv2.drawContours(final_mask, [cnt], -1, 255, -1)
        
    mask_final[roi_top:roi_bottom, 0:w] = final_mask
    return mask_final

def _open_source(args, cfg):
    if args.video:
        return cv2.VideoCapture(args.video), None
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
    ap.add_argument("--save", default="", help="调试图保存目录")
    ap.add_argument("--drive", action="store_true", help="真正输出 PWM 沿线行驶")
    ap.add_argument("--wheels-up", action="store_true", help="确认驱动轮离地")
    ap.add_argument("--lane-width", type=float, default=None, help="期望车道宽")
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

    save_dir = args.save or os.path.join(ROOT, "logs", "follow_" + time.strftime("%Y%m%d_%H%M%S"))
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
        print(">>> 驱动模式：直写底层PWM <<<")
    else:
        print("只看不跑：不会输出 PWM")

    print(f"调试图目录: {save_dir}   分辨率: {w_proc}x{h_proc}   期望车道宽: {lane_w:.0f}px")

    t0 = time.monotonic()
    last_print = 0.0
    last_save = 0.0
    last_t = time.monotonic()
    frames = 0
    valid_cnt = 0
    
    # 丢线记忆状态
    lost_cnt = 0
    max_lost_frames = 15
    last_valid_steer = float(cfg["control"]["center_deg"])
    last_valid_err = 0.0

    try:
        while time.monotonic() - t0 < args.seconds:
            ok, frame = cap.read()
            if not ok or frame is None:
                if args.video:
                    break
                time.sleep(0.05)
                continue
            frames += 1
            now = time.monotonic()
            dt = max(1e-3, now - last_t)
            last_t = now

            small = cv2.resize(frame, (w_proc, h_proc), interpolation=cv2.INTER_AREA)
            
            # 提取掩码并喂给底层
            mask_gray = generate_better_mask(small)
            mask_bgr = cv2.cvtColor(mask_gray, cv2.COLOR_GRAY2BGR)
            info = det.detect(mask_bgr)
            
            if info.valid:
                valid_cnt += 1
                lost_cnt = 0
                last_valid_err = getattr(info, 'error_px', 0.0)
            else:
                lost_cnt += 1

            if args.drive and pd is not None:
                if info.valid or lost_cnt < max_lost_frames:
                    if info.valid:
                        steer_deg = pd.update(last_valid_err, dt)
                        last_valid_steer = steer_deg
                        target_speed_us = 1590000
                    else:
                        steer_deg = last_valid_steer * 0.95 + pd.center_deg * 0.05
                        last_valid_steer = steer_deg
                        target_speed_us = 1550000
                    
                    servo_us = 1500000 + (steer_deg - 111.0) * 11100
                    servo_us = max(1050000, min(1950000, servo_us))
                    set_servo(servo_us)
                    set_motor(target_speed_us)
                else:
                    set_servo(1500000)
                    set_motor(1510000)

            if now - last_print >= 0.2:
                last_print = now
                fps = frames / max(1e-3, now - t0)
                steer_txt = f" steer={last_valid_steer:5.1f}" if pd is not None else ""
                err_val = getattr(info, 'error_px', 0.0)
                print(f"[{now - t0:5.1f}s] valid={info.valid!s:5} err={err_val:+7.1f}{steer_txt} lost={lost_cnt:2d} fps={fps:4.1f}")

            if now - last_save >= 0.5:
                last_save = now
                vis = custom_draw(small, info)
                combo = np.vstack([vis, mask_bgr])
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
    return 0

if __name__ == "__main__":
    sys.exit(main())