#!/usr/bin/env python3
import cv2
import numpy as np
import os
import sys
import time
import tty
import termios
import select
import threading
from datetime import datetime

if os.geteuid() != 0:
    os.execvp("sudo", ["sudo", sys.executable] + sys.argv)

# ==========================================
# ⚠️ 物理刹车参数微调
# ==========================================
SERVO_CENTER = 1475000  
MOTOR_NEUTRAL = 1500000 
PWM_FORWARD = 1600000   
PWM_SLOW    = 1545000   
# 🔥 刹车力度：调到 1350000（重刹，且一般不触发倒车断电）
PWM_BRAKE   = 1350000   

# 🔥 距离触发大改：提前预判！
RATIO_STOP = 0.40       # 从 0.30 提前到 0.40，框稍微大一点就刹死
RATIO_SLOW = 0.20       # 从 0.15 提前到 0.20，早早开始减速

PWM_CHIP = "/sys/class/pwm/pwmchip0"

current_servo = SERVO_CENTER
is_running = True

def write_pwm(ch, us):
    try:
        with open(f"{PWM_CHIP}/pwm{ch}/duty_cycle", "w") as f:
            f.write(str(us))
    except: pass

def keyboard_listener():
    global is_running
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while is_running:
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if r:
                key = sys.stdin.read(1).lower()
                if key == 'q':
                    is_running = False
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

def main():
    global is_running
    
    # 强制使用之前找到的 XWF 摄像头 (video2)
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    if not cap.isOpened(): cap = cv2.VideoCapture(0)
    if not cap.isOpened(): return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 降低分辨率保帧率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("🔧 初始化 PWM...")
    for ch in [0, 1]:
        os.system(f"echo 20000000 > {PWM_CHIP}/pwm{ch}/period")
        os.system(f"echo 1 > {PWM_CHIP}/pwm{ch}/enable")
    write_pwm(0, SERVO_CENTER)
    write_pwm(1, MOTOR_NEUTRAL)
    print("✅ 电调就绪，等待 2 秒解锁...")
    time.sleep(2)

    threading.Thread(target=keyboard_listener, daemon=True).start()
    print("\n🏎️ 视觉急刹 V2 发车！按 'q' 退出。")
    print("-" * 70)

    state = "CRUISE"
    last_pwm = 0
    frames = 0
    stop_start_time = 0

    try:
        while is_running:
            ret, frame = cap.read()
            if not ret: continue
            
            frames += 1
            
            # --- 简化视觉 ---
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 65, 255, cv2.THRESH_BINARY_INV)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            best_ratio = 0.0
            for cnt in cnts:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                if bw > w * 0.015 and bh > 10:
                    aspect = bw / float(bh)
                    if 1.8 < aspect < 4.8:
                        best_ratio = max(best_ratio, bw / float(w))

            # --- 状态机 ---
            target_pwm = PWM_FORWARD
            if state == "CRUISE":
                if best_ratio >= RATIO_SLOW:
                    state = "SLOW"
                    print(f"\n🟡 [帧 {frames}] 进入减速区，比例: {best_ratio:.2f}")
            elif state == "SLOW":
                target_pwm = PWM_SLOW
                if best_ratio >= RATIO_STOP:
                    state = "STOP"
                    stop_start_time = time.time()
                    print(f"\n🔴 [帧 {frames}] 触发急刹！比例: {best_ratio:.2f}")
            elif state == "STOP":
                target_pwm = PWM_BRAKE
                # 只要刹车超过 3 秒，就解除（防死锁）
                if time.time() - stop_start_time > 3.0:
                    state = "PASS"
                    print(f"\n🟢 刹车超时，强制放行...")
            elif state == "PASS":
                target_pwm = PWM_SLOW
                # 一旦比例变小（车退出了视线），恢复巡航
                if best_ratio < RATIO_SLOW / 2:
                    state = "CRUISE"

            # --- 暴力锁死刹车 ---
            write_pwm(0, current_servo)
            
            # 如果是在 STOP 状态，每一帧都强行写刹车，绝不让电调回中位！
            if state == "STOP":
                write_pwm(1, PWM_BRAKE)
            elif target_pwm != last_pwm:
                write_pwm(1, target_pwm)
            last_pwm = target_pwm

            # 每 10 帧打一次日志
            if frames % 10 == 0:
                print(f"👀 状态:{state:<6} | PWM:{target_pwm:<8} | 视觉比例:{best_ratio:.3f}", flush=True)

    except KeyboardInterrupt:
        pass
    finally:
        is_running = False
        print("\n🛑 安全刹车退出...")
        for _ in range(10):
            write_pwm(1, PWM_BRAKE)
            time.sleep(0.02)
        write_pwm(1, MOTOR_NEUTRAL)
        os.system(f"echo 0 > {PWM_CHIP}/pwm1/enable")
        os.system(f"echo 0 > {PWM_CHIP}/pwm0/enable")
        cap.release()
        print("✅ 已退出。")

if __name__ == "__main__":
    main()
