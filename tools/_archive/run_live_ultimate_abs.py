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

if os.geteuid() != 0:
    os.execvp("sudo", ["sudo", sys.executable] + sys.argv)

# ==========================================
# ⚠️ 极限防冲线参数
# ==========================================
SERVO_CENTER = 1475000  
MOTOR_NEUTRAL = 1500000 
PWM_FORWARD = 1600000   
PWM_SLOW    = 1520000   # 极慢的蠕行速度，比怠速快一点点

# 刹车参数
PWM_BRAKE   = 1400000   # 给到 1400 的猛刹车力

# 🔥 距离触发大改：极其保守，老远就开始准备
RATIO_SLOW = 0.12       # 从 0.20 降到 0.12
RATIO_STOP = 0.35       # 从 0.45 降到 0.35，只要框够大立刻刹！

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
    
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    if not cap.isOpened(): cap = cv2.VideoCapture(0)
    if not cap.isOpened(): return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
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
    print("\n🏎️ 极限防冲线 ABS 点刹版发车！按 'q' 退出。")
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
            
            # 视觉逻辑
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

            # 状态机
            target_pwm = PWM_FORWARD
            if state == "CRUISE":
                if best_ratio >= RATIO_SLOW:
                    state = "SLOW"
                    print(f"\n🟡 [帧 {frames}] 提前进入减速区，比例: {best_ratio:.2f}")
            elif state == "SLOW":
                target_pwm = PWM_SLOW
                if best_ratio >= RATIO_STOP:
                    state = "STOP"
                    stop_start_time = time.time()
                    print(f"\n🔴 [帧 {frames}] 触发提前急刹！比例: {best_ratio:.2f}")
            elif state == "STOP":
                # 🔥 ABS 点刹逻辑
                time_in_stop = time.time() - stop_start_time
                
                if time_in_stop < 1.0:
                    # 前 1 秒，高频点刹：刹 0.05秒，放 0.05秒
                    cycle = int(time_in_stop * 10) # 每 0.1s 一个周期
                    if cycle % 2 == 0:
                        target_pwm = PWM_BRAKE
                    else:
                        target_pwm = MOTOR_NEUTRAL
                else:
                    # 1秒后，完全回中位，靠机械阻力停住，绝对不溜车
                    target_pwm = MOTOR_NEUTRAL
                
                # 停 3 秒后强行放行（防死锁）
                if time_in_stop > 3.0:
                    state = "PASS"
                    print(f"\n🟢 刹车超时，强制放行...")
            elif state == "PASS":
                target_pwm = PWM_SLOW
                if best_ratio < RATIO_SLOW / 2:
                    state = "CRUISE"

            # 发送指令
            write_pwm(0, current_servo)
            
            if state == "STOP":
                write_pwm(1, target_pwm)
            elif target_pwm != last_pwm:
                write_pwm(1, target_pwm)
            last_pwm = target_pwm

            if frames % 10 == 0:
                print(f"👀 状态:{state:<6} | PWM:{target_pwm:<8} | 视觉比例:{best_ratio:.3f}", flush=True)

    except KeyboardInterrupt:
        pass
    finally:
        is_running = False
        print("\n🛑 安全退出...")
        for _ in range(5):
            write_pwm(1, PWM_BRAKE)
            time.sleep(0.02)
        write_pwm(1, MOTOR_NEUTRAL)
        os.system(f"echo 0 > {PWM_CHIP}/pwm1/enable")
        os.system(f"echo 0 > {PWM_CHIP}/pwm0/enable")
        cap.release()
        print("✅ 已退出。")

if __name__ == "__main__":
    main()
