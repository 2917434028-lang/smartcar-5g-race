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
# ⚠️ 硬件参数
# ==========================================
SERVO_CENTER = 1475000  
MOTOR_NEUTRAL = 1500000 
PWM_FORWARD = 1600000   # 巡航
PWM_SLOW    = 1545000   # 蠕行
PWM_BRAKE   = 1400000   # 刹车 (只刹不退)

# 提前触发阈值
RATIO_SLOW = 0.15       # 看到就减速
RATIO_STOP = 0.30       # 提前刹车 (之前是0.40，改回0.30)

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

def init_pwm():
    print("🔧 初始化 PWM...")
    for ch in [0, 1]:
        os.system(f"echo 20000000 > {PWM_CHIP}/pwm{ch}/period")
        os.system(f"echo 1 > {PWM_CHIP}/pwm{ch}/enable")
    write_pwm(0, SERVO_CENTER)
    write_pwm(1, MOTOR_NEUTRAL)
    print("✅ 电调中位就绪，等待 2 秒解锁...")
    time.sleep(2)
    
    # 🔥 强制给一次前进，告诉电调我要走了
    write_pwm(1, PWM_FORWARD)
    time.sleep(0.2)

def main():
    global is_running
    
    print("🎥 打开摄像头...")
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    if not cap.isOpened(): cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 摄像头打不开")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    init_pwm()
    threading.Thread(target=keyboard_listener, daemon=True).start()
    
    state = "CRUISE"
    frames = 0
    stop_start_time = 0
    
    print("\n🏎️ 基础保底版发车！按 'q' 退出。")
    print("-" * 70)
    
    try:
        while is_running:
            ret, frame = cap.read()
            if not ret: continue
                
            frames += 1
            
            # 找黑框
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

            # 状态机逻辑
            target_pwm = PWM_FORWARD
            if state == "CRUISE":
                if best_ratio >= RATIO_SLOW:
                    state = "SLOW"
                    print(f"\n⚠️ 帧:{frames} 比例:{best_ratio:.2f} 进入减速区")
            elif state == "SLOW":
                target_pwm = PWM_SLOW
                if best_ratio >= RATIO_STOP:
                    state = "STOP"
                    stop_start_time = time.time()
                    print(f"\n🚨 帧:{frames} 比例:{best_ratio:.2f} 触发急刹！")
            elif state == "STOP":
                target_pwm = PWM_BRAKE
                elapsed = time.time() - stop_start_time
                
                # 0.5 秒后强制空挡，防倒车
                if elapsed > 0.5:
                    target_pwm = MOTOR_NEUTRAL
                    
                # 停 2 秒强制放行
                if elapsed > 2.0:
                    state = "PASS"
                    print(f"\n🟢 停车 2 秒，强制放行...")
            elif state == "PASS":
                target_pwm = PWM_SLOW
                if best_ratio < RATIO_SLOW / 2:
                    state = "CRUISE"

            # 发送执行
            write_pwm(0, current_servo)
            write_pwm(1, target_pwm)
            
            if frames % 10 == 0:
                print(f"👀 状态:{state:<6} | PWM:{target_pwm:<8} | 比例:{best_ratio:.3f}", flush=True)
                
    except KeyboardInterrupt:
        print("\n🛑 退出！")
    finally:
        is_running = False
        write_pwm(1, MOTOR_NEUTRAL)
        time.sleep(0.2)
        os.system(f"echo 0 > {PWM_CHIP}/pwm1/enable")
        os.system(f"echo 0 > {PWM_CHIP}/pwm0/enable")
        cap.release()
        print("✅ 已完全停车。")

if __name__ == "__main__":
    main()
