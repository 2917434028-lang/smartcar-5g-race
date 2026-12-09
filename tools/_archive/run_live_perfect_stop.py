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
# ⚠️ 调试参数区
# ==========================================
SERVO_CENTER = 1475000  
MOTOR_NEUTRAL = 1500000 
PWM_FORWARD = 1600000   # 巡航
PWM_SLOW    = 1545000   # 蠕行
PWM_BRAKE   = 1400000   # 刹车 (只刹0.8秒，绝不倒车)

# 触发阈值
RATIO_SLOW = 0.18       # 看到灯变大就开始减速
RATIO_STOP = 0.32       # 到了盲停线，直接触发重刹

PWM_CHIP = "/sys/class/pwm/pwmchip0"

current_servo = SERVO_CENTER
is_running = True

def write_pwm(ch, us):
    try:
        with open(f"{PWM_CHIP}/pwm{ch}/duty_cycle", "w") as f:
            f.write(str(us))
    except: pass

def keyboard_listener():
    global is_running, current_servo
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
                elif key == 'a':
                    current_servo += 5000
                elif key == 'd':
                    current_servo -= 5000
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

def main():
    global is_running, current_servo
    
    # 强制找摄像头，防卡死
    print("🔍 尝试打开摄像头...")
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    if not cap.isOpened(): cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 摄像头打不开")
        return
        
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print("🔧 初始化 PWM...")
    for ch in [0, 1]:
        os.system(f"echo 20000000 > {PWM_CHIP}/pwm{ch}/period")
        os.system(f"echo 1 > {PWM_CHIP}/pwm{ch}/enable")
    write_pwm(0, SERVO_CENTER)
    write_pwm(1, MOTOR_NEUTRAL)
    print("✅ 电调就绪，等待 2 秒解锁...")
    time.sleep(2)

    threading.Thread(target=keyboard_listener, daemon=True).start()
    print("\n🏎️ 终极防冲线版发车！按 'q' 退出。")
    print("-" * 70)

    state = "CRUISE"
    frames = 0
    stop_start_time = 0
    
    try:
        while is_running:
            ret, frame = cap.read()
            if not ret: continue
            
            frames += 1
            
            # 视觉检测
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
                    print(f"\n🟡 [帧 {frames}] 减速区，比例: {best_ratio:.2f}")
            elif state == "SLOW":
                target_pwm = PWM_SLOW
                if best_ratio >= RATIO_STOP:
                    state = "STOP"
                    stop_start_time = time.time()
                    print(f"\n🔴 [帧 {frames}] 急刹触发！比例: {best_ratio:.2f}")
            elif state == "STOP":
                # 🔥 核心刹车逻辑：大力金刚开始！
                elapsed = time.time() - stop_start_time
                
                if elapsed < 0.8:
                    # 前 0.8 秒，死死踩住刹车，利用反向阻力拖停
                    target_pwm = PWM_BRAKE
                else:
                    # 0.8 秒后，不管停没停住，立刻回中位（拉手刹）
                    # 防止电调觉得你要倒车！
                    target_pwm = MOTOR_NEUTRAL
                    
                # 停 3 秒后，准备放行
                if elapsed > 3.0:
                    state = "PASS"
                    print(f"\n🟢 刹车完成，准备放行...")
            elif state == "PASS":
                target_pwm = PWM_SLOW
                if best_ratio < RATIO_SLOW / 2:
                    state = "CRUISE"

            # 发给硬件
            write_pwm(0, current_servo)
            write_pwm(1, target_pwm)

            if frames % 10 == 0:
                print(f"👀 状态:{state:<6} | PWM:{target_pwm:<8} | 比例:{best_ratio:.3f}", flush=True)

    except KeyboardInterrupt:
        pass
    finally:
        is_running = False
        print("\n🛑 正在安全刹车退出...")
        # 退出时，只重刹一下马上回中位
        write_pwm(1, PWM_BRAKE)
        time.sleep(0.3)
        write_pwm(1, MOTOR_NEUTRAL)
        time.sleep(0.2)
        os.system(f"echo 0 > {PWM_CHIP}/pwm1/enable")
        os.system(f"echo 0 > {PWM_CHIP}/pwm0/enable")
        cap.release()
        print("✅ 已退出。")

if __name__ == "__main__":
    main()
