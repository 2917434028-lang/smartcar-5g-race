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
# ⚠️ 终极暴力参数 (已提前触发)
# ==========================================
SERVO_CENTER = 1475000  
MOTOR_NEUTRAL = 1500000 
PWM_FORWARD = 1600000       # 巡航
PWM_REVERSE_BRAKE = 1000000 # 反转急刹 (拉爆)
REVERSE_SEC = 1.2           # 反转持续时间 (缩短防倒车)

# 🔥 核心修改：提前触发！从 0.38 降到 0.30
RATIO_STOP = 0.30       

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
    for ch in [0, 1]:
        os.system(f"echo 20000000 > {PWM_CHIP}/pwm{ch}/period")
        os.system(f"echo 1 > {PWM_CHIP}/pwm{ch}/enable")
    write_pwm(0, SERVO_CENTER)
    write_pwm(1, MOTOR_NEUTRAL)
    print("✅ 电调就绪，等待 2 秒解锁...")
    time.sleep(2)
    write_pwm(1, PWM_FORWARD) # 强制给油防死机
    time.sleep(0.2)

def main():
    global is_running
    
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    if not cap.isOpened(): cap = cv2.VideoCapture(0)
    if not cap.isOpened(): return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    out_dir = "/home/pi/5G/logs/debug"
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(out_dir, f"early_estop_{ts}.mp4")
    video_out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    print(f"🎥 录像准备就绪: {out_path}")

    init_pwm()
    threading.Thread(target=keyboard_listener, daemon=True).start()
    
    state = "CRUISE"
    frames = 0
    stop_start_time = 0
    
    print("\n🏎️ 提前急刹版发车！按 'q' 退出。")
    print("-" * 70)
    
    try:
        while is_running:
            ret, frame = cap.read()
            if not ret: continue
            frames += 1
            
            # 找黑框
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            _, mask = cv2.threshold(gray, 65, 255, cv2.THRESH_BINARY_INV)
            
            mask_roi = np.zeros_like(mask)
            mask_roi[0:int(h * 0.7), int(w * 0.15):int(w * 0.85)] = 255
            mask = cv2.bitwise_and(mask, mask_roi)
            
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            best_ratio = 0.0
            best_box = None
            for cnt in cnts:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                ratio = bw / float(w)
                # 过滤过大的遮挡物
                if 0.02 < ratio < 0.60 and bh > 15: 
                    aspect = bw / float(bh)
                    if 1.5 < aspect < 5.0: 
                        area = cv2.contourArea(cnt)
                        if area / float(bw * bh) > 0.5:
                            if ratio > best_ratio:
                                best_ratio = ratio
                                best_box = (bx, by, bw, bh)

            # 状态机
            target_pwm = PWM_FORWARD
            
            if state == "CRUISE":
                if best_ratio >= RATIO_STOP:
                    state = "STOP"
                    stop_start_time = time.time()
                    print(f"\n🚨🚨🚨 [提前反转急刹] 帧:{frames} 比例:{best_ratio:.2f}，拉爆 1.2s！\n")
                    
            elif state == "STOP":
                elapsed = time.time() - stop_start_time
                
                if elapsed < REVERSE_SEC:
                    target_pwm = PWM_REVERSE_BRAKE
                else:
                    target_pwm = MOTOR_NEUTRAL
                    
                if elapsed > 3.0: # 停车 3 秒后放行
                    state = "PASS"
                    stop_start_time = time.time()
                    print(f"\n🟢 [放行] 刹车完成，准备通行...\n")
                    
            elif state == "PASS":
                target_pwm = MOTOR_NEUTRAL # 或者给个很慢的速度
                if time.time() - stop_start_time > 2.0:
                    state = "CRUISE"

            # 发送底层
            write_pwm(0, current_servo)
            write_pwm(1, target_pwm)

            # 画图与保存录像
            vis = frame.copy()
            if best_box:
                bx, by, bw, bh = best_box
                box_color = (0, 255, 0)
                if state == "STOP": box_color = (0, 0, 255)
                cv2.rectangle(vis, (bx, by), (bx+bw, by+bh), box_color, 2)
                cv2.putText(vis, f"{best_ratio:.2f}", (bx, by-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)
            
            cv2.putText(vis, f"STATE: {state} | PWM: {target_pwm} | Ratio: {best_ratio:.2f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if state=="STOP" else (0, 255, 0), 2)
            video_out.write(vis)

            if frames % 10 == 0:
                print(f"👀 状态:{state:<6} | PWM:{target_pwm:<8} | 比例:{best_ratio:.3f}", flush=True)
                
    except KeyboardInterrupt:
        pass
    finally:
        is_running = False
        print("\n🛑 退出，安全停车...")
        write_pwm(1, MOTOR_NEUTRAL)
        os.system(f"echo 0 > {PWM_CHIP}/pwm1/enable")
        os.system(f"echo 0 > {PWM_CHIP}/pwm0/enable")
        cap.release()
        video_out.release()
        print(f"✅ 已完全停车。录像: {out_path}")

if __name__ == "__main__":
    main()
