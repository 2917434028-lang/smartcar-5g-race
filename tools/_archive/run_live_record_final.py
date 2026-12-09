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
# ⚠️ 参数区
# ==========================================
SERVO_CENTER = 1475000  
MOTOR_NEUTRAL = 1500000 
PWM_FORWARD = 1600000   
PWM_SLOW    = 1545000   
PWM_BRAKE   = 1400000   

RATIO_SLOW = 0.20       
RATIO_STOP = 0.38       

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
    write_pwm(1, PWM_FORWARD)
    time.sleep(0.2)

def main():
    global is_running
    
    # 1. 打开摄像头
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    if not cap.isOpened(): cap = cv2.VideoCapture(0)
    if not cap.isOpened(): return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # 2. 初始化录像
    out_dir = "/home/pi/5G/logs/debug"
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(out_dir, f"live_record_{ts}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    print(f"🎥 录像准备就绪: {out_path}")

    init_pwm()
    threading.Thread(target=keyboard_listener, daemon=True).start()
    
    state = "CRUISE"
    frames = 0
    state_start_time = time.time()
    
    print("\n🏎️ 满血录像版发车！按 'q' 退出。")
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
                
                # 过滤遮挡物（上限0.60）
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
                if best_ratio >= RATIO_SLOW:
                    state = "SLOW"
                    state_start_time = time.time()
            elif state == "SLOW":
                target_pwm = PWM_SLOW
                if best_ratio >= RATIO_STOP:
                    state = "STOP"
                    state_start_time = time.time()
                    print(f"\n🚨🚨🚨 [触发急刹] 帧:{frames} 比例:{best_ratio:.2f}")
                elif best_ratio == 0.0 and (time.time() - state_start_time > 1.0):
                    state = "CRUISE"
            elif state == "STOP":
                target_pwm = PWM_BRAKE
                elapsed = time.time() - state_start_time
                if elapsed > 0.5:
                    target_pwm = MOTOR_NEUTRAL
                if elapsed > 2.0:
                    state = "PASS"
                    state_start_time = time.time()
            elif state == "PASS":
                target_pwm = PWM_SLOW
                if time.time() - state_start_time > 3.0 or best_ratio < RATIO_SLOW / 2:
                    state = "CRUISE"

            # 发送底层
            write_pwm(0, current_servo)
            write_pwm(1, target_pwm)

            # ==========================================
            # 🔥 画图与保存录像
            # ==========================================
            vis = frame.copy()
            
            # 画检测框
            if best_box:
                bx, by, bw, bh = best_box
                box_color = (0, 255, 0) # 默认绿框
                if state == "STOP": box_color = (0, 0, 255) # 刹车变红
                elif state == "SLOW": box_color = (0, 255, 255) # 减速变黄
                cv2.rectangle(vis, (bx, by), (bx+bw, by+bh), box_color, 2)
                cv2.putText(vis, f"{best_ratio:.2f}", (bx, by-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)
            
            # 画左上角 HUD
            color_map = {"CRUISE": (0, 255, 0), "SLOW": (0, 255, 255), "STOP": (0, 0, 255), "PASS": (255, 100, 0)}
            hud_color = color_map.get(state, (255, 255, 255))
            
            cv2.rectangle(vis, (10, 10), (450, 100), (0, 0, 0), -1)
            cv2.putText(vis, f"STATE: {state}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, hud_color, 2)
            cv2.putText(vis, f"PWM: {target_pwm} | Ratio: {best_ratio:.3f}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # 写入录像
            video_out.write(vis)

            # 终端日志打印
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
        print(f"✅ 已完全停车。")
        print(f"🎥 完整录像已保存至: {out_path}")

if __name__ == "__main__":
    main()
