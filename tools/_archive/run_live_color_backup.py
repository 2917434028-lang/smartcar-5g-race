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
# ⚠️ 终极暴力参数 (强光过曝兜底版)
# ==========================================
SERVO_CENTER = 1475000  
MOTOR_NEUTRAL = 1500000 
PWM_FORWARD = 1600000   
PWM_SLOW    = 1545000   
PWM_REVERSE_BRAKE = 1000000 
REVERSE_SEC = 1.2       

RATIO_SLOW = 0.15       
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
    write_pwm(1, PWM_FORWARD)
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
    out_path = os.path.join(out_dir, f"color_backup_{ts}.mp4")
    video_out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    print(f"🎥 录像: {out_path}")

    init_pwm()
    threading.Thread(target=keyboard_listener, daemon=True).start()
    
    state = "CRUISE"
    frames = 0
    stop_start_time = 0
    
    print("\n🏎️ 强光过曝兜底版发车！按 'q' 退出。")
    print("-" * 70)
    
    try:
        while is_running:
            ret, frame = cap.read()
            if not ret: continue
            frames += 1
            
            # 限制只看中间区域
            roi_y1, roi_y2 = int(h * 0.1), int(h * 0.8)
            roi_x1, roi_x2 = int(w * 0.1), int(w * 0.9)
            frame_roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
            
            best_ratio = 0.0
            best_box = None
            
            # ==========================================
            # 方案 A：常规找黑框 (应对光线正常的情况)
            # ==========================================
            gray = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (7, 7), 0)
            _, mask_black = cv2.threshold(gray, 85, 255, cv2.THRESH_BINARY_INV)
            mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
            
            cnts, _ = cv2.findContours(mask_black, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in cnts:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                ratio = bw / float(w)
                if 0.02 < ratio < 0.65 and bh > 15:
                    aspect = bw / float(bh)
                    if 1.2 < aspect < 6.0:
                        if cv2.contourArea(cnt) / float(bw * bh) > 0.2:
                            if ratio > best_ratio:
                                best_ratio = ratio
                                # 转换回原图坐标用于画框
                                best_box = (bx + roi_x1, by + roi_y1, bw, bh)

            # ==========================================
            # 方案 B：如果找不到黑框，直接强抓“红/绿大光斑” (应对强光过曝)
            # ==========================================
            if best_ratio < 0.10: # 如果黑框找得很小或者没找到
                hsv_roi = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2HSV)
                
                # 提取极其鲜艳的红光和绿光
                # 注意：即使中心过曝变白，边缘的光晕依然有高饱和度
                m_r = cv2.inRange(hsv_roi, np.array([0, 150, 100]), np.array([10, 255, 255])) + \
                      cv2.inRange(hsv_roi, np.array([160, 150, 100]), np.array([180, 255, 255]))
                m_g = cv2.inRange(hsv_roi, np.array([35, 150, 100]), np.array([90, 255, 255]))
                mask_color = cv2.bitwise_or(m_r, m_g)
                
                # 大核闭运算，把光晕连成一整块
                mask_color = cv2.morphologyEx(mask_color, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
                
                cnts_c, _ = cv2.findContours(mask_color, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in cnts_c:
                    bx, by, bw, bh = cv2.boundingRect(cnt)
                    ratio = bw / float(w)
                    # 光斑不能太细长
                    if ratio > best_ratio and 0.5 < bw/float(bh) < 3.0:
                        best_ratio = ratio
                        best_box = (bx + roi_x1, by + roi_y1, bw, bh)
                        # print(f"🔥 [颜色兜底] 抓到强光斑! 比例:{ratio:.2f}")

            # 状态机
            target_pwm = PWM_FORWARD
            
            if state == "CRUISE":
                if best_ratio >= RATIO_SLOW:
                    state = "SLOW"
                    print(f"\n⚠️ [减速] 帧:{frames} 比例:{best_ratio:.2f}")
                    
            elif state == "SLOW":
                target_pwm = PWM_SLOW
                if best_ratio >= RATIO_STOP:
                    state = "STOP"
                    stop_start_time = time.time()
                    print(f"\n🚨🚨🚨 [反转急刹] 帧:{frames} 比例:{best_ratio:.2f}，拉爆！\n")
                elif best_ratio == 0.0 and (time.time() - stop_start_time > 1.0): 
                    state = "CRUISE"
                    
            elif state == "STOP":
                elapsed = time.time() - stop_start_time
                if elapsed < REVERSE_SEC:
                    target_pwm = PWM_REVERSE_BRAKE
                else:
                    target_pwm = MOTOR_NEUTRAL
                if elapsed > 3.0: 
                    state = "PASS"
                    stop_start_time = time.time()
                    print(f"\n🟢 [放行] 准备通行...\n")
                    
            elif state == "PASS":
                target_pwm = MOTOR_NEUTRAL
                if time.time() - stop_start_time > 2.0:
                    state = "CRUISE"

            # 发送底层
            write_pwm(0, current_servo)
            write_pwm(1, target_pwm)

            # 画图与录像
            vis = frame.copy()
            if best_box:
                bx, by, bw, bh = best_box
                box_color = (0, 255, 0)
                if state == "STOP": box_color = (0, 0, 255)
                elif state == "SLOW": box_color = (0, 255, 255)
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
