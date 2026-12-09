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
# ⚠️ 终极调参区 (绿灯弹射版)
# ==========================================
SERVO_CENTER = 1475000  
MOTOR_NEUTRAL = 1500000 
PWM_START   = 1600000   # 起步全油门
PWM_CRUISE  = 1560000   # 巡航速度
PWM_SLOW    = 1545000   # 蠕行
PWM_REVERSE_BRAKE = 1000000 # 反转急刹
REVERSE_SEC = 1.2       
RATIO_SLOW = 0.15       
RATIO_STOP = 0.42       
STOP_TIMEOUT = 15.0     
IMMUNE_TIME = 3.0       # 绿灯全速免疫期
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
    write_pwm(1, PWM_START)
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
    out_path = os.path.join(out_dir, f"green_boost_{ts}.mp4")
    video_out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    init_pwm()
    threading.Thread(target=keyboard_listener, daemon=True).start()
    
    state = "CRUISE"
    frames = 0
    stop_start_time = 0
    slow_start_time = 0
    immune_until = 0 
    green_boost_until = 0 # 🔥 绿灯弹射截止时间
    
    print("\n🏎️ 绿灯弹射版发车！按 'q' 退出。")
    print("-" * 70)
    
    try:
        while is_running:
            ret, frame = cap.read()
            if not ret: continue
            frames += 1
            
            best_ratio = 0.0
            best_box = None
            has_green_light = False
            
            if frames > 30:
                roi_y1, roi_y2 = int(h * 0.1), int(h * 0.8)
                roi_x1, roi_x2 = int(w * 0.1), int(w * 0.9)
                frame_roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
                
                hsv_roi = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2HSV)
                m_g = cv2.inRange(hsv_roi, np.array([35, 120, 120]), np.array([90, 255, 255]))
                m_g = cv2.morphologyEx(m_g, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
                
                green_area = cv2.countNonZero(m_g)
                if green_area > (w * h * 0.005):
                    has_green_light = True
                    cnts_g, _ = cv2.findContours(m_g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if cnts_g:
                        c = max(cnts_g, key=cv2.contourArea)
                        gx, gy, gw, gh = cv2.boundingRect(c)
                        best_box = (gx + roi_x1, gy + roi_y1, gw, gh)
                        best_ratio = gw / float(w)
                if not has_green_light and time.time() > immune_until:
                    gray = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2GRAY)
                    gray = cv2.GaussianBlur(gray, (7, 7), 0)
                    _, mask_black = cv2.threshold(gray, 85, 255, cv2.THRESH_BINARY_INV)
                    mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
                    
                    cnts, _ = cv2.findContours(mask_black, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for cnt in cnts:
                        bx, by, bw, bh = cv2.boundingRect(cnt)
                        ratio = bw / float(w)
                        if 0.02 < ratio < 0.70 and bh > 15:
                            aspect = bw / float(bh)
                            if 1.2 < aspect < 6.0:
                                if cv2.contourArea(cnt) / float(bw * bh) > 0.25:
                                    if ratio > best_ratio:
                                        best_ratio = ratio
                                        best_box = (bx + roi_x1, by + roi_y1, bw, bh)
                    if best_ratio < 0.20:
                        m_r = cv2.inRange(hsv_roi, np.array([0, 150, 100]), np.array([10, 255, 255])) + \
                              cv2.inRange(hsv_roi, np.array([160, 150, 100]), np.array([180, 255, 255]))
                        m_r = cv2.morphologyEx(m_r, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
                        cnts_c, _ = cv2.findContours(m_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        for cnt in cnts_c:
                            bx, by, bw, bh = cv2.boundingRect(cnt)
                            ratio = bw / float(w)
                            if ratio > best_ratio and 0.5 < bw/float(bh) < 3.0:
                                best_ratio = ratio
                                best_box = (bx + roi_x1, by + roi_y1, bw, bh)
            # 状态机
            if frames <= 30 or time.time() < green_boost_until:
                target_pwm = PWM_START
            else:
                target_pwm = PWM_CRUISE
            
            if state == "CRUISE":
                if has_green_light or time.time() < immune_until:
                    pass 
                elif best_ratio >= RATIO_SLOW:
                    state = "SLOW"
                    slow_start_time = time.time()
                    print(f"\n⚠️ [减速] 进入蠕动区，比例:{best_ratio:.2f}")
                    
            elif state == "SLOW":
                if has_green_light or time.time() < immune_until:
                    state = "CRUISE"
                    print(f"\n🟢 [绿灯中途亮起] 终止蠕动，全速通过！")
                else:
                    target_pwm = PWM_SLOW
                    if best_ratio >= RATIO_STOP:
                        state = "STOP"
                        stop_start_time = time.time()
                        print(f"\n🚨🚨🚨 [严格反转急刹] 比例:{best_ratio:.2f}，拉爆！\n")
                    elif best_ratio < 0.05 and (time.time() - slow_start_time > 1.0):
                        state = "CRUISE"
                        print(f"\n↩️ [恢复巡航] 目标丢失...")
                    
            elif state == "STOP":
                elapsed = time.time() - stop_start_time
                if elapsed < REVERSE_SEC:
                    target_pwm = PWM_REVERSE_BRAKE
                else:
                    target_pwm = MOTOR_NEUTRAL
                    
                    if has_green_light:
                        state = "CRUISE"
                        immune_until = time.time() + IMMUNE_TIME 
                        green_boost_until = time.time() + 1.0
                        print(f"\n🟢 [绿灯亮起] 弹射起步！全油门 1 秒，免疫期 {IMMUNE_TIME} 秒！\n")
                    elif elapsed > STOP_TIMEOUT:
                        state = "CRUISE"
                        immune_until = time.time() + IMMUNE_TIME
                        print(f"\n⏰ [超时] 强制恢复巡航并给 {IMMUNE_TIME} 秒免疫期！\n")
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
            
            imm_left = max(0.0, immune_until - time.time())
            boost_left = max(0.0, green_boost_until - time.time())
            
            status_text = f"STATE: {state} | PWM: {target_pwm} | Ratio: {best_ratio:.2f}"
            if boost_left > 0:
                status_text += f" | BOOST: {boost_left:.1f}s"
                
            cv2.putText(vis, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if state=="STOP" else (0, 255, 0), 2)
            video_out.write(vis)
            if frames % 10 == 0:
                boost_str = f"{boost_left:.1f}s" if boost_left > 0 else "OFF"
                print(f"👀 状态:{state:<6} | PWM:{target_pwm:<8} | 比例:{best_ratio:.3f} | 绿灯:{has_green_light} | 弹射:{boost_str}", flush=True)
                
    except KeyboardInterrupt:
        pass
    finally:
        is_running = False
        print("\n🛑 退出...")
        write_pwm(1, MOTOR_NEUTRAL)
        os.system(f"echo 0 > {PWM_CHIP}/pwm1/enable")
        os.system(f"echo 0 > {PWM_CHIP}/pwm0/enable")
        cap.release()
        video_out.release()
        print(f"✅ 已完全停车。")
if __name__ == "__main__":
    main()
