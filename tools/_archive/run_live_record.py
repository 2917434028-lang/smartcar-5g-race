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
# ⚠️ 硬件与调参区
# ==========================================
SERVO_CENTER = 1475000  # 微调后中位
SERVO_LEFT   = 1770000  
SERVO_RIGHT  = 1170000  

MOTOR_NEUTRAL = 1500000 
PWM_FORWARD = 1600000   
PWM_SLOW    = 1545000   
PWM_BRAKE   = 1400000   

RATIO_STOP = 0.32       
RATIO_SLOW = 0.15       

STOP_TIMEOUT = 12.0     
PWM_CHIP = "/sys/class/pwm/pwmchip0"

current_servo = SERVO_CENTER
is_running = True

# ==========================================
# 键盘监听线程
# ==========================================
def keyboard_listener():
    global current_servo, is_running
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        print("🎮 方向控制已启用: 'a' 左转, 'd' 右转, 's' 回正, 'q' 退出")
        while is_running:
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if r:
                key = sys.stdin.read(1).lower()
                if key == 'a':
                    current_servo = min(SERVO_LEFT, current_servo + 5000)
                    print(f"\r⬅️ 左转微调: {current_servo}   ", end="", flush=True)
                elif key == 'd':
                    current_servo = max(SERVO_RIGHT, current_servo - 5000)
                    print(f"\r➡️ 右转微调: {current_servo}   ", end="", flush=True)
                elif key == 's':
                    current_servo = SERVO_CENTER
                    print(f"\r⏹️ 舵机回正: {current_servo}   ", end="", flush=True)
                elif key == 'q':
                    print("\n🛑 键盘收到退出指令...")
                    is_running = False
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

# ==========================================
# PWM 与 视觉模块
# ==========================================
def write_pwm(ch, us):
    try:
        with open(f"{PWM_CHIP}/pwm{ch}/duty_cycle", "w") as f:
            f.write(str(us))
    except: pass

def init_pwm():
    for ch in [0, 1]:
        os.system(f"echo 20000000 > {PWM_CHIP}/pwm{ch}/period")
        os.system(f"echo 1 > {PWM_CHIP}/pwm{ch}/enable")
    write_pwm(0, SERVO_CENTER)
    write_pwm(1, MOTOR_NEUTRAL)
    print("✅ PWM 已开启并回中位！")
    time.sleep(0.5)

def black_mask(bgr):
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(gray, 65, 255, cv2.THRESH_BINARY_INV)
    mask_roi = np.zeros_like(mask)
    mask_roi[0:int(h * 0.75), int(w * 0.20):int(w * 0.80)] = 255
    mask = cv2.bitwise_and(mask, mask_roi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return mask

def verify_colors(bgr, x, y, w, h):
    roi = bgr[y:y+h, x:x+w]
    if roi.size == 0: return None, False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m_r = cv2.inRange(hsv, (0, 80, 100), (10, 255, 255)) + cv2.inRange(hsv, (160, 80, 100), (180, 255, 255))
    m_g = cv2.inRange(hsv, (35, 100, 160), (90, 255, 255))
    m_y = cv2.inRange(hsv, (10, 100, 150), (35, 255, 255))
    
    valid, has_green = [], False
    for mask, name in [(m_r, "R"), (m_g, "G"), (m_y, "Y")]:
        cnts, _ = cv2.findContours(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(c) > (w * h * 0.015):
                bx, by, bw, bh = cv2.boundingRect(c)
                if bx > 2 and by > 2 and bx+bw < w-2 and by+bh < h-2:
                    valid.append((bx + bw/2, by + bh/2, name))
                    if name == "G": has_green = True
    if len(valid) >= 1: return "".join([v[2] for v in valid]), has_green
    return None, False

def detect(bgr):
    H, W = bgr.shape[:2]
    mask = black_mask(bgr)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = []
    for cnt in cnts:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < W * 0.015 or bh < 10: continue
        aspect = bw / float(bh)
        if not (1.8 < aspect < 4.8): continue
        if cv2.contourArea(cnt) / float(bw * bh) < 0.55: continue
        color_str, has_green = verify_colors(bgr, bx, by, bw, bh)
        if color_str:
            keep.append({'box': (bx, by, bw, bh), 'colors': color_str, 'has_green': has_green})
    keep.sort(key=lambda x: x['box'][2] * x['box'][3], reverse=True)
    return keep

def fallback_green_check(bgr):
    h, w = bgr.shape[:2]
    roi = bgr[int(h*0.1):int(h*0.8), int(w*0.2):int(w*0.8)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m_g = cv2.inRange(hsv, (35, 100, 180), (90, 255, 255))
    m_g = cv2.morphologyEx(m_g, cv2.MORPH_OPEN, np.ones((5,5),np.uint8))
    return cv2.countNonZero(m_g) > (roi.shape[0] * roi.shape[1] * 0.02)

class TrafficStateMachine:
    def __init__(self):
        self.state = "CRUISE"
        self.green_cnt = 0
        self.last_box_time = 0
        self.stop_start_time = 0
        self.pass_start_time = 0
        
    def update(self, best_det, frame_w, frame):
        current_time = time.time()
        action, target_pwm, ratio, color = "GO", PWM_FORWARD, 0.0, ""
        has_green = False

        if best_det:
            self.last_box_time = current_time
            bx, by, bw, bh = best_det['box']
            ratio = bw / float(frame_w)
            color = best_det['colors']
            has_green = best_det['has_green']

        if self.state == "CRUISE":
            if best_det and ratio >= RATIO_SLOW: self.state = "SLOW"
        elif self.state == "SLOW":
            action, target_pwm = "SLOW", PWM_SLOW
            if best_det and ratio >= RATIO_STOP:
                self.state = "STOP"
                self.stop_start_time = current_time
            elif not best_det and (current_time - self.last_box_time > 1.0):
                self.state = "CRUISE"
        elif self.state == "STOP":
            action, target_pwm = "STOP", PWM_BRAKE
            if not best_det:
                has_green = fallback_green_check(frame)
                if has_green: color = "G_FALLBACK"

            if has_green:
                self.green_cnt += 1
                if self.green_cnt > 5:  
                    self.state = "PASS"
                    self.pass_start_time = current_time
            else:
                self.green_cnt = 0
                
            if (current_time - self.stop_start_time) > STOP_TIMEOUT:
                self.state = "PASS"
                self.pass_start_time = current_time
        elif self.state == "PASS":
            action, target_pwm = "GO", PWM_SLOW
            if (current_time - self.pass_start_time) > 3.0:
                if not best_det or ratio < RATIO_SLOW / 2:
                    self.state = "CRUISE"

        return action, target_pwm, ratio, color

def main():
    global is_running, current_servo
    
    kb_thread = threading.Thread(target=keyboard_listener, daemon=True)
    kb_thread.start()

    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    if not cap.isOpened(): cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 摄像头打不开")
        is_running = False
        return

    # 获取摄像头参数并初始化录像
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    
    out_dir = "/home/pi/5G/logs/debug"
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(out_dir, f"live_record_{ts}.mp4")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    init_pwm()
    sm = TrafficStateMachine()
    last_pwm = 0
    frames = 0
    
    print("\n🏎️ 视觉发车 (带录像)！按 'a' 'd' 调方向, 'Ctrl+C' 或 'q' 退出。")
    print(f"🎥 录像将保存至: {out_path}")
    
    try:
        while is_running:
            ret, frame = cap.read()
            if not ret: break
            
            dets = detect(frame)
            best = dets[0] if dets else None
            
            action, target_pwm, ratio, color = sm.update(best, w, frame)
            
            write_pwm(0, current_servo)
            if target_pwm != last_pwm:
                write_pwm(1, target_pwm)
                last_pwm = target_pwm
                
            # ==========================================
            # 🔥 画 HUD (平视显示器) 并写入录像
            # ==========================================
            vis = frame.copy()
            
            # 1. 画检测框
            if best:
                bx, by, bw, bh = best['box']
                cv2.rectangle(vis, (bx, by), (bx+bw, by+bh), (0, 255, 0), 2)
                cv2.putText(vis, f"{best['colors']} w:{ratio:.2f}", (bx, by-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                
            # 2. 画状态文字
            color_map = {"GO": (0, 255, 0), "SLOW": (0, 255, 255), "STOP": (0, 0, 255)}
            ui_color = color_map.get(action, (255, 255, 255))
            
            cv2.rectangle(vis, (20, 20), (600, 130), (0, 0, 0), -1) # 黑色背景底
            cv2.putText(vis, f"STATE: {sm.state} | ACTION: {action}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ui_color, 2)
            cv2.putText(vis, f"PWM: {target_pwm} | Ratio: {ratio:.3f}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(vis, f"SERVO: {current_servo} | Color: {color}", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            
            video_out.write(vis) # 写入录像
            
            frames += 1
            if frames % 30 == 0:
                print(f"\n👀 状态:{sm.state:<6} | PWM:{target_pwm} | 比率:{ratio:.3f} | 舵机:{current_servo} | 看到:{color if best else '无'}")
                
    except KeyboardInterrupt:
        print("\n🛑 收到退出指令！")
    finally:
        is_running = False
        time.sleep(0.1)
        print("\n🛑 瞬杀刹车，安全退出...")
        write_pwm(1, PWM_BRAKE)
        time.sleep(0.3)
        write_pwm(1, MOTOR_NEUTRAL)
        write_pwm(0, SERVO_CENTER)
        time.sleep(0.2)
        os.system(f"echo 0 > {PWM_CHIP}/pwm1/enable")
        os.system(f"echo 0 > {PWM_CHIP}/pwm0/enable")
        
        cap.release()
        video_out.release() # 释放视频
        print(f"✅ 已完全停车，录像已保存至: {out_path}")

if __name__ == "__main__":
    main()
