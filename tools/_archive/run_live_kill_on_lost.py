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
# ⚠️ 参数区
# ==========================================
SERVO_CENTER = 1475000  
MOTOR_NEUTRAL = 1500000 
PWM_FORWARD = 1600000   # 巡航
PWM_SLOW    = 1545000   # 蠕行
PWM_BRAKE   = 1400000   # 刹车

# 🔥 距离放宽
RATIO_SLOW = 0.12       # 只要稍微看到就减速
RATIO_STOP = 0.28       # 稍微大一点，直接杀死刹车！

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
    print("✅ PWM 已开启！")
    time.sleep(0.5)

def black_mask(bgr):
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(gray, 65, 255, cv2.THRESH_BINARY_INV)
    mask_roi = np.zeros_like(mask)
    # 🔥 放宽视野：几乎全屏找，不怕框变大！
    mask_roi[0:int(h * 0.9), int(w * 0.1):int(w * 0.9)] = 255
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
    if len(valid) >= 1: 
        return "".join([v[2] for v in valid]), has_green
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
        if not (1.5 < aspect < 5.5): continue # 放宽形状限制
        if cv2.contourArea(cnt) / float(bw * bh) < 0.5: continue
        color_str, has_green = verify_colors(bgr, bx, by, bw, bh)
        if color_str:
            keep.append({'box': (bx, by, bw, bh), 'colors': color_str, 'has_green': has_green})
    keep.sort(key=lambda x: x['box'][2] * x['box'][3], reverse=True)
    return keep

class TrafficStateMachine:
    def __init__(self):
        self.state = "CRUISE"
        self.last_box_time = 0
        self.stop_start_time = 0
        self.last_max_ratio = 0.0 # 记忆上一次的最大比例
        
    def update(self, best_det, frame_w, frame, frames_count):
        current_time = time.time()
        action, target_pwm, ratio, color = "GO", PWM_FORWARD, 0.0, ""
        has_green = False

        if best_det:
            self.last_box_time = current_time
            bx, by, bw, bh = best_det['box']
            ratio = bw / float(frame_w)
            color = best_det['colors']
            has_green = best_det['has_green']
            
            # 记录历史最高比例
            if self.state in ["SLOW", "CRUISE"]:
                self.last_max_ratio = ratio

        if self.state == "CRUISE":
            if best_det and ratio >= RATIO_SLOW: 
                self.state = "SLOW"
                print(f"\n⚠️ [减速] 比例:{ratio:.2f} 进入减速区")
                
        elif self.state == "SLOW":
            action, target_pwm = "SLOW", PWM_SLOW
            
            if best_det and ratio >= RATIO_STOP:
                self.state = "STOP"
                self.stop_start_time = current_time
                print(f"\n🚨🚨🚨 [触发急刹] 比例:{ratio:.2f} 达到杀死阈值！")
            # 🔥 核心修改：如果前几帧比例已经很大(>0.12)，这一帧突然瞎了，直接杀！
            elif not best_det and self.last_max_ratio > 0.12 and (current_time - self.last_box_time < 0.5):
                self.state = "STOP"
                self.stop_start_time = current_time
                print(f"\n🚨🚨🚨 [盲区急刹] 目标突然消失(上帧比例:{self.last_max_ratio:.2f})，判定为贴脸，直接杀！")
            elif not best_det and (current_time - self.last_box_time > 1.0):
                self.state = "CRUISE"
                self.last_max_ratio = 0.0
                print(f"\n↩️ [恢复巡航] 丢失过久")
                
        elif self.state == "STOP":
            action, target_pwm = "STOP", PWM_BRAKE
            time_in_stop = current_time - self.stop_start_time
            
            # 防倒车：0.8秒后切空挡
            if time_in_stop > 0.8:
                target_pwm = MOTOR_NEUTRAL
                
            # 强行放行逻辑（由于没写颜色验证，2秒后强制走，防卡死）
            if time_in_stop > 2.0:
                self.state = "PASS"
                print(f"\n🟢 [放行] 刹车 2 秒已到，强行起步...")
                
        elif self.state == "PASS":
            action, target_pwm = "GO", PWM_SLOW
            if (current_time - self.stop_start_time) > 4.0:
                self.state = "CRUISE"
                self.last_max_ratio = 0.0

        return action, target_pwm, ratio, color

def main():
    global is_running
    
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    if not cap.isOpened(): cap = cv2.VideoCapture(0)
    if not cap.isOpened(): return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    init_pwm()
    threading.Thread(target=keyboard_listener, daemon=True).start()
    
    sm = TrafficStateMachine()
    frames = 0
    
    print("\n🏎️ 视觉发车 (死丢即杀版)！按 'q' 退出。")
    
    try:
        while is_running:
            ret, frame = cap.read()
            if not ret: continue
                
            dets = detect(frame)
            best = dets[0] if dets else None
            
            action, target_pwm, ratio, color = sm.update(best, w, frame, frames)
            
            write_pwm(0, current_servo)
            if sm.state in ["STOP", "SLOW"]:
                write_pwm(1, target_pwm)
            else:
                write_pwm(1, target_pwm)
            
            frames += 1
            if frames % 10 == 0:
                print(f"👀 {sm.state:<6} | PWM:{target_pwm:<8} | 比例:{ratio:.3f} | 丢失记忆:{sm.last_max_ratio:.2f}", flush=True)
                
    except KeyboardInterrupt:
        print("\n🛑 退出！")
    finally:
        write_pwm(1, MOTOR_NEUTRAL)
        os.system(f"echo 0 > {PWM_CHIP}/pwm1/enable")
        os.system(f"echo 0 > {PWM_CHIP}/pwm0/enable")
        cap.release()

if __name__ == "__main__":
    main()
