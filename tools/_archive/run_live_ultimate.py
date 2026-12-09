#!/usr/bin/env python3
import cv2
import numpy as np
import os
import sys
import time

# 强制要求 sudo 权限
if os.geteuid() != 0:
    print("⚠️ 正在提权重启...")
    os.execvp("sudo", ["sudo", sys.executable] + sys.argv)

# ==========================================
# ⚠️ 终极硬件参数 (来自你验证成功的代码)
# ==========================================
SERVO_CENTER = 1490000  # 舵机保持中位
MOTOR_NEUTRAL = 1500000 # 中位 1500us
PWM_FORWARD = 1650000   # 极速 (巡航)
PWM_BRAKE   = 1400000   # 刹车

# 🔥 为了视觉状态机，我们加一个中间速度：蠕行
PWM_SLOW    = 1550000   # 慢速 (介于中位和全速之间)

# 距离标定参数
RATIO_STOP = 0.32       
RATIO_SLOW = 0.18       

STOP_TIMEOUT = 12.0     
PWM_CHIP = "/sys/class/pwm/pwmchip0"

def write_pwm(ch, us):
    """直接写底层 PWM"""
    path = f"{PWM_CHIP}/pwm{ch}/duty_cycle"
    try:
        with open(path, "w") as f:
            f.write(str(us))
    except Exception as e:
        pass

def init_pwm():
    print("🔧 正在初始化硬件 PWM...")
    for ch in [0, 1]:
        os.system(f"echo 20000000 > {PWM_CHIP}/pwm{ch}/period")
        os.system(f"echo 1 > {PWM_CHIP}/pwm{ch}/enable")
    
    write_pwm(0, SERVO_CENTER)
    write_pwm(1, MOTOR_NEUTRAL)
    print("✅ PWM 已开启并回中位！")
    time.sleep(0.5)

# ==========================================
# 视觉检测模块 (核心逻辑)
# ==========================================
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
    # 强行指定 XWF 摄像头 (video2)，如果打不开再退回默认
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 摄像头打不开")
        return

    init_pwm()
    sm = TrafficStateMachine()
    last_pwm = 0
    frames = 0
    
    print("\n🏎️ 视觉全自动发车！按 'Ctrl+C' 退出并刹车。")
    print("-" * 70)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            dets = detect(frame)
            best = dets[0] if dets else None
            
            action, target_pwm, ratio, color = sm.update(best, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), frame)
            
            # 🔥 核心执行：只有目标速度变了，才写一次底层！
            if target_pwm != last_pwm:
                write_pwm(0, SERVO_CENTER)
                write_pwm(1, target_pwm)
                last_pwm = target_pwm
                
            frames += 1
            if frames % 30 == 0:
                print(f"👀 状态:{sm.state:<6} | PWM:{target_pwm} | 比率:{ratio:.3f} | 看到:{color if best else '无'}")
                
    except KeyboardInterrupt:
        print("\n🛑 收到退出指令！")
    finally:
        print("🛑 瞬杀刹车，安全退出...")
        write_pwm(1, PWM_BRAKE)
        time.sleep(0.3)
        write_pwm(1, MOTOR_NEUTRAL)
        time.sleep(0.2)
        os.system(f"echo 0 > {PWM_CHIP}/pwm1/enable")
        os.system(f"echo 0 > {PWM_CHIP}/pwm0/enable")
        cap.release()
        print("✅ 已完全停车。")

if __name__ == "__main__":
    main()
