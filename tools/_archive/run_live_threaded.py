#!/usr/bin/env python3
import cv2
import numpy as np
import os
import sys
import time
import threading

# 强制要求 sudo 权限
if os.geteuid() != 0:
    print("⚠️ 正在提权重启...")
    os.execvp("sudo", ["sudo", sys.executable] + sys.argv)

# ==========================================
# ⚠️ 底层硬件参数
# ==========================================
SERVO_CENTER = 1490000  
MOTOR_NEUTRAL = 1510000 
PWM_CRUISE = 1575000    # 巡航：给更大的油门，确保能动
PWM_SLOW   = 1540000    # 减速：稍微给点油
PWM_STOP   = 1450000    # 刹车

RATIO_STOP = 0.32       
RATIO_SLOW = 0.18       
STOP_TIMEOUT = 12.0     

# ==========================================
# 🔥 核心重写：独立线程以 50Hz 疯狂发 PWM
# ==========================================
class PWMThread(threading.Thread):
    def __init__(self):
        super().__init__()
        self.daemon = True
        self.target_pwm = MOTOR_NEUTRAL
        self.running = True
        
    def run(self):
        # 初始化 PWM
        for ch in [0, 1]:
            if not os.path.exists(f"/sys/class/pwm/pwmchip0/pwm{ch}"):
                try:
                    with open("/sys/class/pwm/pwmchip0/export", "w") as f: f.write(str(ch))
                except: pass
            try:
                with open(f"/sys/class/pwm/pwmchip0/pwm{ch}/period", "w") as f: f.write("20000000")
                with open(f"/sys/class/pwm/pwmchip0/pwm{ch}/enable", "w") as f: f.write("0")
            except: pass

        print("⏳ 正在等待电调解锁 (3秒)...")
        for _ in range(30):
            self._write(0, SERVO_CENTER)
            self._write(1, MOTOR_NEUTRAL)
            time.sleep(0.1)
            
        try:
            with open("/sys/class/pwm/pwmchip0/pwm0/enable", "w") as f: f.write("1")
            with open("/sys/class/pwm/pwmchip0/pwm1/enable", "w") as f: f.write("1")
        except: pass
        print("✅ 电调已解锁！后台高频 PWM 发射线程启动！")

        # 死死维持 50Hz 的频率发信号
        while self.running:
            self._write(0, SERVO_CENTER)
            self._write(1, self.target_pwm)
            time.sleep(0.02) # 20ms = 50Hz
            
        # 退出时刹车
        self._write(1, MOTOR_NEUTRAL)
        try:
            with open("/sys/class/pwm/pwmchip0/pwm1/enable", "w") as f: f.write("0")
            with open("/sys/class/pwm/pwmchip0/pwm0/enable", "w") as f: f.write("0")
        except: pass

    def _write(self, ch, val):
        try:
            with open(f"/sys/class/pwm/pwmchip0/pwm{ch}/duty_cycle", "w") as f:
                f.write(str(val))
        except: pass
        
    def set_pwm(self, val):
        self.target_pwm = val
        
    def stop(self):
        self.running = False

# ==========================================
# 视觉检测模块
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

class TrafficStateMachine:
    def __init__(self):
        self.state = "CRUISE"
        self.green_cnt = 0
        self.last_box_time = 0
        self.stop_start_time = 0
        self.pass_start_time = 0
        
    def update(self, best_det, frame_w):
        current_time = time.time()
        action, target_pwm, ratio, color = "GO", PWM_CRUISE, 0.0, ""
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
            action, target_pwm = "STOP", PWM_STOP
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
    # 强制指定 XWF 摄像头，如果打不开再退回自动扫描
    print("🔍 尝试连接 XWF 摄像头 (/dev/video2)...")
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    if not cap.isOpened():
        print("⚠️ video2 打不开，尝试自动扫描其他端口...")
        for i in range(5):
            cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
            if cap.isOpened() and cap.read()[0]:
                print(f"✅ 找到备用摄像头 /dev/video{i}")
                break
    else:
        print("✅ XWF 摄像头已连接！")

    if not cap.isOpened():
        print("❌ 致命错误：无摄像头可用！")
        return

    # 启动后台 PWM 守护线程
    pwm_thread = PWMThread()
    pwm_thread.start()

    sm = TrafficStateMachine()
    frames = 0
    
    print("\n🏎️ 视觉发车启动！观察终端每秒输出：")
    print("-" * 75)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            dets = detect(frame)
            best = dets[0] if dets else None
            
            action, target_pwm, ratio, color = sm.update(best, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            
            # 只更新后台线程的目标 PWM
            pwm_thread.set_pwm(target_pwm)
            
            # 🔥 每秒打印一次状态，让你知道它没死机！
            frames += 1
            if frames % 30 == 0: # 假设 30fps，大约每秒打一次
                print(f"👀 视角: 状态={sm.state:<6} | 目标PWM={target_pwm} | 检测={color if best else '无'} | 比例={ratio:.2f}")
                
    except KeyboardInterrupt:
        print("\n🛑 收到退出指令！")
    finally:
        print("🛑 停止 PWM 线程，安全刹车...")
        pwm_thread.stop()
        pwm_thread.join()
        cap.release()
        print("✅ 退出完成。")

if __name__ == "__main__":
    main()
