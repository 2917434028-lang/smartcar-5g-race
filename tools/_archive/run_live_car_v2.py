#!/usr/bin/env python3
import cv2
import numpy as np
import os
import time
import sys

# ==========================================
# ⚠️ 硬件驱动接口 (请修改为你工程里的真实函数！)
# ==========================================
def send_pwm_to_motor(pwm_value):
    """
    把 PWM 发给电机驱动。
    你需要在这里调用你工程里真实的电调控制代码。
    """
    # 例如：from control.pwm import set_motor; set_motor(pwm_value)
    pass 

# ==========================================
# 配置参数
# ==========================================
RATIO_STOP = 0.32   
RATIO_SLOW = 0.18   

PWM_CRUISE = 12400   # 直行巡航
PWM_SLOW   = 12150   # 减速蠕行
PWM_STOP   = 11200   # 刹车

STOP_TIMEOUT = 12.0  # 停车超过12秒强制起步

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
    """
    提取颜色：只认发光的亮色！
    """
    roi = bgr[y:y+h, x:x+w]
    if roi.size == 0: return None, False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    # 🔥 核心修改1：提高亮度(V)门槛。
    # 红色：V > 100
    m_r = cv2.inRange(hsv, (0, 80, 100), (10, 255, 255)) + cv2.inRange(hsv, (160, 80, 100), (180, 255, 255))
    # 绿色：必须是极其刺眼的亮绿！V > 160，S > 100
    m_g = cv2.inRange(hsv, (35, 100, 160), (90, 255, 255))
    # 黄色：V > 150
    m_y = cv2.inRange(hsv, (10, 100, 150), (35, 255, 255))
    
    valid = []
    has_green = False
    for mask, name in [(m_r, "R"), (m_g, "G"), (m_y, "Y")]:
        cnts, _ = cv2.findContours(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            # 色块必须够大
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
        if not (1.8 < aspect < 4.8): continue
        if cv2.contourArea(cnt) / float(bw * bh) < 0.55: continue
        
        color_str, has_green = verify_colors(bgr, bx, by, bw, bh)
        if color_str:
            keep.append({'box': (bx, by, bw, bh), 'colors': color_str, 'has_green': has_green})
    keep.sort(key=lambda x: x['box'][2] * x['box'][3], reverse=True)
    return keep

def fallback_green_check(bgr):
    """兜底：如果停太近黑框出画，在全屏找极其刺眼的亮绿色"""
    h, w = bgr.shape[:2]
    roi = bgr[int(h*0.1):int(h*0.8), int(w*0.2):int(w*0.8)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # 同样提高兜底门槛：V > 180
    m_g = cv2.inRange(hsv, (35, 100, 180), (90, 255, 255))
    m_g = cv2.morphologyEx(m_g, cv2.MORPH_OPEN, np.ones((5,5),np.uint8))
    return cv2.countNonZero(m_g) > (roi.shape[0] * roi.shape[1] * 0.02)

# ==========================================
# 状态机 (实机版 V2 - 防震荡)
# ==========================================
class TrafficStateMachine:
    def __init__(self):
        self.state = "CRUISE"
        self.green_cnt = 0
        self.last_box_time = 0
        self.stop_start_time = 0
        self.pass_start_time = 0 # 🔥 记录起步时间
        
    def update(self, best_det, frame_w, frame):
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
            if best_det and ratio >= RATIO_SLOW:
                self.state = "SLOW"
                
        elif self.state == "SLOW":
            action, target_pwm = "SLOW", PWM_SLOW
            if best_det and ratio >= RATIO_STOP:
                self.state = "STOP"
                self.stop_start_time = current_time
            elif not best_det and (current_time - self.last_box_time > 1.0):
                self.state = "CRUISE"
                
        elif self.state == "STOP":
            action, target_pwm = "STOP", PWM_STOP
            
            if not best_det:
                has_green = fallback_green_check(frame)
                if has_green: color = "G_FALLBACK"

            if has_green:
                self.green_cnt += 1
                if self.green_cnt > 5:  
                    self.state = "PASS"
                    self.pass_start_time = current_time # 记录起步时间
            else:
                self.green_cnt = 0
                
            if (current_time - self.stop_start_time) > STOP_TIMEOUT:
                self.state = "PASS"
                self.pass_start_time = current_time
                
        elif self.state == "PASS":
            action, target_pwm = "GO", PWM_SLOW
            
            # 🔥 核心修改2：进入PASS后，强制直行至少 3 秒。
            # 且如果这时候前面还有框，绝不能切回CRUISE导致死循环
            time_passed = current_time - self.pass_start_time
            
            # 只有当开出3秒，且前方确实没框了（或者框已经变小了），才允许恢复正常
            if time_passed > 3.0:
                if not best_det or ratio < RATIO_SLOW / 2:
                    self.state = "CRUISE"

        return action, target_pwm, ratio, color

# ==========================================
# 实机主循环
# ==========================================
def main():
    print("🚀 正在打开 XWF 摄像头 (/dev/video2)...")
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
        
    if not cap.isOpened():
        print("❌ 彻底打不开摄像头。")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    sm = TrafficStateMachine()
    last_state = sm.state
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            dets = detect(frame)
            best = dets[0] if dets else None
            
            action, target_pwm, ratio, color = sm.update(best, w, frame)
            
            # 🔥 真实下发 PWM
            send_pwm_to_motor(target_pwm)
            
            # 只有状态改变时才打印，防止刷屏
            if sm.state != last_state:
                print(f"🚀 {sm.state:<10} | 动作:{action:<6} | PWM:{target_pwm:<8} | 比率:{ratio:.3f} | 颜色:{color}")
                last_state = sm.state
                
            # (可选) 实时画面显示，按q退出
            vis = frame.copy()
            cv2.putText(vis, f"{sm.state} | PWM:{target_pwm} | Ratio:{ratio:.3f} | {color}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.imshow("Live", vis)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        print("\n🛑 强制刹车退出...")
        send_pwm_to_motor(PWM_STOP)
        time.sleep(0.5) 
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
