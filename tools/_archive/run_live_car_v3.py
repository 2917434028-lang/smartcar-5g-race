#!/usr/bin/env python3
import cv2
import numpy as np
import time
import sys
import os

sys.path.insert(0, '/home/pi/5G')

# ==========================================
# ⚠️ 必须修改的地方：真实硬件接口
# ==========================================
# 尝试引入你们工程里的控制模块 (如果报错，请根据实际情况修改)
try:
    # 假设你们的模块里有个控制电机的类或函数，比如：
    # from control.pwm import make_channel
    # motor = make_channel(pin=1, freq=200)
    pass
except ImportError:
    print("⚠️ 无法加载控制模块，强制进入无硬件虚拟模式！")

def send_pwm_to_motor(pwm_value):
    """
    🔥🔥🔥 这里必须修改！！！🔥🔥🔥
    将 pwm_value 发送给底层硬件
    """
    # =====================================
    # 请把下面这行替换成你工程里的实际驱动代码！
    # 例如：motor.set_pulse_width(pwm_value)
    # 例如：set_pwm(0, pwm_value)
    # =====================================
    print(f"发送真实 PWM: {pwm_value}")
    # 如果你没改上面的代码，这里只会打印，车绝对不会动！


# ==========================================
# 视觉与控制参数
# ==========================================
RATIO_STOP = 0.32   # 停车比例 (必须实车标定)
RATIO_SLOW = 0.18   # 减速比例 (必须实车标定)

PWM_CRUISE = 12400
PWM_SLOW   = 12150
PWM_STOP   = 11200

STOP_TIMEOUT = 12.0 # 停车强制起步超时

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
    
    # 提纯：只认亮的颜色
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
    print("🚀 正在打开摄像头...")
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    if not cap.isOpened(): cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 摄像头打开失败。")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    sm = TrafficStateMachine()
    last_state = sm.state
    last_pwm = 0
    
    print("⚠️ 准备发车！按 'q' 退出并刹车。")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            dets = detect(frame)
            best = dets[0] if dets else None
            
            action, target_pwm, ratio, color = sm.update(best, w, frame)
            
            # 🔥 只有 PWM 变化时才发送，避免高频刷写底层
            if target_pwm != last_pwm:
                send_pwm_to_motor(target_pwm)
                last_pwm = target_pwm
            
            if sm.state != last_state:
                print(f"🚀 状态:{sm.state:<10} | 动作:{action:<6} | PWM:{target_pwm:<8} | 比率:{ratio:.3f} | 颜色:{color}")
                last_state = sm.state
                
            vis = frame.copy()
            cv2.putText(vis, f"{sm.state} | PWM:{target_pwm} | Ratio:{ratio:.3f} | {color}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.imshow("Live", vis)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\n🛑 收到手动中断！")
    finally:
        print("🛑 刹车退出...")
        send_pwm_to_motor(PWM_STOP)
        time.sleep(0.5) 
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
