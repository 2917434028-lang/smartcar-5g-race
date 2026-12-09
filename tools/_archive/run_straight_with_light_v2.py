#!/usr/bin/env python3
import cv2
import numpy as np
import os
import time
import argparse
from dataclasses import dataclass

# ================= 配置参数 =================
PWM_CRUISE = 12400
PWM_SLOW   = 12150
PWM_STOP   = 11200

RATIO_SLOW = 0.18
RATIO_STOP = 0.32

STOP_TIMEOUT = 12.0 # 防呆：停车等待超过 12 秒强制起步

@dataclass
class Box:
    x: int; y: int; w: int; h: int
    colors: str = ""

def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0]+a[2], b[0]+b[2]), min(a[1]+a[3], b[1]+b[3])
    if x2 <= x1 or y2 <= y1: return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return inter / float(a[2]*a[3] + b[2]*b[3] - inter)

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
    m_r = cv2.inRange(hsv, (0, 80, 50), (10, 255, 255)) + cv2.inRange(hsv, (160, 80, 50), (180, 255, 255))
    m_g = cv2.inRange(hsv, (35, 80, 50), (90, 255, 255))
    m_y = cv2.inRange(hsv, (10, 80, 50), (35, 255, 255))
    
    valid = []
    has_green = False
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
        if not (1.8 < aspect < 4.8): continue
        if cv2.contourArea(cnt) / float(bw * bh) < 0.55: continue
        
        color_str, has_green = verify_colors(bgr, bx, by, bw, bh)
        if color_str:
            keep.append((Box(bx, by, bw, bh, colors=color_str), has_green))
    keep.sort(key=lambda x: x[0].w * x[0].h, reverse=True)
    return keep

# 🔥 纯绿光兜底检测（万一停太近，黑框出画了，直接看全屏绿斑）
def fallback_green_check(bgr):
    h, w = bgr.shape[:2]
    # 只看中间下半部分
    roi = bgr[int(h*0.1):int(h*0.8), int(w*0.2):int(w*0.8)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m_g = cv2.inRange(hsv, (35, 80, 80), (90, 255, 255)) # 更严格的绿
    m_g = cv2.morphologyEx(m_g, cv2.MORPH_OPEN, np.ones((5,5),np.uint8))
    
    # 如果绿斑面积超过该区域总面积的 2%，认为看到了绿灯
    if cv2.countNonZero(m_g) > (roi.shape[0] * roi.shape[1] * 0.02):
        return True
    return False

class TrafficStateMachine:
    def __init__(self):
        self.state = "CRUISE"
        self.green_cnt = 0
        self.last_box_time = 0
        self.stop_start_time = 0
        
    def update(self, box, has_green, frame_w, frame):
        current_time = time.time()
        action = "GO"
        target_pwm = PWM_CRUISE
        ratio = 0.0
        color = ""

        if box:
            self.last_box_time = current_time
            ratio = box.w / float(frame_w)
            color = box.colors

        if self.state == "CRUISE":
            if box and ratio >= RATIO_SLOW:
                self.state = "SLOW"
                
        elif self.state == "SLOW":
            action = "SLOW"
            target_pwm = PWM_SLOW
            if box and ratio >= RATIO_STOP:
                self.state = "STOP"
                self.stop_start_time = current_time # 记录停车开始时间
            elif not box and (current_time - self.last_box_time > 1.0):
                self.state = "CRUISE"
                
        elif self.state == "STOP":
            action = "STOP"
            target_pwm = PWM_STOP
            
            # 兜底1：如果黑框跟丢了，尝试在画面里直接找一大片绿色
            if not box:
                has_green = fallback_green_check(frame)
                if has_green: color = "G_FALLBACK"

            if has_green:
                self.green_cnt += 1
                if self.green_cnt > 5:  
                    self.state = "PASS"
                    print("🟢 绿灯确认，准备起步！")
            else:
                self.green_cnt = 0
                
            # 兜底2：超时强制起步（防比赛卡死）
            if (current_time - self.stop_start_time) > STOP_TIMEOUT:
                print(f"⚠️ 停车已超时 {STOP_TIMEOUT} 秒，强制起步！")
                self.state = "PASS"
                
        elif self.state == "PASS":
            action = "GO"
            target_pwm = PWM_SLOW
            if not box or ratio < RATIO_SLOW / 2:
                self.state = "CRUISE"

        return action, target_pwm, ratio, color

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="/home/pi/5G/logs/sp.mp4")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened(): cap = cv2.VideoCapture(args.video, cv2.CAP_FFMPEG)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    sm = TrafficStateMachine()
    frames = 0
    last_state = sm.state

    out = None
    out_path = "/home/pi/5G/logs/debug/straight_light_v2_result.mp4"

    while True:
        ret, frame = cap.read()
        if not ret: break
        frames += 1
        
        detects = detect(frame)
        if detects:
            best_box, has_green = detects[0]
        else:
            best_box, has_green = None, False
            
        action, target_pwm, ratio, color = sm.update(best_box, has_green, w, frame)
        
        if sm.state != last_state:
            print(f"🚀 帧 {frames:4d} | {last_state:<10} -> {sm.state:<10} | 动作:{action:<6} | PWM:{target_pwm:<8} | 比率:{ratio:.3f}")
            last_state = sm.state

        vis = frame.copy()
        if best_box:
            cv2.rectangle(vis, (best_box.x, best_box.y), (best_box.x+best_box.w, best_box.y+best_box.h), (0,255,0), 2)
            cv2.putText(vis, f"{best_box.colors} | w:{ratio:.3f}", (best_box.x, best_box.y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            
        color_map = {"GO": (0, 255, 0), "SLOW": (0, 255, 255), "STOP": (0, 0, 255)}
        ui_color = color_map.get(action, (255, 255, 255))
        
        cv2.rectangle(vis, (20, 20), (550, 130), (0, 0, 0), -1)
        cv2.putText(vis, f"STATE: {sm.state}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ui_color, 2)
        cv2.putText(vis, f"ACTION: {action} | Target PWM: {target_pwm}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(vis, f"Ratio: {ratio:.3f} | Seen: {color} | Green: {has_green}", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if frames == 1:
            out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        out.write(vis)

    cap.release()
    if out: out.release()
    print("-" * 70)
    print(f"✅ 处理完成！👉 视频: {out_path}")

if __name__ == "__main__":
    main()
