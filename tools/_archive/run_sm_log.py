#!/usr/bin/env python3
import cv2
import numpy as np
import os
from dataclasses import dataclass

VIDEO_PATH = "/home/pi/5G/logs/sp2_fixed.mp4"
OUT_PATH = "/home/pi/5G/logs/debug/traffic_sm_log.mp4"
MAX_SECONDS = 50

@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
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
    if roi.size == 0: return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    m_r = cv2.inRange(hsv, (0, 80, 50), (10, 255, 255)) + cv2.inRange(hsv, (160, 80, 50), (180, 255, 255))
    m_g = cv2.inRange(hsv, (35, 80, 50), (90, 255, 255))
    m_y = cv2.inRange(hsv, (10, 80, 50), (35, 255, 255))
    
    valid = []
    for mask, name in [(m_r, "R"), (m_g, "G"), (m_y, "Y")]:
        cnts, _ = cv2.findContours(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(c) > (w * h * 0.015):
                bx, by, bw, bh = cv2.boundingRect(c)
                if bx > 2 and by > 2 and bx+bw < w-2 and by+bh < h-2:
                    valid.append((bx + bw/2, by + bh/2, name))
                    
    if len(valid) >= 2:
        ys = [v[1] for v in valid]
        if (max(ys) - min(ys)) < h * 0.30:
            return "".join([v[2] for v in valid])
    return None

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
        
        color_str = verify_colors(bgr, bx, by, bw, bh)
        if color_str:
            keep.append(Box(bx, by, bw, bh, colors=color_str))
            
    keep.sort(key=lambda b: b.w * b.h, reverse=True)
    return keep

class StateMachine:
    def __init__(self):
        self.state = "APPROACHING"
        self.green_cnt = 0
        # ⚠️ 必须实车标定
        self.ratio_stop = 0.32   
        self.ratio_slow = 0.18   
        
    def update(self, box, frame_w):
        action, speed, ratio, color = "GO", 1.0, 0.0, ""
        if box:
            ratio = box.w / float(frame_w)
            color = box.colors
            
            if self.state == "APPROACHING":
                if ratio >= self.ratio_slow:
                    self.state = "SLOW_DOWN"
            elif self.state == "SLOW_DOWN":
                action, speed = "SLOW", 0.3
                if ratio >= self.ratio_stop:
                    self.state = "WAITING"
            elif self.state == "WAITING":
                action, speed = "STOP", 0.0
                if "G" in color and "R" not in color:
                    self.green_cnt += 1
                    if self.green_cnt > 5:
                        self.state = "PASSING"
                else:
                    self.green_cnt = 0
            elif self.state == "PASSING":
                action, speed = "GO", 0.5
                if ratio < self.ratio_slow / 2:
                    self.state = "APPROACHING"
        else:
            if self.state in ["SLOW_DOWN", "WAITING"]:
                action, speed = "STOP", 0.0
        return action, speed, ratio, color

def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened(): cap = cv2.VideoCapture(VIDEO_PATH, cv2.CAP_FFMPEG)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out = cv2.VideoWriter(OUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    sm = StateMachine()
    frames = 0
    last_state = sm.state
    
    print("🎬 启动视频处理，日志如下：")
    print("-" * 60)
    print(f"{'帧号':<6} | {'状态机':<12} | {'动作':<6} | {'测距比例':<8} | 颜色")
    print("-" * 60)
    
    while True:
        ret, frame = cap.read()
        if not ret or frames > fps * MAX_SECONDS: break
        frames += 1
        
        boxes = detect(frame)
        best = boxes[0] if boxes else None
        
        action, speed, ratio, color = sm.update(best, w)
        
        # 日志逻辑
        if sm.state != last_state:
            print(f"🚀 帧 {frames:4d} | {last_state:<12} -> {sm.state:<12} | {action} | Ratio:{ratio:.3f}")
            last_state = sm.state
        elif frames % 30 == 0 and best:
            print(f"   帧 {frames:4d} | {sm.state:<12} | {action:<6} | {ratio:.3f}    | {color}")
        
        # 简易画框
        vis = frame.copy()
        if best:
            cv2.rectangle(vis, (best.x, best.y), (best.x+best.w, best.y+best.h), (0,255,0), 2)
            cv2.putText(vis, f"{best.colors} | w:{ratio:.3f}", (best.x, best.y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(vis, f"{sm.state} | {action} | {ratio:.3f}", (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        out.write(vis)

    cap.release()
    out.release()
    print("-" * 60)
    print("✅ 处理完成！")
    print(f"👉 视频: {OUT_PATH}")

if __name__ == "__main__":
    main()
