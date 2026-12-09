#!/usr/bin/env python3
import cv2
import numpy as np
import os
from collections import deque

VIDEO_PATH = "/home/pi/5G/logs/sp2_fixed.mp4"
OUT_PATH = "/home/pi/5G/logs/debug/traffic_sp2_anti_shadow.mp4"
MAX_SECONDS = 50

def calculate_iou(box1, box2):
    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[0]+box1[2], box2[0]+box2[2]), min(box1[1]+box1[3], box2[1]+box2[3])
    if x2 <= x1 or y2 <= y1: return 0.0
    inter = (x2-x1)*(y2-y1)
    return inter / float(box1[2]*box1[3] + box2[2]*box2[3] - inter)

def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"❌ 找不到视频: {VIDEO_PATH}")
        return
        
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(fps * MAX_SECONDS)
    
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out = cv2.VideoWriter(OUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    print(f"✅ 抗阴影模式启动: {w}x{h}")
    
    frames = 0
    hit_count = 0
    history = deque(maxlen=5) 
    
    # 【结界】只允许在画面高度 10% ~ 75% 之间寻找红绿灯
    ROI_TOP = int(h * 0.10)
    ROI_BOTTOM = int(h * 0.75)
    
    while True:
        ret, frame = cap.read()
        if not ret or frames > max_frames: break
        frames += 1
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 1. 提取黑框
        _, mask = cv2.threshold(blurred, 60, 255, cv2.THRESH_BINARY_INV)
        
        # 【关键】把结界以外的黑块强行抹掉
        mask[:ROI_TOP, :] = 0
        mask[ROI_BOTTOM:, :] = 0
        
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        current_boxes = []
        
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < w * 0.02 or bh < 10: continue
            
            aspect = bw / float(bh)
            if not (2.0 < aspect < 4.5): continue
            
            area = cv2.contourArea(cnt)
            extent = area / float(bw * bh)
            if extent < 0.60: continue
            
            # 找亮斑
            roi = frame[by:by+bh, bx:bx+bw]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            s, v = hsv[:,:,1], hsv[:,:,2]
            bright_mask = ((s > 80) & (v > 150)).astype(np.uint8) * 255
            bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            
            b_contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid_lamps = 0
            for bc in b_contours:
                if cv2.contourArea(bc) > (bw * bh * 0.01):
                    valid_lamps += 1
            
            if valid_lamps >= 1:
                current_boxes.append((bx, by, bw, bh))
                
        # 跨帧防抖
        history.append(current_boxes)
        confirmed_boxes = []
        for box in current_boxes:
            match_count = 1
            for past_boxes in history:
                for past_box in past_boxes:
                    if calculate_iou(box, past_box) > 0.2:
                        match_count += 1
                        break
            if match_count >= 2:
                confirmed_boxes.append(box)
                
        if confirmed_boxes:
            hit_count += 1
            
        for (bx, by, bw, bh) in confirmed_boxes:
            cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (0, 255, 0), 2)
            cv2.putText(frame, "TRAFFIC LIGHT", (bx, by-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 【UI优化】把状态栏移到底部，不再遮挡画面
        cv2.rectangle(frame, (0, h-50), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, f"Frame: {frames}/{max_frames} | Confirmed: {len(confirmed_boxes)}", 
                    (20, h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    
        out.write(frame)

    cap.release()
    out.release()
    print(f"\n✅ 处理完成！命中 {hit_count} 帧。")
    print(f"👉 视频路径: {OUT_PATH}")

if __name__ == "__main__":
    main()
