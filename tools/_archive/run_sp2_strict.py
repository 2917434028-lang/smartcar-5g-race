#!/usr/bin/env python3
import cv2
import numpy as np
import os
from collections import deque

VIDEO_PATH = "/home/pi/5G/logs/sp2_fixed.mp4"
OUT_PATH = "/home/pi/5G/logs/debug/traffic_sp2_strict.mp4"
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
    if not cap.isOpened():
        cap = cv2.VideoCapture(VIDEO_PATH, cv2.CAP_FFMPEG)
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(fps * MAX_SECONDS)
    
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out = cv2.VideoWriter(OUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    print(f"✅ 严格模式启动: {w}x{h} @ {fps}fps, 处理前 {MAX_SECONDS} 秒")
    
    frames = 0
    hit_count = 0
    
    # 用于跨帧确认的历史记录队列 (保存最近5帧的检测结果)
    history = deque(maxlen=5) 
    
    while True:
        ret, frame = cap.read()
        if not ret or frames > max_frames: break
        frames += 1
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 1. 极度严格的黑框提取
        _, mask = cv2.threshold(blurred, 60, 255, cv2.THRESH_BINARY_INV)
        # 闭运算把三个灯孔连成一个整体
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        current_boxes = []
        
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < w * 0.02 or bh < 10: continue # 太小的不要
            
            aspect = bw / float(bh)
            # 2. 锁死长宽比：红绿灯必定是横长条
            if not (2.0 < aspect < 4.5): continue
            
            # 3. 填充度检验：面积必须占外接矩形的 60% 以上，干掉奇形怪状的阴影
            area = cv2.contourArea(cnt)
            extent = area / float(bw * bh)
            if extent < 0.60: continue
            
            # 4. 灯孔检验：必须在框内找到高饱和度的亮斑
            roi = frame[by:by+bh, bx:bx+bw]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            s, v = hsv[:,:,1], hsv[:,:,2]
            
            # 必须要亮(V>150) 且 颜色鲜艳(S>80)，纯白反光不行
            bright_mask = ((s > 80) & (v > 150)).astype(np.uint8) * 255
            bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            
            # 亮斑的连通域
            b_contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid_lamps = 0
            for bc in b_contours:
                if cv2.contourArea(bc) > (bw * bh * 0.01): # 亮斑至少占框的 1%
                    valid_lamps += 1
            
            if valid_lamps >= 1:
                current_boxes.append((bx, by, bw, bh))
                
        # 5. 跨帧防抖确认
        history.append(current_boxes)
        confirmed_boxes = []
        
        for box in current_boxes:
            match_count = 1
            # 去历史里找有没有匹配的
            for past_boxes in history:
                for past_box in past_boxes:
                    if calculate_iou(box, past_box) > 0.2:
                        match_count += 1
                        break
            if match_count >= 2: # 只要这帧和上一帧都检测到，就画框（放宽到2帧）
                confirmed_boxes.append(box)
                
        # 画框
        if confirmed_boxes:
            hit_count += 1
            
        for (bx, by, bw, bh) in confirmed_boxes:
            cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (0, 255, 0), 2)
            cv2.putText(frame, "TRAFFIC LIGHT", (bx, by-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 左上角状态显示
        cv2.putText(frame, f"Frame: {frames}/{max_frames} | Confirmed: {len(confirmed_boxes)}", 
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        out.write(frame)

    cap.release()
    out.release()
    print(f"\n✅ 处理完成！命中 {hit_count} 帧。")
    print(f"👉 视频路径: {OUT_PATH}")

if __name__ == "__main__":
    main()
