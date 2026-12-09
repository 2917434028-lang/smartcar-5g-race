#!/usr/bin/env python3
import cv2
import numpy as np
import os
from collections import deque

VIDEO_PATH = "/home/pi/5G/logs/sp2_fixed.mp4"
OUT_PATH = "/home/pi/5G/logs/debug/traffic_box_only.mp4"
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
    
    print(f"✅ 纯黑框外形检测启动: {w}x{h}")
    
    frames = 0
    hit_count = 0
    history = deque(maxlen=5) 
    
    # 【结界】只在画面高度 10% ~ 70% 之间寻找（红绿灯悬挂高度通常在这里）
    ROI_TOP = int(h * 0.10)
    ROI_BOTTOM = int(h * 0.70)
    
    while True:
        ret, frame = cap.read()
        if not ret or frames > max_frames: break
        frames += 1
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        
        # 1. 提取黑块（阈值设为 75，提取偏暗的区域）
        _, mask = cv2.threshold(blurred, 75, 255, cv2.THRESH_BINARY_INV)
        
        # 限制 ROI 区域
        mask[:ROI_TOP, :] = 0
        mask[ROI_BOTTOM:, :] = 0
        
        # 2. 大核闭运算：把红绿灯的三个圆孔以及螺丝孔全部填满，连成一个严丝合缝的矩形
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        # 开运算：去掉周围连带的细小黑边（比如线缆）
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        current_boxes = []
        
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            
            # 面积过滤：太小不要，太大直接占满半个屏幕的也不要（比如大黑幕）
            if bw * bh < (w * h * 0.001) or bw * bh > (w * h * 0.4): continue
            
            aspect = bw / float(bh)
            # 3. 长宽比过滤：红绿灯的外壳绝对是个横条（卡在 2.0 到 4.5 之间）
            if not (2.0 < aspect < 4.5): continue
            
            # 4. 填充度过滤（Extent）：轮廓面积 / 外接矩形面积
            # 真黑框是实心的，填充度极高（> 0.70）。阴影和树枝是镂空的，填充度很低。
            area = cv2.contourArea(cnt)
            extent = area / float(bw * bh)
            if extent < 0.70: continue
            
            # 经过上面三重物理过滤，留下来的基本 99% 就是红绿灯黑壳了
            current_boxes.append((bx, by, bw, bh))
                
        # 5. 跨帧防抖
        history.append(current_boxes)
        confirmed_boxes = []
        for box in current_boxes:
            match_count = 1
            for past_boxes in history:
                for past_box in past_boxes:
                    if calculate_iou(box, past_box) > 0.2:
                        match_count += 1
                        break
            if match_count >= 2: # 至少两帧匹配
                confirmed_boxes.append(box)
                
        if confirmed_boxes:
            hit_count += 1
            
        for (bx, by, bw, bh) in confirmed_boxes:
            cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (0, 255, 0), 2)
            # 计算宽度占比，这个值后续直接传给状态机做停车判断！
            width_ratio = bw / float(w)
            cv2.putText(frame, f"BOX | w:{width_ratio:.2f}", (bx, by-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 底部UI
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
