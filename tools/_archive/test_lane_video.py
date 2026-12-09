#!/usr/bin/env python3
"""强化版巡线测试：过滤横向斑马线，提纯白线，输出干净掩码"""

import cv2
import numpy as np
import sys
import yaml

sys.path.insert(0, '/home/pi/5G')
from vision.pipeline import VisionPipeline

def filter_crosswalk(mask):
    """过滤掉横向的斑马线，只保留纵向的车道线"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_mask = np.zeros_like(mask)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # 核心逻辑：斑马线是长条横向的（宽 > 高）。
        # 正常车道线由于透视，通常是纵向的（高 > 宽）。
        # 我们过滤掉 宽大于高 1.5 倍的白色块。
        if h > w * 0.8:  
            cv2.drawContours(clean_mask, [cnt], -1, 255, -1)
    return clean_mask

def main():
    video_path = "/home/pi/5G/logs/sp.mp4"
    out_path = "/home/pi/5G/logs/debug/lane_test_v4.mp4"
    
    with open("/home/pi/5G/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
        
    pipeline = VisionPipeline(cfg.get("vision", {}))
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = 320, 240
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W * 2, H))
    
    print(f">>> 开始测试强化版视觉: {video_path}")
    frames = 0
    
    # ROI 下移，避开头部的建筑和远处的干扰
    ROI_TOP = int(H * 0.55) 
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
                
            frames += 1
            small = cv2.resize(frame, (W, H))
            
            # 1. 主程序结果
            perce = pipeline.process(small)
            lane = perce.lane
            
            # --- 左屏 ---
            left = small.copy()
            cv2.line(left, (0, ROI_TOP), (W, ROI_TOP), (255, 255, 0), 1)
            
            if lane.valid:
                color = (0, 255, 0)
                cx = int(lane.center_px)
                cv2.line(left, (cx, H), (cx, ROI_TOP), color, 2)
                cv2.putText(left, f"Err: {lane.error_px:.0f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            else:
                cv2.putText(left, "Lane: LOST", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                
            # --- 右屏：强化掩码 ---
            roi = small[ROI_TOP:H, :]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            # 💡 提取白线：亮度 > 160，饱和度 < 40 (红底没有低饱和高亮的特征)
            mask = cv2.inRange(hsv, np.array([0, 0, 160]), np.array([180, 40, 255]))
            
            # 💡 强力闭运算：把断线硬连起来
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            
            # 💡 过滤斑马线干扰
            mask = filter_crosswalk(mask)
            
            right = np.zeros((H, W, 3), dtype=np.uint8)
            right[ROI_TOP:H, :] = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            
            combined = np.hstack([left, right])
            out.write(combined)
            
            if frames % 60 == 0:
                print(f"帧 {frames}: Lane={'OK' if lane.valid else 'LOST'}, 掩码像素数={cv2.countNonZero(mask)}")
                
    finally:
        cap.release()
        out.release()
        print(f"✅ 完成，请查看: {out_path}")

if __name__ == "__main__":
    main()
