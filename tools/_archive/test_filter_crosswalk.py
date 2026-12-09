#!/usr/bin/env python3
"""测试：利用行跳变法剔除掩码中的斑马线，保留车道线"""

import cv2
import numpy as np

VIDEO = "/home/pi/5G/logs/sp.mp4"
OUT = "/home/pi/5G/logs/debug/filter_crosswalk.mp4"

MIN_JUMPS = 6     # 一行至少6次黑白跳变
MIN_LINES = 3     # 连续3行判定为斑马线

def filter_crosswalk(mask):
    """过滤掩码中的斑马线横条，只保留车道线"""
    clean_mask = mask.copy()
    h, w = mask.shape[:2]
    
    continuous_valid_lines = 0
    in_crosswalk = False
    
    for i in range(h):
        row = clean_mask[i, :]
        # 计算这一行的跳变次数
        jumps = np.sum(np.abs(np.diff(row.astype(np.int16))) == 255)
        
        if jumps >= MIN_JUMPS:
            continuous_valid_lines += 1
            if continuous_valid_lines >= MIN_LINES:
                in_crosswalk = True
        else:
            continuous_valid_lines = 0
            in_crosswalk = False
            
        # 如果当前行属于斑马线区域，把这行的横向连通白块删掉
        # 但为了不切坏左右车道线，我们只清空中间那部分（或者直接清空非边缘部分）
        if in_crosswalk:
            # 把这一行的掩码全部置0（或者只置0中间段）
            clean_mask[i, int(w*0.1):int(w*0.9)] = 0 
            
    return clean_mask

def main():
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = 320, 240
    out = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W * 2, H))

    frames = 0
    print(">>> 开始测试斑马线过滤...")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            frames += 1
            
            small = cv2.resize(frame, (W, H))
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            
            # 1. 提取原始白线掩码
            # 这里用比较宽的阈值，保证红底白线都能提出来
            mask = cv2.inRange(hsv, np.array([0, 0, 150]), np.array([180, 60, 255]))
            
            # 2. 调用过滤函数
            clean_mask = filter_crosswalk(mask)
            
            # === 显示 ===
            left = small.copy()
            # 左屏：显示原始掩码提取到的白块
            left[mask > 0] = (0, 255, 0) # 绿色
            
            right = np.zeros((H, W, 3), dtype=np.uint8)
            # 右屏：显示过滤后的干净掩码
            right[clean_mask > 0] = (0, 255, 0) 
            
            if frames % 15 == 0:
                # 统计一下，如果过滤前白块多，过滤后白块少，说明起作用了
                before = cv2.countNonZero(mask)
                after = cv2.countNonZero(clean_mask)
                if before > 0:
                    print(f"[帧 {frames:4d}] 过滤前:{before} 像素 -> 过滤后:{after} 像素")
            
            out.write(np.hstack([left, right]))
            
    finally:
        cap.release()
        out.release()
        print(f"✅ 测试完毕，请查看: {OUT}")

if __name__ == "__main__":
    main()
