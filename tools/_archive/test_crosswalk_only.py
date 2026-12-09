#!/usr/bin/env python3
"""独立测试：纯视觉验证逐行跳变法检测斑马线，不影响状态机"""

import cv2
import numpy as np

VIDEO = "/home/pi/5G/logs/sp.mp4"
OUT = "/home/pi/5G/logs/debug/crosswalk_only.mp4"

# 核心参数（如果漏检，把 MIN_JUMPS 改成 4 试试）
MIN_JUMPS_PER_LINE = 6    
MIN_LINES_NEEDED = 3      

def detect_crosswalk_jumps(frame):
    h, w = frame.shape[:2]
    
    # ROI：只看画面中间那块区域
    roi_y_start = int(h * 0.40)
    roi_h = int(h * 0.35)
    roi_x_start = int(w * 0.125)
    roi_w = int(w * 0.75)
    
    roi = frame[roi_y_start:roi_y_start+roi_h, roi_x_start:roi_x_start+roi_w]
    
    # 灰度化 + 二值化提取白色
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 165, 255, cv2.THRESH_BINARY)
    
    # 去噪
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    continuous_valid_lines = 0
    found = False
    zebra_y = -1

    # 逐行跳变扫描
    for i in range(binary.shape[0]):
        row = binary[i, :]
        jumps = np.sum(np.abs(np.diff(row.astype(np.int16))) == 255)
        
        if jumps >= MIN_JUMPS_PER_LINE:
            continuous_valid_lines += 1
        else:
            continuous_valid_lines = 0

        if continuous_valid_lines >= MIN_LINES_NEEDED:
            found = True
            zebra_y = roi_y_start + i - MIN_LINES_NEEDED + 1
            break

    return found, zebra_y, binary

def main():
    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        print("视频打不开")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = 320, 240
    out = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W * 2, H))

    frames = 0
    print(">>> 开始独立视觉测试...")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            frames += 1
            small = cv2.resize(frame, (W, H))
            
            is_crosswalk, zebra_y, binary = detect_crosswalk_jumps(small)

            left = small.copy()
            right = np.zeros((H, W, 3), dtype=np.uint8)
            
            roi_y = int(H * 0.40)
            roi_h = int(H * 0.35)
            roi_x = int(W * 0.125)
            roi_w = int(W * 0.75)
            
            right[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w] = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
            
            # 画框
            cv2.rectangle(left, (roi_x, roi_y), (roi_x+roi_w, roi_y+roi_h), (255, 255, 0), 1)
            cv2.rectangle(right, (roi_x, roi_y), (roi_x+roi_w, roi_y+roi_h), (255, 255, 0), 1)
            
            if is_crosswalk:
                cv2.putText(left, "CROSSWALK!", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.line(left, (0, zebra_y), (W, zebra_y), (0, 0, 255), 2)
                cv2.line(right, (0, zebra_y), (W, zebra_y), (0, 0, 255), 2)
                if frames % 15 == 0:
                    print(f"[帧 {frames:4d}] ⚠️ 检测到斑马线！Y = {zebra_y}")
            else:
                cv2.putText(left, "Normal Road", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            out.write(np.hstack([left, right]))
            
    except KeyboardInterrupt:
        print("\n用户手动中断")
    finally:
        cap.release()
        out.release()
        print(f"✅ 测试结束，请查看视频: {OUT}")

if __name__ == "__main__":
    main()
