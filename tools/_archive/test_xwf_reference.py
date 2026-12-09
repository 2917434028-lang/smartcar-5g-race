#!/usr/bin/env python3
import cv2
import numpy as np
import glob
import os

def main():
    # 自动寻找最新的录像
    video_files = glob.glob(os.path.expanduser("~/5G/logs/xwf_record_*.mp4"))
    if not video_files:
        print("❌ 找不到录像")
        return
    video_path = max(video_files, key=os.path.getmtime)
    print(f"🎬 测试视频: {video_path}")
    
    out_path = os.path.expanduser("~/5G/logs/debug/xwf_reference_result.mp4")
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 保持原分辨率，防止视频损坏打不开
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (orig_w, orig_h))

    frames = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            frames += 1
            
            height, width = frame.shape[:2]
            total_area = height * width

            # ==========================================
            # 1. 红绿灯识别 (基于 HSV 颜色空间)
            # ==========================================
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            # 红色区间
            lower_red1 = np.array([0, 100, 100])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([160, 100, 100])
            upper_red2 = np.array([180, 255, 255])

            # 绿色区间
            lower_green = np.array([40, 100, 100])
            upper_green = np.array([90, 255, 255])

            mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
            mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
            mask_red = cv2.bitwise_or(mask_red1, mask_red2)
            mask_green = cv2.inRange(hsv, lower_green, upper_green)

            # 寻找红灯
            is_red_light = False
            contours_red, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours_red:
                area = cv2.contourArea(cnt)
                if area > 500: 
                    x, y, w, h = cv2.boundingRect(cnt)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 3)
                    cv2.putText(frame, f"RED ({int(area)})", (x, max(20, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    is_red_light = True
                    break 

            # 寻找绿灯
            is_green_light = False
            contours_green, _ = cv2.findContours(mask_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours_green:
                area = cv2.contourArea(cnt)
                if area > 500:
                    x, y, w, h = cv2.boundingRect(cnt)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
                    cv2.putText(frame, f"GREEN ({int(area)})", (x, max(20, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    is_green_light = True
                    break

            # ==========================================
            # 2. 黑色盒子/障碍物识别
            # ==========================================
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _, thresh_black = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
            kernel = np.ones((5,5), np.uint8)
            thresh_black = cv2.morphologyEx(thresh_black, cv2.MORPH_OPEN, kernel)

            contours_black, _ = cv2.findContours(thresh_black, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            is_obstacle_large = False
            for cnt in contours_black:
                area = cv2.contourArea(cnt)
                area_ratio = area / total_area
                if area_ratio > 0.15: 
                    x, y, w, h = cv2.boundingRect(cnt)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 3)
                    cv2.putText(frame, f"BLACK ({area_ratio*100:.1f}%)", (x, max(20, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    is_obstacle_large = True

            # ==========================================
            # 3. 决策逻辑
            # ==========================================
            status_text = "GO"
            color = (0, 255, 0)
            if is_red_light or is_obstacle_large:
                status_text = "STOP"
                color = (0, 0, 255)

            cv2.rectangle(frame, (10, 10), (250, 60), (0, 0, 0), -1)
            cv2.putText(frame, f"ACTION: {status_text}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
            
            if frames % 30 == 0:
                print(f"帧 {frames}: {status_text} | 红灯={is_red_light} 黑块={is_obstacle_large}")

            out.write(frame)
            
    finally:
        cap.release()
        out.release()
        print(f"\n✅ 处理结束，共 {frames} 帧。")
        print(f"👉 请直接双击打开: {out_path}")

if __name__ == "__main__":
    main()
