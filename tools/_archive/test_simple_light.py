#!/usr/bin/env python3
import cv2
import numpy as np
import os
import sys
import glob

def main():
    # 找最新的视频
    video_files = glob.glob(os.path.expanduser("~/5G/logs/*.mp4"))
    if not video_files:
        print("找不到视频")
        return
    video_path = max(video_files, key=os.path.getmtime)
    print(f"测试视频: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    out_dir = os.path.expanduser("~/5G/logs/debug/")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "simple_result.mp4")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # 1. 转HSV空间，直接提取最亮的区域（无视什么黑框）
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # 只看亮度(V通道)，亮度大于 200 的全抠出来（亮瞎眼的灯）
        _, mask_bright = cv2.threshold(hsv[:, :, 2], 200, 255, cv2.THRESH_BINARY)
        
        # 加上形态学膨胀，把散落的LED灯珠连成一个大圆
        kernel = np.ones((15, 15), np.uint8)
        mask_bright = cv2.dilate(mask_bright, kernel, iterations=1)
        
        # 2. 找轮廓
        contours, _ = cv2.findContours(mask_bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 500: # 只要够大，就是灯
                x, y, bw, bh = cv2.boundingRect(cnt)
                cx, cy = x + bw//2, y + bh//2
                
                # 3. 看一眼这个亮斑周围是什么颜色
                # 把区域裁剪出来算RGB平均值
                roi = frame[y:y+bh, x:x+bw]
                b, g, r = np.mean(roi, axis=(0, 1))
                
                color = (0, 255, 255) # 默认黄框
                text = "Light"
                if r > g and r > b: 
                    color = (0, 0, 255) # 红框
                    text = "RED"
                elif g > r and g > b:
                    color = (0, 255, 0) # 绿框
                    text = "GREEN"
                
                # 画出来
                cv2.rectangle(frame, (x, y), (x+bw, y+bh), color, 2)
                cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                
        out.write(frame)

    cap.release()
    out.release()
    print(f"处理完成，保存至: {out_path}")

if __name__ == "__main__":
    main()
