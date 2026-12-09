#!/usr/bin/env python3
import cv2
import os
import sys
import numpy as np
from collections import Counter
sys.path.insert(0, '/home/pi/5G')
from vision.track import TrackDetector

def main():
    video_path = "/home/pi/5G/logs/sp2_fixed.mp4"
    if not os.path.exists(video_path):
        print("找不到视频，跳过回归")
        return

    cap = cv2.VideoCapture(video_path)
    det = TrackDetector(width=320, height=240)
    
    total = 0
    valid = 0
    reasons = Counter()
    conf_sum = 0.0
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame, (320, 240))
        total += 1
        
        info = det.detect(frame)
        if info.valid:
            valid += 1
            conf_sum += info.confidence
        else:
            reasons[info.reason] += 1
            
    cap.release()
    print("\n=== 回归测试统计 ===")
    print(f"总帧数: {total}")
    print(f"有效帧数: {valid}")
    print(f"有效率: {valid/total*100:.1f}%")
    print(f"有效帧平均置信度: {conf_sum/max(1,valid):.2f}")
    print(f"失效原因分布: {dict(reasons)}")

if __name__ == "__main__":
    main()
