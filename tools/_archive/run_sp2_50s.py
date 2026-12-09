#!/usr/bin/env python3
import cv2
import numpy as np
import os

# 🔥 换成 sp2_fixed.mp4
VIDEO_PATH = "/home/pi/5G/logs/sp2_fixed.mp4"
OUT_PATH = "/home/pi/5G/logs/debug/traffic_sp2_50s.mp4"
MAX_SECONDS = 50  # 只处理前 50 秒

def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"❌ 找不到视频: {VIDEO_PATH}")
        return
        
    # 依次尝试默认、FFMPEG、GStreamer 后端
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        cap = cv2.VideoCapture(VIDEO_PATH, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(VIDEO_PATH, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        print("❌ 视频彻底打不开，文件可能损坏！")
        return
        
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 计算 50 秒对应的最大帧数
    max_frames = int(fps * MAX_SECONDS)
    print(f"⏱️ 设定处理时长: {MAX_SECONDS} 秒 (约 {max_frames} 帧)")
    
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out = cv2.VideoWriter(OUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    if not out.isOpened():
        print(f"❌ 无法创建视频写入器，请检查目录权限: {OUT_PATH}")
        return

    print(f"✅ 视频已读入: {w}x{h} @ {fps}fps")
    print(f"📁 正在写入至: {OUT_PATH}")
    
    frames = 0
    hits = 0
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        frames += 1
        
        # 到达 50 秒直接跳出
        if frames > max_frames:
            print(f"⏹️ 已到达 {MAX_SECONDS} 秒，停止处理。")
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(gray, 72, 255, cv2.THRESH_BINARY_INV)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        hit_this_frame = False
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < w * 0.015 or bh < 10: continue
            
            aspect = bw / float(bh)
            if 1.6 < aspect < 4.8:
                roi = frame[by:by+bh, bx:bx+bw]
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                s, v = hsv[:,:,1], hsv[:,:,2]
                bright_mask = ((s > 85) & (v > 100)).astype(np.uint8) * 255
                
                if cv2.countNonZero(bright_mask) > (bw * bh * 0.02):
                    cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (0, 255, 0), 3)
                    cv2.putText(frame, "LIGHT", (bx, by-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    hit_this_frame = True

        if hit_this_frame:
            hits += 1

        # 画个进度条信息在画面上
        cv2.putText(frame, f"Frame: {frames}/{max_frames} | Hit: {hits}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        out.write(frame)

    cap.release()
    out.release()
    print(f"\n✅ 处理完成！共处理 {frames} 帧，命中 {hits} 帧（{hits/max(1,frames)*100:.1f}%）。")
    print(f"👉 视频文件绝对路径为: {OUT_PATH}")

if __name__ == "__main__":
    main()
