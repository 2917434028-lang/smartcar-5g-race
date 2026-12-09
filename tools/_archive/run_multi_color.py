#!/usr/bin/env python3
import cv2
import numpy as np
import os

VIDEO_PATH = "/home/pi/5G/logs/sp2_fixed.mp4"
OUT_PATH = "/home/pi/5G/logs/debug/traffic_multi_color.mp4"
MAX_SECONDS = 50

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
    
    print(f"✅ 双色验证模式启动: {w}x{h}")
    
    frames = 0
    hit_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret or frames > max_frames: break
        frames += 1
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 1. 提取黑框候选区
        _, mask = cv2.threshold(blurred, 85, 255, cv2.THRESH_BINARY_INV)
        
        # 限制上下结界（只找中上部，防地面阴影和天花板）
        mask[:int(h * 0.10), :] = 0
        mask[int(h * 0.75):, :] = 0
        
        # 2. 稍微闭运算连一下灯孔缝隙，9x9不会糊到背景
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            
            # 基础过滤
            if area < (w * h * 0.0005) or area > (w * h * 0.2): continue
            aspect = bw / float(bh)
            if not (1.5 < aspect < 5.5): continue
            extent = area / float(bw * bh)
            if extent < 0.55: continue
            
            # ==========================================
            # 3. 你的核心逻辑：验证黑框里的颜色种类
            # ==========================================
            roi = frame[by:by+bh, bx:bx+bw]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            # 提取红、黄、绿（放宽饱和度和亮度，暗灯罩也能提出来）
            mask_red = cv2.inRange(hsv, (0, 60, 40), (10, 255, 255)) + cv2.inRange(hsv, (160, 60, 40), (180, 255, 255))
            mask_green = cv2.inRange(hsv, (35, 60, 40), (90, 255, 255))
            mask_yellow = cv2.inRange(hsv, (10, 60, 40), (35, 255, 255))
            
            # 计算各颜色的像素数量
            c_red = cv2.countNonZero(mask_red)
            c_green = cv2.countNonZero(mask_green)
            c_yellow = cv2.countNonZero(mask_yellow)
            
            # 设定阈值：每种颜色至少占黑框面积的 1%
            color_thresh = bw * bh * 0.01
            
            colors_found = 0
            found_names = []
            
            if c_red > color_thresh:
                colors_found += 1
                found_names.append("RED")
            if c_green > color_thresh:
                colors_found += 1
                found_names.append("GREEN")
            if c_yellow > color_thresh:
                colors_found += 1
                found_names.append("YELLOW")
                
            # 🔥 终极判定：必须有至少 2 种颜色！
            if colors_found >= 2:
                hit_count += 1
                ratio = bw / float(w)
                
                # 画框和文字
                cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (0, 255, 0), 2)
                label = f"MULTI-COLOR | w:{ratio:.3f}"
                cv2.putText(frame, label, (bx, by-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # 把识别到的颜色小字写在框下面
                color_str = "+".join(found_names)
                cv2.putText(frame, color_str, (bx, by+bh+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # 进度条
        cv2.putText(frame, f"Frame: {frames}/{max_frames}", (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        out.write(frame)

    cap.release()
    out.release()
    print(f"\n✅ 处理完成！共命中 {hit_count} 帧。")
    print(f"👉 视频路径: {OUT_PATH}")

if __name__ == "__main__":
    main()
