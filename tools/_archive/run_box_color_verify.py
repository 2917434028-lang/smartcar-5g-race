#!/usr/bin/env python3
import cv2
import numpy as np
import os

VIDEO_PATH = "/home/pi/5G/logs/sp2_fixed.mp4"
OUT_PATH = "/home/pi/5G/logs/debug/traffic_box_color_verify.mp4"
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
    
    print(f"✅ 黑框+颜色双重验证启动: {w}x{h}")
    
    frames = 0
    
    while True:
        ret, frame = cap.read()
        if not ret or frames > max_frames: break
        frames += 1
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 1. 提取暗区（黑壳），阈值放宽到 85
        _, mask = cv2.threshold(blurred, 85, 255, cv2.THRESH_BINARY_INV)
        
        # 2. 剔除上下边缘（防止车头阴影和天花板管道干扰）
        # 只看画面的 10% ~ 70% 高度
        mask[:int(h * 0.10), :] = 0
        mask[int(h * 0.70):, :] = 0
        
        # 3. 【关键】小核闭运算：只用 9x9，稍微连一下灯孔缝隙，千万别糊到旁边背景
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            
            # 面积过滤
            if area < (w * h * 0.0005) or area > (w * h * 0.2): continue
            
            aspect = bw / float(bh)
            # 长宽比过滤 (放宽一点限制)
            if not (1.5 < aspect < 5.5): continue
            
            # 填充度过滤：真灯壳是实心的，树冠是镂空的
            extent = area / float(bw * bh)
            if extent < 0.55: continue
            
            # ==========================================
            # 4. 框内颜色验证（终极绝杀）
            # ==========================================
            roi = frame[by:by+bh, bx:bx+bw]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            # 找红、绿、黄（不要求亮，只要饱和度够就行）
            mask_red = cv2.inRange(hsv, (0, 80, 50), (10, 255, 255)) + cv2.inRange(hsv, (160, 80, 50), (180, 255, 255))
            mask_green = cv2.inRange(hsv, (35, 80, 50), (90, 255, 255))
            mask_yellow = cv2.inRange(hsv, (15, 80, 50), (35, 255, 255))
            
            r_c = cv2.countNonZero(mask_red)
            g_c = cv2.countNonZero(mask_green)
            y_c = cv2.countNonZero(mask_yellow)
            
            max_c = max(r_c, g_c, y_c)
            # 只要有颜色的像素占整个黑框面积的 1.5% 以上，就实锤是红绿灯！
            if max_c / (bw * bh) > 0.015:
                # 判断当前是什么颜色
                label = "UNKNOWN"
                box_color = (0, 255, 255) # 黄色
                if max_c == r_c:
                    label = "RED"
                    box_color = (0, 0, 255)
                elif max_c == g_c:
                    label = "GREEN"
                    box_color = (0, 255, 0)
                elif max_c == y_c:
                    label = "YELLOW"
                    box_color = (0, 255, 255)
                    
                # 计算宽度占比（测距核心）
                ratio = bw / float(w)
                
                # 画框
                cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), box_color, 2)
                cv2.putText(frame, f"{label} | w:{ratio:.3f}", (bx, by-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)

        # 画个进度条
        cv2.putText(frame, f"Frame: {frames}/{max_frames}", (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        out.write(frame)

    cap.release()
    out.release()
    print(f"\n✅ 处理完成！")
    print(f"👉 视频路径: {OUT_PATH}")

if __name__ == "__main__":
    main()
