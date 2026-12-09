#!/usr/bin/env python3
import cv2
import numpy as np
import os

VIDEO_PATH = "/home/pi/5G/logs/sp2_fixed.mp4"
OUT_PATH = "/home/pi/5G/logs/debug/traffic_box_brutal.mp4"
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
    # 视频宽度变成原来的两倍，左边原图，右边掩码图
    out = cv2.VideoWriter(OUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w * 2, h))
    
    print(f"✅ 暴力黑框检测启动: {w}x{h}")
    
    frames = 0
    
    while True:
        ret, frame = cap.read()
        if not ret or frames > max_frames: break
        frames += 1
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 1. 提取暗区（黑壳），阈值设到 85，稍微宽一点
        _, mask = cv2.threshold(blurred, 85, 255, cv2.THRESH_BINARY_INV)
        
        # 2. 开运算去噪点，切断细碎的黑线（比如天上的电线）
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        
        # 3. 【核心大招】巨型矩形核闭运算！
        # 使用 (51, 31) 的大核，能把巨大的红黄绿灯孔彻底填死
        # 这样无论灯多亮，外壳都会变成一个实心的大黑块
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (51, 31))
        mask_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        
        contours, _ = cv2.findContours(mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        best_box = None
        max_area = 0
        
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            
            # 面积过滤：太小的噪点不要，占满屏幕一半以上的也不要
            if area < (w * h * 0.001) or area > (w * h * 0.5): continue
            
            aspect = bw / float(bh)
            # 长宽比过滤：红绿灯外壳必定是横着的（宽是高的 1.8 倍到 5 倍之间）
            if not (1.8 < aspect < 5.5): continue
            
            # 直接找面积最大的那个
            if area > max_area:
                max_area = area
                best_box = (bx, by, bw, bh)
                
        # 画图
        vis = frame.copy()
        mask_vis = cv2.cvtColor(mask_closed, cv2.COLOR_GRAY2BGR)
        
        if best_box is not None:
            bx, by, bw, bh = best_box
            # 计算这个框占画面宽度的比例（用来作为停车测距的依据！）
            ratio = bw / float(w)
            
            # 在左图画出绿框
            cv2.rectangle(vis, (bx, by), (bx+bw, by+bh), (0, 255, 0), 3)
            cv2.putText(vis, f"RATIO: {ratio:.3f}", (bx, by-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # 在右图画红框，表示算法提取到的黑块位置
            cv2.rectangle(mask_vis, (bx, by), (bx+bw, by+bh), (0, 0, 255), 3)
            
        # 底部UI
        cv2.putText(vis, f"Frame: {frames}/{max_frames}", (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        # 左右拼接
        combined = np.hstack((vis, mask_vis))
        out.write(combined)

    cap.release()
    out.release()
    print(f"\n✅ 处理完成！")
    print(f"👉 视频路径: {OUT_PATH}")

if __name__ == "__main__":
    main()
