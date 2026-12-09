#!/usr/bin/env python3
import cv2
import numpy as np
import os
import sys
import glob
import time

# ==========================================
# V4 暴力版：放宽阈值，强行把光晕连起来
# ==========================================
class BruteforceController:
    def __init__(self):
        self.state = "APPROACHING"
        # 根据截图，绿灯光晕几乎占了屏幕高度的 1/3，宽度大概 20%
        # 我们保守一点，设定减速和停车的比例
        self.ratio_slow = 0.10   # 光斑宽度占全屏 10% 开始减速
        self.ratio_stop = 0.18   # 光斑占全屏 18% 强制刹停
        self.wait_time = 0

    def process(self, frame):
        h, w = frame.shape[:2]
        action = "GO"
        speed_limit = 1.0
        final_color = "UNKNOWN"
        max_lamp_w = 0.0

        # 1. 转HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]
        
        # 2. 提取亮斑：降低门槛到 200（防止视频压缩导致最高亮度不够）
        _, hot_mask = cv2.threshold(v_channel, 200, 255, cv2.THRESH_BINARY)
        
        # 3. 大核闭运算：用 21x21 的大核，强行把碎掉的 LED 和光晕填成一整块
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
        hot_mask = cv2.morphologyEx(hot_mask, cv2.MORPH_CLOSE, kernel)

        # 4. 找轮廓
        contours, _ = cv2.findContours(hot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        best_box = None
        max_area = 0
        
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            
            # 过滤太小（噪点）和太扁的（日光灯管反光）
            if area < 500: continue
            if bw / float(bh) > 5.0 or bh / float(bw) > 5.0: continue
            
            # 找最大的一坨亮光
            if area > max_area:
                max_area = area
                best_box = (x, y, bw, bh)

        # 5. 判色与状态机
        if best_box is not None:
            x, y, bw, bh = best_box
            max_lamp_w = bw / w
            
            # 提取这个亮斑周围的一圈区域，看它是什么颜色
            pad = 20
            x0, y0 = max(0, x-pad), max(0, y-pad)
            x1, y1 = min(w, x+bw+pad), min(h, y+bh+pad)
            roi = frame[y0:y1, x0:x1]
            
            # 转回 BGR 算均值
            b, g, r = np.mean(roi, axis=(0, 1))
            
            if r > g * 1.2 and r > 150:
                final_color = "RED"
                box_color = (0, 0, 255)
            elif g > r * 1.2 and g > 150:
                final_color = "GREEN"
                box_color = (0, 255, 0)
            else:
                # 可能是黄灯或纯白
                final_color = "UNKNOWN"
                box_color = (255, 255, 0)

            # 画框
            cv2.rectangle(frame, (x, y), (x+bw, y+bh), box_color, 3)
            cv2.putText(frame, f"{final_color}", (x, max(20, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 1, box_color, 2)

            # 状态机逻辑
            if self.state == "APPROACHING":
                if max_lamp_w >= self.ratio_slow:
                    self.state = "SLOW_DOWN"
            elif self.state == "SLOW_DOWN":
                action = "SLOW"
                speed_limit = 0.3
                if max_lamp_w >= self.ratio_stop:
                    self.state = "WAITING"
                    self.wait_time = time.time()
            elif self.state == "WAITING":
                action = "STOP"
                speed_limit = 0.0
                if final_color == "GREEN":
                    self.state = "PASSING"
                elif time.time() - self.wait_time > 12.0:
                    self.state = "PASSING"
            elif self.state == "PASSING":
                action = "GO"
                speed_limit = 0.5
                if max_lamp_w < self.ratio_slow / 2:
                    self.state = "APPROACHING"
        else:
            # 没找到亮斑
            if self.state in ["SLOW_DOWN", "WAITING"]:
                action = "STOP"
                speed_limit = 0.0

        # 渲染 UI
        color_map = {"GO": (0, 255, 0), "SLOW": (0, 255, 255), "STOP": (0, 0, 255)}
        ui_color = color_map.get(action, (255, 255, 255))
        
        cv2.rectangle(frame, (20, 20), (480, 120), (0, 0, 0), -1)
        cv2.putText(frame, f"STATE: {self.state}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ui_color, 2)
        cv2.putText(frame, f"ACTION: {action} | Speed: {speed_limit*100:.0f}%", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ui_color, 2)
        cv2.putText(frame, f"LampWidth: {max_lamp_w:.2f} | Result: {final_color}", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        return frame

def main():
    video_path = sys.argv[1] if len(sys.argv) > 1 else glob.glob(os.path.expanduser("~/5G/logs/xwf_record_*.mp4"))[0]
    print(f"🎬 测试视频: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    out_dir = os.path.expanduser("~/5G/logs/debug/")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "xwf_v4_bruteforce.mp4")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    controller = BruteforceController()
    frames = 0
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        frames += 1
        processed = controller.process(frame)
        out.write(processed)

    cap.release()
    out.release()
    print(f"\n✅ 处理完成，共 {frames} 帧。")
    print(f"👉 结果已保存至: {out_path}")

if __name__ == "__main__":
    main()
