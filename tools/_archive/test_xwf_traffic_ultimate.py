#!/usr/bin/env python3
import cv2
import numpy as np
import os
import sys
import glob
import time
from collections import deque

class UltimateTrafficController:
    def __init__(self):
        self.state = "APPROACHING"
        # 【非常重要】距离标定参数 (请用实车停在1.2m处测试后修改)
        self.ratio_stop = 0.35   
        self.ratio_slow = 0.15   
        self.wait_start_time = 0
        self.state_history = deque(maxlen=5)

    def find_light_structure(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        edges = cv2.Canny(blurred, 30, 100)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        best_box = None
        max_area = 0
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            if area == 0: continue
            aspect_ratio = w / float(h)
            
            if 2.2 < aspect_ratio < 4.5 and area > 3000:
                if area > max_area:
                    max_area = area
                    best_box = (x, y, w, h)
        return best_box

    def analyze_light_status(self, frame, box):
        x, y, w, h = box
        roi = frame[y:y+h, x:x+w]
        if roi.size == 0: return "unknown"
        
        third = w // 3
        regions = {
            "red": roi[:, 0:third],
            "yellow": roi[:, third:third*2],
            "green": roi[:, third*2:w]
        }
        
        best_color = "unknown"
        max_score = 0
        
        for color_name, region_img in regions.items():
            region_hsv = cv2.cvtColor(region_img, cv2.COLOR_BGR2HSV)
            region_v = region_hsv[:, :, 2]
            
            overexp_ratio = cv2.countNonZero(cv2.threshold(region_v, 240, 255, cv2.THRESH_BINARY)[1]) / (region_img.shape[0]*region_img.shape[1])
            
            if color_name == "red":
                mask_color = cv2.inRange(region_hsv, np.array([0, 120, 80]), np.array([10, 255, 255])) + \
                             cv2.inRange(region_hsv, np.array([160, 120, 80]), np.array([180, 255, 255]))
            elif color_name == "green":
                mask_color = cv2.inRange(region_hsv, np.array([35, 120, 80]), np.array([90, 255, 255]))
            else:
                mask_color = cv2.inRange(region_hsv, np.array([15, 120, 80]), np.array([35, 255, 255]))
                
            color_ratio = cv2.countNonZero(mask_color) / (region_img.shape[0]*region_img.shape[1])
            score = overexp_ratio * 2.0 + color_ratio
            
            mean_brightness = np.mean(region_v)
            if mean_brightness < 80:
                score = 0 
                
            if score > max_score and score > 0.15:
                max_score = score
                best_color = color_name
                
        return best_color

    def update_state_machine(self, box, frame_width, detected_color):
        action = "GO"
        speed_limit = 1.0
        dist_ratio = 0.0
        
        if box is not None:
            dist_ratio = box[2] / frame_width
            if self.state == "APPROACHING":
                if dist_ratio >= self.ratio_slow:
                    self.state = "SLOW_DOWN"
            elif self.state == "SLOW_DOWN":
                action = "SLOW"
                speed_limit = 0.3
                if dist_ratio >= self.ratio_stop:
                    self.state = "WAITING"
                    self.wait_start_time = time.time()
            elif self.state == "WAITING":
                action = "STOP"
                speed_limit = 0.0
        else:
            if self.state in ["SLOW_DOWN", "WAITING"]:
                self.state = "WAITING"
                action = "STOP"
                speed_limit = 0.0

        self.state_history.append(detected_color)
        final_color = "unknown"
        if self.state_history.count("red") >= 3:
            final_color = "red"
        elif self.state_history.count("green") >= 3:
            final_color = "green"

        if self.state == "WAITING":
            action = "STOP"
            speed_limit = 0.0
            if final_color == "green":
                self.state = "PASSING"
            elif time.time() - self.wait_start_time > 12.0:
                self.state = "PASSING"
                
        elif self.state == "PASSING":
            action = "GO"
            speed_limit = 0.5
            if box is None or dist_ratio < self.ratio_slow / 2:
                self.state = "APPROACHING"

        return action, speed_limit, dist_ratio, final_color

    def process(self, frame):
        box = self.find_light_structure(frame)
        detected_color = "unknown"
        
        if box is not None:
            x, y, w, h = box
            detected_color = self.analyze_light_status(frame, box)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
            third = w // 3
            cv2.line(frame, (x+third, y), (x+third, y+h), (0, 255, 255), 1)
            cv2.line(frame, (x+2*third, y), (x+2*third, y+h), (0, 255, 255), 1)
            cv2.putText(frame, f"Color: {detected_color}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        action, speed_limit, dist_ratio, final_color = self.update_state_machine(box, frame.shape[1], detected_color)

        color_map = {"GO": (0, 255, 0), "SLOW": (0, 255, 255), "STOP": (0, 0, 255)}
        ui_color = color_map.get(action, (255, 255, 255))
        
        cv2.rectangle(frame, (20, 20), (500, 120), (0, 0, 0), -1)
        cv2.putText(frame, f"STATE: {self.state}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ui_color, 2)
        cv2.putText(frame, f"ACTION: {action} | Speed: {speed_limit*100:.0f}%", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ui_color, 2)
        cv2.putText(frame, f"DistRatio: {dist_ratio:.2f} | Result: {final_color.upper()}", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        return frame, action, speed_limit

def main():
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
        if not os.path.exists(video_path):
            print(f"❌ 视频文件不存在: {video_path}")
            return
        print(f"🎬 强制使用指定视频: {video_path}")
    else:
        video_files = glob.glob(os.path.expanduser("~/5G/logs/xwf_record_*.mp4"))
        if not video_files:
            print("❌ 找不到录像，尝试打开摄像头...")
            video_path = 0
        else:
            video_path = max(video_files, key=os.path.getmtime)
            print(f"🎬 自动使用最新测试视频: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ 无法打开视频")
        return

    out_dir = os.path.expanduser("~/5G/logs/debug/")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "xwf_traffic_ultimate_result.mp4")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (orig_w, orig_h))

    controller = UltimateTrafficController()
    frames = 0
    print("🚀 开始处理...")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            frames += 1
            processed_frame, action, speed_limit = controller.process(frame)
            out.write(processed_frame)
    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        print(f"\n✅ 处理结束，共 {frames} 帧。")
        print(f"👉 结果已保存至: {out_path}")

if __name__ == "__main__":
    main()
