#!/usr/bin/env python3
import cv2
import numpy as np
import os
import sys
import glob
import time
from collections import deque

class HeavyDutyTrafficController:
    def __init__(self):
        self.state = "APPROACHING"
        # 基于当前视频画面的估算比例
        # 截图图1中，黑框几乎占了屏幕宽度的 60% 以上
        self.ratio_stop = 0.45   # 距离极近，必须刹车
        self.ratio_slow = 0.25   # 距离较近，开始减速
        self.wait_start_time = 0
        self.state_history = deque(maxlen=5)

    def find_light_structure(self, frame):
        """
        暴力找黑框：不找边缘，直接找画面里的大块暗区
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # 中度模糊，抹平灯孔里的LED细节，让整个外壳变成一个完整的色块
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        
        # 阈值提取暗部：灰度值低于 70 的全部变白(255)
        _, mask_black = cv2.threshold(blurred, 70, 255, cv2.THRESH_BINARY_INV)
        
        # 闭运算填补内部细节（比如亮度偏高的灯孔），确保连通性
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
        mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(mask_black, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        best_box = None
        max_area = 0
        h_img, w_img = frame.shape[:2]
        
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            
            # 过滤掉太小或占满全屏的轮廓
            if area < 3000 or area > (w_img * h_img * 0.8): 
                continue
                
            aspect_ratio = w / float(h)
            # 红绿灯是个横条，宽高比通常大于 2
            if 2.0 < aspect_ratio < 4.5:
                # 确认这个黑框里确实有“亮光”（哪怕没亮灯，也有反光）
                roi_gray = gray[y:y+h, x:x+w]
                # 如果整个框里全是死的黑，那可能是桌子；如果有高于180的亮点，肯定是灯
                if np.max(roi_gray) > 180 or area > 10000:
                    if area > max_area:
                        max_area = area
                        best_box = (x, y, w, h)
        return best_box

    def analyze_light_status(self, frame, box):
        """
        找到框之后，看左中右谁最亮
        """
        x, y, w, h = box
        # 向外扩展一点点，确保边缘的光晕包进来
        x1, y1 = max(0, x-int(w*0.05)), max(0, y-int(h*0.1))
        x2, y2 = min(frame.shape[1], x+w+int(w*0.05)), min(frame.shape[0], y+h+int(h*0.1))
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0: return "unknown"
        
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        h_chan = hsv[:, :, 0]
        
        # 切三份
        third = roi.shape[1] // 3
        regions = {
            "red": (0, third),
            "yellow": (third, third*2),
            "green": (third*2, roi.shape[1])
        }
        
        best_color = "unknown"
        max_score = 0
        
        for color_name, (start_x, end_x) in regions.items():
            reg_hsv = hsv[:, start_x:end_x]
            reg_v = v[:, start_x:end_x]
            
            # 1. 算亮度：过曝的中心都是 240 以上的白斑
            bright_mask = cv2.inRange(reg_v, 220, 255)
            bright_ratio = cv2.countNonZero(bright_mask) / (reg_v.shape[0] * reg_v.shape[1])
            
            # 2. 算颜色
            if color_name == "red":
                # 红色包含两个色相区间
                mask = cv2.inRange(reg_hsv, np.array([0, 100, 80]), np.array([10, 255, 255])) + \
                       cv2.inRange(reg_hsv, np.array([160, 100, 80]), np.array([180, 255, 255]))
            elif color_name == "green":
                mask = cv2.inRange(reg_hsv, np.array([35, 100, 80]), np.array([90, 255, 255]))
            else: # yellow
                mask = cv2.inRange(reg_hsv, np.array([15, 100, 80]), np.array([35, 255, 255]))
                
            color_ratio = cv2.countNonZero(mask) / (reg_v.shape[0] * reg_v.shape[1])
            
            # 计算得分
            score = bright_ratio * 2.0 + color_ratio
            mean_bright = np.mean(reg_v)
            
            # 如果区域整体暗摸摸的，直接零分
            if mean_bright < 70:
                score = 0
                
            if score > max_score:
                max_score = score
                best_color = color_name
                
        # 分数太低说明都没亮，或者被遮挡了
        if max_score < 0.05: 
            return "unknown"
            
        return best_color

    def process(self, frame):
        h, w = frame.shape[:2]
        action = "GO"
        speed_limit = 1.0
        
        box = self.find_light_structure(frame)
        detected_color = "unknown"
        dist_ratio = 0.0
        
        if box is not None:
            x, y, bw, bh = box
            dist_ratio = bw / w
            detected_color = self.analyze_light_status(frame, box)
            
            # 画框和分割线
            cv2.rectangle(frame, (x, y), (x+bw, y+bh), (0, 255, 255), 2)
            third = bw // 3
            cv2.line(frame, (x+third, y), (x+third, y+bh), (0, 255, 255), 2)
            cv2.line(frame, (x+2*third, y), (x+2*third, y+bh), (0, 255, 255), 2)
            cv2.putText(frame, f"Box Find!", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # 状态机
        self.state_history.append(detected_color)
        final_color = "unknown"
        if self.state_history.count("red") >= 3: final_color = "red"
        if self.state_history.count("green") >= 3: final_color = "green"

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
            if final_color == "green":
                self.state = "PASSING"
            elif time.time() - self.wait_start_time > 12.0: # 12秒超时防呆
                self.state = "PASSING"
        elif self.state == "PASSING":
            action = "GO"
            speed_limit = 0.5
            if box is None or dist_ratio < self.ratio_slow / 2:
                self.state = "APPROACHING"

        # UI
        color_map = {"GO": (0, 255, 0), "SLOW": (0, 255, 255), "STOP": (0, 0, 255)}
        ui_color = color_map.get(action, (255, 255, 255))
        
        cv2.rectangle(frame, (20, 20), (480, 120), (0, 0, 0), -1)
        cv2.putText(frame, f"STATE: {self.state}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ui_color, 2)
        cv2.putText(frame, f"ACTION: {action} | Speed: {speed_limit*100:.0f}%", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ui_color, 2)
        cv2.putText(frame, f"DistRatio: {dist_ratio:.2f} | Result: {final_color.upper()}", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        return frame

def main():
    video_path = ""
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        video_files = glob.glob(os.path.expanduser("~/5G/logs/xwf_record_*.mp4"))
        if video_files:
            video_path = max(video_files, key=os.path.getmtime)
        else:
            print("❌ 找不到录像")
            return

    print(f"🎬 处理视频: {video_path}")
    cap = cv2.VideoCapture(video_path)
    out_dir = os.path.expanduser("~/5G/logs/debug/")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "xwf_traffic_v3_result.mp4")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (orig_w, orig_h))

    controller = HeavyDutyTrafficController()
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
