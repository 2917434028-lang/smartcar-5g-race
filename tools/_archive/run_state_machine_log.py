#!/usr/bin/env python3
import cv2
import numpy as np
import os
from dataclasses import dataclass

VIDEO_PATH = "/home/pi/5G/logs/sp2_fixed.mp4"
OUT_PATH = "/home/pi/5G/logs/debug/traffic_state_machine_log.mp4"
MAX_SECONDS = 50

@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
    colors: str = ""

def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0]+a[2], b[0]+b[2]), min(a[1]+a[3], b[1]+b[3])
    if x2 <= x1 or y2 <= y1: return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return inter / float(a[2]*a[3] + b[2]*b[3] - inter)

class StrictDetector:
    def __init__(self):
        self.cfg = dict(
            work_width=960, v_max=65, open_k=3, close_w=3, close_h=3, close_iter=1,
            min_width_r=0.015, aspect_min=1.8, aspect_max=4.8, extent_min=0.55,
            tilt_max=20.0, dark_ratio_min=0.45, max_boxes=3, nms_iou=0.45
        )

    def black_mask(self, bgr):
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(gray, self.cfg["v_max"], 255, cv2.THRESH_BINARY_INV)
        
        mask_roi = np.zeros_like(mask)
        roi_y1, roi_y2 = 0, int(h * 0.75)             
        roi_x1, roi_x2 = int(w * 0.20), int(w * 0.80) 
        mask_roi[roi_y1:roi_y2, roi_x1:roi_x2] = 255
        mask = cv2.bitwise_and(mask, mask_roi)

        kk = self.cfg["open_k"]
        if kk > 1: mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((kk, kk), np.uint8))
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (self.cfg["close_w"], self.cfg["close_h"]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=self.cfg["close_iter"])
        return mask, (roi_x1, roi_y1, roi_x2, roi_y2)

    def verify_horizontal_colors(self, bgr, x, y, w, h):
        roi = bgr[y:y+h, x:x+w]
        if roi.size == 0: return None
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        m_red = cv2.inRange(hsv, (0, 80, 50), (10, 255, 255)) + cv2.inRange(hsv, (160, 80, 50), (180, 255, 255))
        m_green = cv2.inRange(hsv, (35, 80, 50), (90, 255, 255))
        m_yellow = cv2.inRange(hsv, (10, 80, 50), (35, 255, 255))
        
        kernel = np.ones((3,3), np.uint8)
        m_red = cv2.morphologyEx(m_red, cv2.MORPH_OPEN, kernel)
        m_green = cv2.morphologyEx(m_green, cv2.MORPH_OPEN, kernel)
        m_yellow = cv2.morphologyEx(m_yellow, cv2.MORPH_OPEN, kernel)

        valid_centers = []
        for mask, name in [(m_red, "R"), (m_yellow, "Y"), (m_green, "G")]:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours: continue
            best_cnt = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(best_cnt)
            if area > (w * h * 0.015):
                bx, by, bw, bh = cv2.boundingRect(best_cnt)
                if bx > 2 and by > 2 and bx+bw < w-2 and by+bh < h-2:
                    valid_centers.append((bx + bw/2.0, by + bh/2.0, name))
                    
        if len(valid_centers) >= 2:
            y_coords = [c[1] for c in valid_centers]
            if (max(y_coords) - min(y_coords)) < h * 0.30:
                return "".join([c[2] for c in valid_centers])
        return None

    def detect(self, bgr):
        if bgr is None or bgr.size == 0: return [], None
        H, W = bgr.shape[:2]
        scale = 1.0
        if self.cfg["work_width"] and W > self.cfg["work_width"]:
            scale = self.cfg["work_width"] / float(W)
            small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else: small = bgr
        h, w = small.shape[:2]
        
        mask, roi_coords = self.black_mask(small)
        cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        cands = []
        
        for cnt in cnts:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < self.cfg["min_width_r"] * w or bh < 10: continue
            area = cv2.contourArea(cnt)
            if area <= 0: continue
            aspect = bw / float(bh)
            extent = area / float(bw * bh)
            
            if not (self.cfg["aspect_min"] <= aspect <= self.cfg["aspect_max"]): continue
            if extent < self.cfg["extent_min"]: continue
            
            color_str = self.verify_horizontal_colors(small, bx, by, bw, bh)
            if color_str is None: continue
            
            inv = 1.0 / scale
            cands.append(Box(int(bx*inv), int(by*inv), int(bw*inv), int(bh*inv), colors=color_str))
            
        cands.sort(key=lambda b: b.w * b.h, reverse=True)
        keep = []
        for b in cands:
            if all(_iou((b.x, b.y, b.w, b.h), (k.x, k.y, k.w, k.h)) < self.cfg["nms_iou"] for k in keep): keep.append(b)
            if len(keep) >= self.cfg["max_boxes"]: break
            
        scaled_roi = (int(roi_coords[0]/scale), int(roi_coords[1]/scale), int(roi_coords[2]/scale), int(roi_coords[3]/scale))
        return keep, scaled_roi

class TrafficStateMachine:
    def __init__(self):
        self.state = "APPROACHING"
        self.green_confirm_count = 0
        
        # ==========================================
        # ⚠️ 标定参数 (必须根据实车情况修改！)
        # ==========================================
        self.ratio_stop = 0.32   
        self.ratio_slow = 0.18   
        
    def update(self, box, frame_width):
        action = "GO"
        speed = 1.0
        current_ratio = 0.0
        detected_color = ""

        if box is not None:
            current_ratio = box.w / float(frame_width)
            detected_color = box.colors
            
            if self.state == "APPROACHING":
                if current_ratio >= self.ratio_slow:
                    self.state = "SLOW_DOWN"
                    
            elif self.state == "SLOW_DOWN":
                action = "SLOW"
                speed = 0.3
                if current_ratio >= self.ratio_stop:
                    self.state = "WAITING"
                    
            elif self.state == "WAITING":
                action = "STOP"
                speed = 0.0
                if "G" in detected_color and "R" not in detected_color:
                    self.green_confirm_count += 1
                    if self.green_confirm_count > 5:
                        self.state = "PASSING"
                else:
                    self.green_confirm_count = 0
                    
            elif self.state == "PASSING":
                action = "GO"
                speed = 0.5
                if current_ratio < self.ratio_slow / 2 or box is None:
                    self.state = "APPROACHING"
        else:
            if self.state in ["SLOW_DOWN", "WAITING"]:
                action = "STOP"
                speed = 0.0

        return action, speed, current_ratio, detected_color

def draw(bgr, boxes, roi, sm_state, action, speed, ratio, colors):
    out = bgr.copy()
    if roi:
        cv2.rectangle(out, (roi[0], roi[1]), (roi[2], roi[3]), (255, 100, 0), 1)
        
    for b in boxes:
        cv2.rectangle(out, (b.x, b.y), (b.x + b.w, b.y + b.h), (0, 255, 0), 2)
        cv2.putText(out, f"{b.colors} | w:{ratio:.3f}", (b.x, b.y-6 if b.y>16 else b.y+b.h+16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
    color_map = {"GO": (0, 255, 0), "SLOW": (0, 255, 255), "STOP": (0, 0, 255)}
    ui_color = color_map.get(action, (255, 255, 255))
    
    cv2.rectangle(out, (20, 20), (500, 120), (0, 0, 0), -1)
    cv2.putText(out, f"STATE: {sm_state} | ACTION: {action}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ui_color, 2)
    cv2.putText(out, f"Speed: {speed*100:.0f}% | Ratio: {ratio:.3f}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(out, f"Seen: {colors}", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    
    return out

def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened(): cap = cv2.VideoCapture(VIDEO_PATH, cv2.CAP_FFMPEG)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(fps * MAX_SECONDS)
    
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out = cv2.VideoWriter(OUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    det = StrictDetector()
    sm = TrafficStateMachine()
    frames = 0
    
    print(f"🎬 开始处理视频: {VIDEO_PATH}")
    print(f"⚙️ 设定: 减速比例={sm.ratio_slow}, 停车比例={sm.ratio_stop}")
    print("-" * 60)
    print(f"{'帧号':<6} | {'状态机':<12} | {'动作':<6} | {'测距比例(w)':<10} | {'颜色'}")
    print("-" * 60)
    
    last_state = sm.state
    
    while True:
        ret, frame = cap.read()
        if not ret or frames > max_frames: break
        frames += 1
        
        boxes, roi = det.detect(frame)
        best_box = boxes[0] if boxes else None
        
        action, speed, ratio, colors = sm.update(best_box, w)
        
        # ==========================================
        # 🔥 日志打印核心逻辑
        # ==========================================
        # 1. 只要状态发生了切换，绝对打一条日志
        # 2. 或者每 30 帧（约1秒）打印一次，方便看测距比例变化
        if sm.state != last_state:
            print(f"🚀 状态切换! [帧 {frames:4d}] | {last_state:<12} -> {sm.state:<12} | 动作:{action} | Ratio:{ratio:.3f}")
            last_state = sm.state
        elif frames % 30 == 0 and best_box is not None:
            print(f"   [帧 {frames:4d}] | {sm.state:<12} | {action:<6} | {ratio:.3f}      | {colors}")
        
        vis = draw(frame, boxes, roi, sm.state, action, speed, ratio, colors)
        out.write(vis)

    cap.release()
    out.release()
    print("-" * 60)
    print(f"✅ 状态机测试完成！")
    print(f"👉 视频路径: {OUT_PATH}")

if __name__ == "__main__":
    main()
cat << 'EOF' > ~/5G/tools/run_sm_log.py
#!/usr/bin/env python3
import cv2
import numpy as np
import os
from dataclasses import dataclass

VIDEO_PATH = "/home/pi/5G/logs/sp2_fixed.mp4"
OUT_PATH = "/home/pi/5G/logs/debug/traffic_sm_log.mp4"
MAX_SECONDS = 50

@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
    colors: str = ""

def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0]+a[2], b[0]+b[2]), min(a[1]+a[3], b[1]+b[3])
    if x2 <= x1 or y2 <= y1: return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return inter / float(a[2]*a[3] + b[2]*b[3] - inter)

def black_mask(bgr):
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(gray, 65, 255, cv2.THRESH_BINARY_INV)
    
    mask_roi = np.zeros_like(mask)
    mask_roi[0:int(h * 0.75), int(w * 0.20):int(w * 0.80)] = 255
    mask = cv2.bitwise_and(mask, mask_roi)
    
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return mask

def verify_colors(bgr, x, y, w, h):
    roi = bgr[y:y+h, x:x+w]
    if roi.size == 0: return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    m_r = cv2.inRange(hsv, (0, 80, 50), (10, 255, 255)) + cv2.inRange(hsv, (160, 80, 50), (180, 255, 255))
    m_g = cv2.inRange(hsv, (35, 80, 50), (90, 255, 255))
    m_y = cv2.inRange(hsv, (10, 80, 50), (35, 255, 255))
    
    valid = []
    for mask, name in [(m_r, "R"), (m_g, "G"), (m_y, "Y")]:
        cnts, _ = cv2.findContours(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(c) > (w * h * 0.015):
                bx, by, bw, bh = cv2.boundingRect(c)
                if bx > 2 and by > 2 and bx+bw < w-2 and by+bh < h-2:
                    valid.append((bx + bw/2, by + bh/2, name))
                    
    if len(valid) >= 2:
        ys = [v[1] for v in valid]
        if (max(ys) - min(ys)) < h * 0.30:
            return "".join([v[2] for v in valid])
    return None

def detect(bgr):
    H, W = bgr.shape[:2]
    mask = black_mask(bgr)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = []
    
    for cnt in cnts:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < W * 0.015 or bh < 10: continue
        aspect = bw / float(bh)
        if not (1.8 < aspect < 4.8): continue
        if cv2.contourArea(cnt) / float(bw * bh) < 0.55: continue
        
        color_str = verify_colors(bgr, bx, by, bw, bh)
        if color_str:
            keep.append(Box(bx, by, bw, bh, colors=color_str))
            
    keep.sort(key=lambda b: b.w * b.h, reverse=True)
    return keep

class StateMachine:
    def __init__(self):
        self.state = "APPROACHING"
        self.green_cnt = 0
        # ⚠️ 必须实车标定
        self.ratio_stop = 0.32   
        self.ratio_slow = 0.18   
        
    def update(self, box, frame_w):
        action, speed, ratio, color = "GO", 1.0, 0.0, ""
        if box:
            ratio = box.w / float(frame_w)
            color = box.colors
            
            if self.state == "APPROACHING":
                if ratio >= self.ratio_slow:
                    self.state = "SLOW_DOWN"
            elif self.state == "SLOW_DOWN":
                action, speed = "SLOW", 0.3
                if ratio >= self.ratio_stop:
                    self.state = "WAITING"
            elif self.state == "WAITING":
                action, speed = "STOP", 0.0
                if "G" in color and "R" not in color:
                    self.green_cnt += 1
                    if self.green_cnt > 5:
                        self.state = "PASSING"
                else:
                    self.green_cnt = 0
            elif self.state == "PASSING":
                action, speed = "GO", 0.5
                if ratio < self.ratio_slow / 2:
                    self.state = "APPROACHING"
        else:
            if self.state in ["SLOW_DOWN", "WAITING"]:
                action, speed = "STOP", 0.0
        return action, speed, ratio, color

def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened(): cap = cv2.VideoCapture(VIDEO_PATH, cv2.CAP_FFMPEG)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out = cv2.VideoWriter(OUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    sm = StateMachine()
    frames = 0
    last_state = sm.state
    
    print("🎬 启动视频处理，日志如下：")
    print("-" * 60)
    print(f"{'帧号':<6} | {'状态机':<12} | {'动作':<6} | {'测距比例':<8} | 颜色")
    print("-" * 60)
    
    while True:
        ret, frame = cap.read()
        if not ret or frames > fps * MAX_SECONDS: break
        frames += 1
        
        boxes = detect(frame)
        best = boxes[0] if boxes else None
        
        action, speed, ratio, color = sm.update(best, w)
        
        # 日志逻辑
        if sm.state != last_state:
            print(f"🚀 帧 {frames:4d} | {last_state:<12} -> {sm.state:<12} | {action} | Ratio:{ratio:.3f}")
            last_state = sm.state
        elif frames % 30 == 0 and best:
            print(f"   帧 {frames:4d} | {sm.state:<12} | {action:<6} | {ratio:.3f}    | {color}")
        
        # 简易画框
        vis = frame.copy()
        if best:
            cv2.rectangle(vis, (best.x, best.y), (best.x+best.w, best.y+best.h), (0,255,0), 2)
            cv2.putText(vis, f"{best.colors} | w:{ratio:.3f}", (best.x, best.y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(vis, f"{sm.state} | {action} | {ratio:.3f}", (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        out.write(vis)

    cap.release()
    out.release()
    print("-" * 60)
    print("✅ 处理完成！")
    print(f"👉 视频: {OUT_PATH}")

if __name__ == "__main__":
    main()
