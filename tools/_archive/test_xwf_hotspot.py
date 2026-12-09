#!/usr/bin/env python3
import cv2
import numpy as np
import os
import sys
import glob
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

# ==========================================
# 剥离出来的依赖数据结构
# ==========================================
@dataclass
class Detection:
    label: str
    cx: float
    cy: float
    w: float
    h: float
    area_ratio: float
    distance_m: float
    confidence: float

@dataclass
class SignalState:
    state: str = "unknown"
    countdown: int = -1
    triggered: bool = False

# ==========================================
# 这是你发来的核心检测代码（原汁原味）
# ==========================================
ROI_TOP_RATIO = 0.05
ROI_BOTTOM_RATIO = 0.85
OVER_V = 240             
MIN_HOT_AREA = 80        
ASPECT_MIN = 0.45        
ASPECT_MAX = 2.60
MAX_WIDTH_RATIO = 0.55   
HALO_RATIO = 0.15        
MIN_DOMINANCE = 1.12     
LAMP_WIDTH_RATIO = 0.080 # ⚠️ 触发停车的宽度比例（约2米处）

def _read_int(path: str) -> float:
    return -1.0

def _hot_mask(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    v = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2]
    hot = (v >= OVER_V).astype(np.uint8) * 255
    gated = np.zeros_like(hot)
    gated[int(ROI_TOP_RATIO * h) : int(ROI_BOTTOM_RATIO * h), :] = 255
    hot = cv2.bitwise_and(hot, gated)
    return cv2.morphologyEx(hot, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

def _classify(image: np.ndarray, x: int, y: int, bw: int, bh: int) -> Optional[str]:
    h, w = image.shape[:2]
    pad_x = int(round(bw * HALO_RATIO))
    pad_y = int(round(bh * HALO_RATIO))
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    x1, y1 = min(w, x + bw + pad_x), min(h, y + bh + pad_y)
    patch = image[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)

    v = patch.max(axis=1)
    sel = v >= max(120, OVER_V * 0.5)
    if sel.sum() < 30:
        return None
    px = patch[sel]
    b, g, r = float(px[:, 0].mean()), float(px[:, 1].mean()), float(px[:, 2].mean())
    top = max(r, g, b)
    if top < 1e-3:
        return None
    
    if r >= top and r / max(g, b, 1e-3) >= MIN_DOMINANCE and g >= 0.92 * b:
        return "signal_red"
    if g >= top and g / max(r, b, 1e-3) >= MIN_DOMINANCE and r <= 1.15 * b:
        return "signal_green"
    return None

def detect_signal(image: np.ndarray) -> Tuple[List[Detection], SignalState]:
    dets: List[Detection] = []
    if image is None or image.size == 0:
        return dets, SignalState()

    h, w = image.shape[:2]
    hot = _hot_mask(image)
    if cv2.countNonZero(hot) < MIN_HOT_AREA:
        return dets, SignalState()

    n, labels, stats, _ = cv2.connectedComponentsWithStats(hot, 8)
    lamp_w = 0.0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < MIN_HOT_AREA or bw <= 0 or bh <= 0:
            continue
        if bw > MAX_WIDTH_RATIO * w:
            continue
        if not (ASPECT_MIN <= bw / float(bh) <= ASPECT_MAX):
            continue
        label = _classify(image, x, y, bw, bh)
        if label is None:
            continue
        
        conf = min(1.0, 0.45 + 0.35 * min(1.0, area / 800.0) + 0.2 * (1.0 - min(1.0, abs(1.0 - bw / float(bh)))))
        dets.append(Detection(label, float(x + bw * 0.5) / w, float(y + bh * 0.5) / h, float(bw) / w, float(bh) / h, float(area) / float(w * h), -1.0, conf))
        lamp_w = max(lamp_w, bw / float(w))

    state = "unknown"
    if dets:
        red = [d for d in dets if d.label == "signal_red"]
        green = [d for d in dets if d.label == "signal_green"]
        if red and green:
            state = "green" if max(d.w for d in green) > max(d.w for d in red) else "red"
        elif red:
            state = "red"
        else:
            state = "green"

    triggered = bool(lamp_w >= LAMP_WIDTH_RATIO)
    return dets, SignalState(state=state, countdown=-1, triggered=triggered)

# ==========================================
# 状态机与视频处理外壳
# ==========================================
class SmartController:
    def __init__(self):
        self.state = "APPROACHING"
        # 原代码 LAMP_WIDTH_RATIO = 0.08 视为触发（约2米）。
        # 我们为了防冲线，增加提前量：
        self.ratio_slow = 0.05  # 亮斑占屏幕 5% 时，开始减速（大概2.5米）
        self.ratio_stop = 0.10  # 亮斑占屏幕 10% 时，直接刹停（大概1.2米，即使原代码还没触发）
        self.wait_time = 0

    def process(self, frame):
        h, w = frame.shape[:2]
        action = "GO"
        speed_limit = 1.0
        
        dets, signal_state = detect_signal(frame)
        
        max_lamp_w = 0.0
        
        # 画框
        for d in dets:
            x1 = int((d.cx - d.w/2) * w)
            y1 = int((d.cy - d.h/2) * h)
            x2 = int((d.cx + d.w/2) * w)
            y2 = int((d.cy + d.h/2) * h)
            
            color = (0, 0, 255) if d.label == "signal_red" else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(frame, d.label, (x1, max(20, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            max_lamp_w = max(max_lamp_w, d.w)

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
            
            # 原代码触发 or 绿灯
            if signal_state.state == "green":
                self.state = "PASSING"
            elif time.time() - self.wait_time > 12.0:
                self.state = "PASSING" # 超时防呆
        elif self.state == "PASSING":
            action = "GO"
            speed_limit = 0.5
            if max_lamp_w < self.ratio_slow / 2:
                self.state = "APPROACHING"

        # UI 渲染
        color_map = {"GO": (0, 255, 0), "SLOW": (0, 255, 255), "STOP": (0, 0, 255)}
        ui_color = color_map.get(action, (255, 255, 255))
        
        cv2.rectangle(frame, (20, 20), (450, 120), (0, 0, 0), -1)
        cv2.putText(frame, f"STATE: {self.state}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ui_color, 2)
        cv2.putText(frame, f"ACTION: {action} | Speed: {speed_limit*100:.0f}%", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ui_color, 2)
        
        # 显示当前最大亮斑的占比，方便你标定
        cv2.putText(frame, f"LampWidthRatio: {max_lamp_w:.3f} | State: {signal_state.state.upper()}", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        return frame

def main():
    video_path = sys.argv[1] if len(sys.argv) > 1 else glob.glob(os.path.expanduser("~/5G/logs/xwf_record_*.mp4"))[0]
    print(f"🎬 测试视频: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    out_dir = os.path.expanduser("~/5G/logs/debug/")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "xwf_hotspot_result.mp4")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    controller = SmartController()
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
