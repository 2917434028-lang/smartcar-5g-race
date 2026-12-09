import os
import re
import datetime

base_dir = "/home/pi/5G"

def backup_file(path):
    if os.path.exists(path):
        os.system(f"cp {path} {path}.bak.final.{int(datetime.datetime.now().timestamp())}")

# 1. Fix config.yaml
cfg_path = os.path.join(base_dir, "config.yaml")
backup_file(cfg_path)
with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = f.read()
# Replace H65 with XWF for main camera
cfg = re.sub(r"device: /dev/v4l/by-id/usb-H65[^\n]*", "device: /dev/v4l/by-id/usb-XWF_1080P_PC_Camera_XWF_1080P-video-index0", cfg)
cfg = re.sub(r"width: 320", "width: 640", cfg)
cfg = re.sub(r"height: 240", "height: 480", cfg)
with open(cfg_path, "w", encoding="utf-8") as f:
    f.write(cfg)
print("1. config.yaml updated: Main cam -> XWF 640x480")

# 2. Fix vision/signal.py
sig_path = os.path.join(base_dir, "vision/signal.py")
backup_file(sig_path)
sig_code = '''"""Red Light Detection: Find black box + bright red/green."""
from __future__ import annotations
import cv2
import numpy as np
from typing import List, Tuple
from common import Detection

class SignalState:
    def __init__(self, state: str = "unknown", lamp_w: float = 0.0, triggered: bool = False):
        self.state = state
        self.lamp_w = lamp_w
        self.triggered = triggered
        self.distance_m = 99.0
        self.h = 0.0
        self.w_box = 0.0

def detect_signal(image: np.ndarray, cfg: dict = None) -> Tuple[List[Detection], SignalState]:
    if image is None or image.size == 0:
        return [], SignalState()

    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    state = SignalState("unknown")
    
    roi_y1, roi_y2 = int(h * 0.15), int(h * 0.80)
    roi_x1, roi_x2 = int(w * 0.10), int(w * 0.90)
    if (roi_y2 <= roi_y1) or (roi_x2 <= roi_x1):
        return [], state

    roi_gray = cv2.cvtColor(image[roi_y1:roi_y2, roi_x1:roi_x2], cv2.COLOR_BGR2GRAY)
    roi_hsv = hsv[roi_y1:roi_y2, roi_x1:roi_x2]
    
    _, mask_black = cv2.threshold(roi_gray, 85, 255, cv2.THRESH_BINARY_INV)
    mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    
    m_r = cv2.inRange(roi_hsv, np.array([0, 150, 100]), np.array([10, 255, 255])) + \\
          cv2.inRange(roi_hsv, np.array([160, 150, 100]), np.array([180, 255, 255]))
    m_g = cv2.inRange(roi_hsv, np.array([35, 120, 120]), np.array([90, 255, 255]))
    
    best_ratio = 0.0
    best_color = "unknown"

    for mask, color in [(m_r, "red"), (m_g, "green")]:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            if cv2.contourArea(cnt) > 100:
                _, _, bw, bh = cv2.boundingRect(cnt)
                ratio = bw / float(w)
                if ratio > best_ratio and 0.5 < bw/float(bh) < 3.0:
                    best_ratio = ratio
                    best_color = color
                    
    if best_color == "red":
        state.state = "red"
    elif best_color == "green":
        state.state = "green"
        
    cnts, _ = cv2.findContours(mask_black, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        ratio = bw / float(w)
        if 0.02 < ratio < 0.70 and 1.2 < bw/float(bh) < 6.0:
            if cv2.contourArea(cnt) / float(bw * bh) > 0.2:
                if ratio > best_ratio:
                    best_ratio = ratio
                    if state.state == "unknown":
                        state.state = "box"
                break

    state.lamp_w = best_ratio
    state.h = best_ratio
    # Aggressive trigger threshold for H65 small FOV
    state.triggered = best_ratio > 0.15 
    
    return [], state
'''
with open(sig_path, "w", encoding="utf-8") as f:
    f.write(sig_code)
print("2. vision/signal.py updated: Force triggered=True if ratio > 0.15")

# 3. Fix vision/thread.py (Dual Camera)
thread_path = os.path.join(base_dir, "vision/thread.py")
backup_file(thread_path)
with open(thread_path, "r", encoding="utf-8") as f:
    t_code = f.read()

if "self.h65_cap = cv2.VideoCapture" not in t_code:
    # Need to inject
    # Find __init__
    init_pattern = re.compile(r"(def __init__\(self.*?\):.*?)(\n    def )", re.DOTALL)
    match = init_pattern.search(t_code)
    if match:
        inject_init = """
        # Dual Camera Injection
        import os
        h65_path = "/dev/video0"
        for dev in os.listdir("/dev/v4l/by-id/"):
            if "H65" in dev and "video-index0" in dev:
                h65_path = os.path.join("/dev/v4l/by-id", dev)
                break
        self.h65_cap = cv2.VideoCapture(h65_path, cv2.CAP_V4L2)
        if self.h65_cap.isOpened():
            self.h65_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
            self.h65_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
            log.info(f"H65 side camera opened: {h65_path}")
        else:
            log.warning("H65 side camera failed to open")
"""
        t_code = t_code[:match.end(1)] + inject_init + t_code[match.end(1):]
        
        # Find process / run_loop
        process_pattern = re.compile(r"(def run_loop\(self\).*?while not self.stopped:.*?)(perce = self.pipeline.process)", re.DOTALL)
        match2 = process_pattern.search(t_code)
        if match2:
            inject_run = """
                if hasattr(self, "h65_cap") and self.h65_cap.isOpened():
                    ret_h65, frame_h65 = self.h65_cap.read()
                    if ret_h65:
                        from vision.signal import detect_signal
                        _, h65_sig = detect_signal(frame_h65)
                        if hasattr(perce, "signal"):
                            perce.signal = h65_sig
"""
            # insert after perce = pipeline.process(...) line
            # need to find the end of the line containing perce = ...
            lines = t_code.splitlines()
            new_lines = []
            for line in lines:
                new_lines.append(line)
                if "perce = self.pipeline.process" in line:
                    new_lines.append(inject_run)
            t_code = "\n".join(new_lines)

    with open(thread_path, "w", encoding="utf-8") as f:
        f.write(t_code)
    print("3. vision/thread.py updated: H65 injected")
else:
    print("3. vision/thread.py already has H65 injected")

# 4. Patch state_machine.py to prevent deadlock
sm_path = os.path.join(base_dir, "mission/state_machine.py")
backup_file(sm_path)
with open(sm_path, "r", encoding="utf-8") as f:
    sm_code = f.read()

# Change max_stationary_sec in SIGNAL_STOP
sm_code = sm_code.replace("_lim = float(getattr(self.sp, \"max_stationary_sec\", 18.0))", "_lim = 8.0 # Force give up waiting for green after 8s")

with open(sm_path, "w", encoding="utf-8") as f:
    f.write(sm_code)
print("4. state_machine.py updated: max wait time for green light reduced to 8s")
print("ALL DONE! Restart main.py")
