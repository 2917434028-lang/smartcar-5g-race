import os, datetime

base_dir = "/home/pi/5G"
thread_path = os.path.join(base_dir, "vision/thread.py")
sig_path = os.path.join(base_dir, "vision/signal.py")

# 1. 更新 signal.py
os.system(f"cp {sig_path} {sig_path}.bak.{int(datetime.datetime.now().timestamp())}")
sig_code = '''"""红绿灯检测：找黑框+红绿光，主动触发刹车。"""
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

def detect_signal(image: np.ndarray, cfg: dict) -> Tuple[List[Detection], SignalState]:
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
    state.triggered = best_ratio > 0.15 
    
    return [], state
'''
with open(sig_path, "w", encoding="utf-8") as f:
    f.write(sig_code)
print("✅ 1. vision/signal.py 已更新")


# 2. 重写 thread.py
os.system(f"cp {thread_path} {thread_path}.bak.{int(datetime.datetime.now().timestamp())}")
thread_code = '''"""视觉线程：30 Hz 取最新帧、跑全部检测器、发布 Perception。"""
from __future__ import annotations
import logging
import time
import cv2
import os
from common import Heartbeat, LatestSlot, Perception, Rate, StoppableThread
from vision import debug as debug_view
from vision.pipeline import VisionPipeline

log = logging.getLogger("vision")

class VisionThread(StoppableThread):
    def __init__(self, cfg: dict, frame_slot: LatestSlot, perception_slot: LatestSlot, heartbeat: Heartbeat, logger=None, on_error=None) -> None:
        super().__init__("vision", on_error)
        vcfg = dict(cfg["camera"])
        vcfg["lane_half_width_px"] = cfg["control"].get("lane_half_width_px", 96.0)
        vcfg.update(cfg.get("vision", {}) or {})
        self.pipeline = VisionPipeline(vcfg)
        if not self.pipeline.distance_calibrated:
            warn = getattr(logger, "warning", None)
            if callable(warn):
                warn("距离未标定，用内置默认表。")
        self.pipeline.signal_cfg = cfg.get("signal", {}) or {}
        v = cfg.get("vision", {}) or {}
        self.pipeline.enable_qr = bool(v.get("enable_qr", False))
        self.debug = bool(v.get("debug", False))
        self.debug_period = 1.0 / max(0.1, float(v.get("debug_fps", 2.0)))
        self._last_debug = 0.0
        self._fps = 0.0
        self._fps_t = time.monotonic()
        self._fps_n = 0
        self.frame_slot = frame_slot
        self.perception_slot = perception_slot
        self.hb = heartbeat
        self.logger = logger
        self.fps = int(cfg["camera"].get("fps", 30))
        self._last_seq = 0
        self.frames = 0
        self.last_perception = None

        # 🔥 双摄注入：H65 专门看红绿灯
        h65_path = "/dev/v4l/by-id/usb-H65_USB_CAMERA_H65_USB_CAMERA-video-index0"
        if not os.path.exists(h65_path):
            h65_path = "/dev/video0"
        self.h65_cap = cv2.VideoCapture(h65_path, cv2.CAP_V4L2)
        if self.h65_cap.isOpened():
            self.h65_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
            self.h65_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
            log.info("🔥 H65 副摄像头已打开，专用于红绿灯检测")
        else:
            log.warning("❌ H65 副摄像头打开失败")

    def pipeline_last_frame(self):
        img = getattr(self, "_last_image", None)
        if img is None: return None
        return cv2.resize(img, (self.pipeline.width, self.pipeline.height), interpolation=cv2.INTER_AREA)

    def run_loop(self) -> None:
        rate = Rate(self.fps)
        while not self.stopped:
            frame, stamp, seq = self.frame_slot.get()
            if frame is not None and seq != self._last_seq:
                self._last_seq = seq
                if not frame.valid:
                    self.perception_slot.publish(Perception(stamp=stamp, healthy=False), stamp)
                    if not rate.wait(self._stop_evt): break
                    continue

                # 主视觉流程 (XWF)
                perce = self.pipeline.process(frame.image, stamp)
                
                # 🔥 双摄注入：用 H65 抓帧做红绿灯检测
                if self.h65_cap.isOpened():
                    ret_h65, frame_h65 = self.h65_cap.read()
                    if ret_h65:
                        from vision.signal import detect_signal
                        _, h65_sig_state = detect_signal(frame_h65, {})
                        # 强行覆写视觉快照里的信号结果
                        if hasattr(perce, "signal"):
                            perce.signal = h65_sig_state
                # 双摄注入结束

                self._last_image = frame.image
                self.frames += 1
                self.last_perception = perce
                self.perception_slot.publish(perce, stamp)
                self.hb.beat("vision", time.monotonic())

                self._fps_n += 1
                now = time.monotonic()
                if now - self._fps_t >= 1.0:
                    self._fps = self._fps_n / (now - self._fps_t)
                    self._fps_n = 0
                    self._fps_t = now

                if self.logger is not None:
                    if self.debug and (stamp - self._last_debug) >= self.debug_period:
                        self._last_debug = stamp
                        overlay = debug_view.render(self.pipeline_last_frame(), perce, hud="", fps=self._fps)
                        self.logger.keyframe(stamp, overlay, tag="dbg", force=True)
                    else:
                        self.logger.keyframe(stamp, frame.image, tag="frame")

            if not rate.wait(self._stop_evt):
                break
'''
with open(thread_path, "w", encoding="utf-8") as f:
    f.write(thread_code)
print("✅ 2. vision/thread.py 双摄覆写注入完成")
