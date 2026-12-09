#!/usr/bin/env python3
import cv2
import numpy as np
import os
import time
from dataclasses import dataclass

VIDEO_PATH = "/home/pi/5G/logs/sp2_fixed.mp4"
OUT_PATH = "/home/pi/5G/logs/debug/traffic_box_multi_color_pro.mp4"
MAX_SECONDS = 50

@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
    score: float = 0.0
    colors: str = ""

def _iou(a: Box, b: Box) -> float:
    x1, y1 = max(a.x, b.x), max(a.y, b.y)
    x2 = min(a.x + a.w, b.x + b.w)
    y2 = min(a.y + a.h, b.y + b.h)
    if x2 <= x1 or y2 <= y1: return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return inter / float(a.w * a.h + b.w * b.h - inter)

class Detector:
    def __init__(self):
        self.cfg = dict(
            work_width=960, v_max=75, open_k=3, close_w=3, close_h=3, close_iter=1,
            min_width_r=0.015, aspect_min=1.6, aspect_max=4.8, extent_min=0.55,
            tilt_max=20.0, dark_ratio_min=0.45, max_boxes=3, nms_iou=0.45
        )
        # 颜色阈值（根据现场光线微调，这里放得比较宽）
        self.red_ranges = [
            (np.array([0, 60, 40]), np.array([10, 255, 255])),
            (np.array([160, 60, 40]), np.array([180, 255, 255]))
        ]
        self.yellow_ranges = [(np.array([10, 60, 40]), np.array([35, 255, 255]))]
        self.green_ranges = [(np.array([35, 60, 40]), np.array([90, 255, 255]))]

    def black_mask(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(gray, self.cfg["v_max"], 255, cv2.THRESH_BINARY_INV)
        kk = self.cfg["open_k"]
        if kk > 1: mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((kk, kk), np.uint8))
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (self.cfg["close_w"], self.cfg["close_h"]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=self.cfg["close_iter"])
        return mask

    def check_multiple_colors(self, bgr, x, y, w, h):
        """你的核心逻辑：验证黑框内是否至少有两种颜色"""
        roi = bgr[y:y+h, x:x+w]
        if roi.size == 0: return None, 0
        
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # 统计各颜色像素
        c_red = sum(cv2.countNonZero(cv2.inRange(hsv, lo, hi)) for lo, hi in self.red_ranges)
        c_yellow = sum(cv2.countNonZero(cv2.inRange(hsv, lo, hi)) for lo, hi in self.yellow_ranges)
        c_green = sum(cv2.countNonZero(cv2.inRange(hsv, lo, hi)) for lo, hi in self.green_ranges)
        
        # 比例阈值：每种颜色至少占黑框的 1%
        thresh = w * h * 0.01
        
        found = []
        if c_red > thresh: found.append("R")
        if c_yellow > thresh: found.append("Y")
        if c_green > thresh: found.append("G")
        
        if len(found) >= 2:
            return "+".join(found), len(found)
        return None, 0

    def detect(self, bgr):
        if bgr is None or bgr.size == 0: return []
        H, W = bgr.shape[:2]
        scale = 1.0
        if self.cfg["work_width"] and W > self.cfg["work_width"]:
            scale = self.cfg["work_width"] / float(W)
            small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            small = bgr
        h, w = small.shape[:2]
        
        mask = self.black_mask(small)
        cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        min_w = self.cfg["min_width_r"] * w
        cands = []
        
        for cnt in cnts:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < min_w or bh < 4: continue
            area = cv2.contourArea(cnt)
            if area <= 0: continue
            
            aspect = bw / float(bh)
            extent = area / float(bw * bh)
            (_, _), _, ang = cv2.minAreaRect(cnt)
            a = ang % 90.0
            tilt = abs(a - 90.0 if a > 45.0 else a)
            
            # 黑框物理特征过滤
            if not (self.cfg["aspect_min"] <= aspect <= self.cfg["aspect_max"]): continue
            if extent < self.cfg["extent_min"] or tilt > self.cfg["tilt_max"]: continue
            
            roi_mask = mask[by:by + bh, bx:bx + bw]
            dark_r = float(roi_mask.mean()) / 255.0 if roi_mask.size else 0.0
            if dark_r < self.cfg["dark_ratio_min"]: continue
            
            # 核心验证：多颜色
            color_str, color_count = self.check_multiple_colors(small, bx, by, bw, bh)
            if color_str is None: continue
            
            inv = 1.0 / scale
            cands.append(Box(
                x=int(round(bx * inv)), y=int(round(by * inv)), 
                w=int(round(bw * inv)), h=int(round(bh * inv)),
                score=color_count, colors=color_str
            ))
            
        cands.sort(key=lambda b: b.score, reverse=True)
        keep = []
        for b in cands:
            if all(_iou(b, k) < self.cfg["nms_iou"] for k in keep): keep.append(b)
            if len(keep) >= self.cfg["max_boxes"]: break
        return keep

def draw(bgr, boxes):
    out = bgr.copy()
    for b in boxes:
        cv2.rectangle(out, (b.x, b.y), (b.x + b.w, b.y + b.h), (0, 255, 0), 2)
        # 计算宽度占比（测距）
        ratio = b.w / float(bgr.shape[1])
        txt = f"{b.colors} | w:{ratio:.3f}"
        ty = b.y - 6 if b.y > 16 else b.y + b.h + 16
        cv2.putText(out, txt, (b.x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return out

def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"❌ 找不到视频: {VIDEO_PATH}"); return
        
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        cap = cv2.VideoCapture(VIDEO_PATH, cv2.CAP_FFMPEG)
        
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(fps * MAX_SECONDS)
    
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out = cv2.VideoWriter(OUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    print(f"✅ 专业黑框+多色验证启动: {w}x{h}")
    
    det = Detector()
    frames = 0
    hit_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret or frames > max_frames: break
        frames += 1
        
        boxes = det.detect(frame)
        if boxes: hit_count += 1
        
        vis = draw(frame, boxes)
        cv2.putText(vis, f"Frame: {frames}/{max_frames}", (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        out.write(vis)

    cap.release()
    out.release()
    print(f"\n✅ 处理完成！命中 {hit_count} 帧。")
    print(f"👉 视频路径: {OUT_PATH}")

if __name__ == "__main__":
    main()
