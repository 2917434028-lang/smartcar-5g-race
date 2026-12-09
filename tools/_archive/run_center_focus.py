#!/usr/bin/env python3
import cv2
import numpy as np
import os
from dataclasses import dataclass

VIDEO_PATH = "/home/pi/5G/logs/sp2_fixed.mp4"
OUT_PATH = "/home/pi/5G/logs/debug/traffic_center_focus.mp4"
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
        
        # ==========================================
        # 🔥 核心改动：加上中心 ROI 结界限制
        # ==========================================
        mask_roi = np.zeros_like(mask)
        # 只保留横向 20% ~ 80%，纵向 15% ~ 75% 的区域
        roi_y1, roi_y2 = int(h * 0.15), int(h * 0.75)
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
                    cx = bx + bw / 2.0
                    cy = by + bh / 2.0
                    valid_centers.append((cx, cy, name))
                    
        if len(valid_centers) >= 2:
            y_coords = [c[1] for c in valid_centers]
            max_y_diff = max(y_coords) - min(y_coords)
            if max_y_diff < h * 0.30:
                return "".join([c[2] for c in valid_centers])
        return None

    def detect(self, bgr):
        if bgr is None or bgr.size == 0: return [], None
        H, W = bgr.shape[:2]
        scale = 1.0
        if self.cfg["work_width"] and W > self.cfg["work_width"]:
            scale = self.cfg["work_width"] / float(W)
            small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            small = bgr
        h, w = small.shape[:2]
        
        mask, roi_coords = self.black_mask(small)
        cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        min_w = self.cfg["min_width_r"] * w
        cands = []
        
        for cnt in cnts:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < min_w or bh < 10: continue
            area = cv2.contourArea(cnt)
            if area <= 0: continue
            
            aspect = bw / float(bh)
            extent = area / float(bw * bh)
            (_, _), _, ang = cv2.minAreaRect(cnt)
            a = ang % 90.0
            tilt = abs(a - 90.0 if a > 45.0 else a)
            
            if not (self.cfg["aspect_min"] <= aspect <= self.cfg["aspect_max"]): continue
            if extent < self.cfg["extent_min"] or tilt > self.cfg["tilt_max"]: continue
            
            roi_mask = mask[by:by + bh, bx:bx + bw]
            dark_r = float(roi_mask.mean()) / 255.0 if roi_mask.size else 0.0
            if dark_r < self.cfg["dark_ratio_min"]: continue
            
            color_str = self.verify_horizontal_colors(small, bx, by, bw, bh)
            if color_str is None: continue
            
            inv = 1.0 / scale
            cands.append(Box(
                x=int(round(bx * inv)), y=int(round(by * inv)), 
                w=int(round(bw * inv)), h=int(round(bh * inv)),
                colors=color_str
            ))
            
        cands.sort(key=lambda b: b.w * b.h, reverse=True)
        keep = []
        for b in cands:
            if all(_iou((b.x, b.y, b.w, b.h), (k.x, k.y, k.w, k.h)) < self.cfg["nms_iou"] for k in keep): keep.append(b)
            if len(keep) >= self.cfg["max_boxes"]: break
            
        # 把 ROI 坐标还原到原图尺寸，用于画框提示
        scaled_roi = (
            int(roi_coords[0] / scale), int(roi_coords[1] / scale),
            int(roi_coords[2] / scale), int(roi_coords[3] / scale)
        )
        return keep, scaled_roi

def draw(bgr, boxes, roi):
    out = bgr.copy()
    
    # 用蓝色细线画出算法的“视野限制框”
    if roi:
        x1, y1, x2, y2 = roi
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 100, 0), 1)
        cv2.putText(out, "ROI Limit", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 1)

    for b in boxes:
        cv2.rectangle(out, (b.x, b.y), (b.x + b.w, b.y + b.h), (0, 255, 0), 2)
        ratio = b.w / float(bgr.shape[1])
        txt = f"{b.colors} | w:{ratio:.3f}"
        ty = b.y - 6 if b.y > 16 else b.y + b.h + 16
        cv2.putText(out, txt, (b.x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return out

def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"❌ 找不到视频: {VIDEO_PATH}"); return
        
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened(): cap = cv2.VideoCapture(VIDEO_PATH, cv2.CAP_FFMPEG)
        
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(fps * MAX_SECONDS)
    
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out = cv2.VideoWriter(OUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    print(f"✅ 中心锁定 + 多色对齐 模式启动: {w}x{h}")
    
    det = StrictDetector()
    frames = 0
    hit_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret or frames > max_frames: break
        frames += 1
        
        boxes, roi = det.detect(frame)
        if boxes: hit_count += 1
        
        vis = draw(frame, boxes, roi)
        cv2.putText(vis, f"Frame: {frames}/{max_frames}", (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        out.write(vis)

    cap.release()
    out.release()
    print(f"\n✅ 处理完成！命中 {hit_count} 帧。")
    print(f"👉 视频路径: {OUT_PATH}")

if __name__ == "__main__":
    main()
