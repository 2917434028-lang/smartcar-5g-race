#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""红绿灯「灯箱黑色外框」检测 —— 纯 OpenCV，只定位框，不判灯色。"""
from __future__ import annotations
import argparse
import glob
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
import cv2
import numpy as np

DEFAULTS = dict(
    work_width=960, v_max=72, open_k=3, close_w=3, close_h=3, close_iter=1,
    min_width_r=0.015, aspect_min=1.6, aspect_max=4.8, extent_min=0.55,
    tilt_max=20.0, dark_ratio_min=0.45, use_lamp=True, lamp_s=85, lamp_v=100,
    lamp_min_area_r=0.003, lamp_max_area_r=0.45, lamp_small_box_r=0.03,
    lamp_row_tol=0.45, lamp_span_min=0.35, max_boxes=3, nms_iou=0.45,
)

@dataclass
class Box:
    x: int; y: int; w: int; h: int
    score: float = 0.0; aspect: float = 0.0; extent: float = 0.0
    tilt: float = 0.0; dark_ratio: float = 0.0; lamps: int = 0
    lamp_span: float = 0.0; lamp_area: float = 0.0

def _iou(a: Box, b: Box) -> float:
    x1, y1 = max(a.x, b.x), max(a.y, b.y)
    x2 = min(a.x + a.w, b.x + b.w)
    y2 = min(a.y + a.h, b.y + b.h)
    if x2 <= x1 or y2 <= y1: return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return inter / float(a.w * a.h + b.w * b.h - inter)

class Detector:
    def __init__(self, **kw):
        self.cfg = dict(DEFAULTS); self.cfg.update(kw)

    def black_mask(self, bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(gray, int(self.cfg["v_max"]), 255, cv2.THRESH_BINARY_INV)
        kk = int(self.cfg["open_k"])
        if kk > 1: mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((kk, kk), np.uint8))
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (int(self.cfg["close_w"]), int(self.cfg["close_h"])))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=int(self.cfg["close_iter"]))
        return mask

    def lamp_blobs(self, bgr: np.ndarray, x: int, y: int, w: int, h: int):
        roi = bgr[y:y + h, x:x + w]
        if roi.size == 0 or roi.shape[0] < 3 or roi.shape[1] < 3: return [], 0.0
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        s, v = hsv[:, :, 1], hsv[:, :, 2]
        m = ((s > int(self.cfg["lamp_s"])) & (v > int(self.cfg["lamp_v"]))).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, _, stats, cents = cv2.connectedComponentsWithStats(m, 8)
        box_a = float(w * h)
        a_min = max(6.0, self.cfg["lamp_min_area_r"] * box_a)
        a_max = self.cfg["lamp_max_area_r"] * box_a
        out = []
        for i in range(1, n):
            a = float(stats[i, cv2.CC_STAT_AREA])
            if a < a_min or a > a_max: continue
            sw, sh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            if sw <= 0 or sh <= 0 or not (0.35 <= sw / sh <= 2.8): continue
            out.append((float(cents[i][0]), float(cents[i][1]), a))
        return out, box_a

    def _lamp_check(self, blobs, bw: int, bh: int, frame_w: int):
        if not blobs: return False, 0, 0.0
        if len(blobs) > 1:
            tol = self.cfg["lamp_row_tol"] * bh * 0.6
            best = []
            for b in blobs:
                grp = [o for o in blobs if abs(o[1] - b[1]) <= tol]
                if len(grp) > len(best): best = grp
            blobs = best
        n = len(blobs)
        if n == 1: return (bw >= self.cfg["lamp_small_box_r"] * frame_w), 1, 0.0
        xs = [b[0] for b in blobs]
        span = (max(xs) - min(xs)) / float(bw)
        if n >= 3 and span < self.cfg["lamp_span_min"]: return False, n, span
        return True, n, span

    def detect(self, bgr: np.ndarray) -> list[Box]:
        if bgr is None or bgr.size == 0: return []
        H, W = bgr.shape[:2]
        scale = 1.0
        if self.cfg["work_width"] and W > self.cfg["work_width"]:
            scale = self.cfg["work_width"] / float(W)
            small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else: small = bgr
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
            if not (self.cfg["aspect_min"] <= aspect <= self.cfg["aspect_max"]): continue
            if extent < self.cfg["extent_min"] or tilt > self.cfg["tilt_max"]: continue
            roi_mask = mask[by:by + bh, bx:bx + bw]
            dark_r = float(roi_mask.mean()) / 255.0 if roi_mask.size else 0.0
            if dark_r < self.cfg["dark_ratio_min"]: continue
            
            lamps, span = 0, 0.0
            if self.cfg["use_lamp"]:
                blobs, _ = self.lamp_blobs(small, bx, by, bw, bh)
                ok, lamps, span = self._lamp_check(blobs, bw, bh, w)
                if not ok: continue
            else: blobs = []
            
            mid = (self.cfg["aspect_min"] + self.cfg["aspect_max"]) / 2.0
            asp_s = max(0.0, 1.0 - abs(np.log(aspect / mid)) / np.log(2.0))
            lamp_s = min(1.0, lamps / 3.0)
            span_s = min(1.0, span / 0.8) if self.cfg["use_lamp"] else 0.5
            score = 0.30 * extent + 0.25 * asp_s + 0.25 * lamp_s + 0.20 * span_s
            inv = 1.0 / scale
            cands.append(Box(x=int(round(bx * inv)), y=int(round(by * inv)), w=int(round(bw * inv)), h=int(round(bh * inv)), score=score, aspect=aspect, extent=extent, tilt=tilt, dark_ratio=dark_r, lamps=lamps, lamp_span=span, lamp_area=sum(b[2] for b in blobs) / max(1.0, float(bw * bh))))
            
        cands.sort(key=lambda b: b.score, reverse=True)
        keep = []
        for b in cands:
            if all(_iou(b, k) < self.cfg["nms_iou"] for k in keep): keep.append(b)
            if len(keep) >= int(self.cfg["max_boxes"]): break
        return keep

def draw(bgr: np.ndarray, boxes: list[Box], thickness: int = 2) -> np.ndarray:
    out = bgr.copy()
    for i, b in enumerate(boxes):
        cv2.rectangle(out, (b.x, b.y), (b.x + b.w, b.y + b.h), (0, 255, 0), thickness)
        txt = f"box{i} s={b.score:.2f} lamps={b.lamps}"
        ty = b.y - 6 if b.y > 16 else b.y + b.h + 16
        cv2.putText(out, txt, (b.x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return out

def overlay(bgr: np.ndarray, t: float, boxes: list[Box], dt_ms: float = 0.0) -> np.ndarray:
    out = bgr
    txt, col = ("CONFIRMED", (0, 255, 0)) if boxes else ("no target", (170, 170, 170))
    cv2.putText(out, f"t={t:6.2f}s   {txt}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, col, 2, cv2.LINE_AA)
    cv2.putText(out, f"{dt_ms:5.1f} ms   {len(boxes)} box", (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return out

class Stabilizer:
    def __init__(self, need: int = 3, win: int = 5, min_score: float = 0.40, iou_match: float = 0.20):
        self.need = max(1, int(need)); self.win = max(self.need, int(win))
        self.min_score = float(min_score); self.iou_match = float(iou_match)
        self.hist = deque(maxlen=self.win)

    def update(self, boxes: list[Box]) -> list[Box]:
        cur = [b for b in boxes if b.score >= self.min_score]
        out = []
        for b in cur:
            cnt = 1
            for past in self.hist:
                if any(_iou(b, p) >= self.iou_match for p in past):
                    cnt += 1
                    if cnt >= self.need: break
            if cnt >= self.need: out.append(b)
        self.hist.append(cur)
        return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", help="视频文件")
    p.add_argument("--record", help="录制成mp4")
    p.add_argument("--show", action="store_true")
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()

    det = Detector()
    stb = Stabilizer() if args.confirm else None
    
    if args.video:
        # 🔥 关键修复：强制使用 FFMPEG 后端，绕过树莓派 GStreamer 的坑
        cap = cv2.VideoCapture(args.video, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            print("❌ 视频打不开，请检查路径或视频格式")
            return 1
            
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        writer = None
        if args.record:
            os.makedirs(os.path.dirname(os.path.abspath(args.record)), exist_ok=True)
        n = hit = 0
        while True:
            ok, frame = cap.read()
            if not ok: break
            ta = time.perf_counter()
            boxes = det.detect(frame)
            if stb is not None: boxes = stb.update(boxes)
            dt_ms = (time.perf_counter() - ta) * 1000
            n += 1; hit += bool(boxes)
            ts = (n - 1) / src_fps
            
            base = draw(frame, boxes)
            vis = overlay(base, ts, boxes, dt_ms)
            
            if args.record:
                if writer is None:
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if args.show:
                cv2.imshow("traffic_light_box", vis)
                if cv2.waitKey(1) & 0xFF == 27: break
                
        print(f"共 {n} 帧，检出 {hit} 帧（{hit / max(1, n):.1%}）")
        if writer is not None: writer.release()
        cap.release()
        if args.show: cv2.destroyAllWindows()

if __name__ == "__main__":
    raise SystemExit(main())
