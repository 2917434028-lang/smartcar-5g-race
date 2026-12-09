#!/usr/bin/env python3
"""距离标定：支持双相机，支持多标定点文件。"""
import argparse
import json
import os
import sys
from typing import List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision.common import BLUE_RANGES, RED_RANGES, distance_from_y, fit_distance_points
from vision.cone import _detect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_FILE = os.path.join(ROOT, "config.yaml")

def _pick(dets, label: str):
    pool = [d for d in dets if label in ("any", "") or d.label.endswith(label)]
    if not pool: pool = dets
    if not pool: return None
    # 优先选横向离画面中心 (cx=0.5) 最近的
    return min(pool, key=lambda d: abs(d.cx - 0.5))

def _bottom_y(image: np.ndarray, label: str):
    h, w = image.shape[:2]
    dets = _detect(image, BLUE_RANGES, "cone_blue") + _detect(image, RED_RANGES, "cone_red")
    
    # 【核心修复】强制过滤掉画面上半部分（cy < 0.5）的所有干扰物，只看地面！
    dets = [d for d in dets if d.cy > 0.5]
    
    det = _pick(dets, label)
    if det is None: return None, None, (w, h)
    y_bottom = (det.cy + det.h * 0.5) * h
    box = (det.cx - det.w * 0.5) * w, (det.cy - det.h * 0.5) * h, det.w * w, det.h * h
    return float(y_bottom / h), box, (w, h)

def _frames_from_camera(n: int, dev_path: Optional[str] = None) -> List[np.ndarray]:
    from config import load_config
    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    cam = cfg.get("camera", {}) or {}
    dev = dev_path if dev_path else str(cam.get("device", "/dev/video0"))
    w, h = int(cam.get("width", 320)), int(cam.get("height", 240))
    
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit(f"打不开相机 {dev}")
        
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    for _ in range(5): cap.read()
    
    out = []
    for _ in range(max(1, n)):
        ok, frame = cap.read()
        if ok and frame is not None: out.append(frame)
    cap.release()
    if not out: raise SystemExit("相机读不到画面")
    return out

def _write_config(y0: float, a: float, max_m: float) -> None:
    path = CONFIG_FILE
    if not os.path.exists(path): raise SystemExit(f"找不到 {path}")
    with open(path, "r", encoding="utf-8") as f:
        original_lines = f.read().splitlines()
    lines = list(original_lines)
    block = [
        "  distance:                     # [标定] tools/calibrate_distance.py 写入，勿手算",
        f"    y0: {y0:.4f}                 # 地平线在画面中的归一化高度",
        f"    a: {a:.4f}                  # d = a / (y_norm - y0)",
        f"    max_m: {max_m:.1f}                  # 超过此距离的色块不参与决策",
    ]
    try:
        v_start = next(i for i, ln in enumerate(lines) if ln.startswith("vision:"))
    except StopIteration:
        raise SystemExit("config.yaml 里没有 vision: 段")
    v_end = len(lines)
    for i in range(v_start + 1, len(lines)):
        ln = lines[i]
        if ln and not ln[0].isspace() and not ln.startswith("#"):
            v_end = i
            break
    d_start = None
    for i in range(v_start + 1, v_end):
        if lines[i].startswith("  distance:"):
            d_start = i
            break
    if d_start is not None:
        d_end = v_end
        for i in range(d_start + 1, v_end):
            ln = lines[i]
            if ln.strip() and not ln.startswith("    "):
                d_end = i
                break
        lines[d_start:d_end] = block
    else:
        lines[v_end:v_end] = block
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"已写入 {path}")

def cmd_measure(args) -> int:
    if args.image:
        img = cv2.imread(args.image)
        if img is None: raise SystemExit(f"读不到图片: {args.image}")
        frames = [img]
    else:
        input("把锥桶摆在车头正前方，卷尺量好距离后按回车采集…")
        frames = _frames_from_camera(args.frames, args.device)
    
    ys, box = [], None
    for f in frames:
        y, b, size = _bottom_y(f, args.label)
        if y is not None:
            ys.append(y)
            box = b if box is None else box
    if not ys:
        print("画面里没检出锥桶")
        return 2

    y = float(np.median(ys))
    print(f"检出 {len(ys)}/{len(frames)} 帧，底边 y_norm = {y:.4f}")

    if args.show and frames:
        img = frames[-1].copy()
        h, w = img.shape[:2]
        if box is not None:
            x, yy, bw, bh = box
            cv2.rectangle(img, (int(x), int(yy)), (int(x + bw), int(yy + bh)), (0, 255, 0), 2)
        cv2.line(img, (0, int(y * h)), (w, int(y * h)), (0, 255, 255), 1)
        out = os.path.join(ROOT, "distance_calib.jpg")
        cv2.imwrite(out, img)
        print(f"标注图: {out}")

    pt_file = os.path.join(ROOT, args.points_file)
    points = []
    if os.path.exists(pt_file):
        try: points = json.load(open(pt_file, "r", encoding="utf-8"))
        except Exception: pass
        
    points = [p for p in points if abs(float(p[1]) - args.dist) > 1e-3]
    points.append([round(y, 4), float(args.dist)])
    points.sort(key=lambda p: p[1])
    
    with open(pt_file, "w", encoding="utf-8") as f:
        json.dump(points, f, ensure_ascii=False, indent=2)
    print(f"已记录 {len(points)} 个点 -> {args.points_file}")
    return 0

def cmd_fit(args) -> int:
    pt_file = os.path.join(ROOT, args.points_file)
    if not os.path.exists(pt_file):
        raise SystemExit(f"还没有标定点: {args.points_file}")
    points = json.load(open(pt_file, "r", encoding="utf-8"))
    fit = fit_distance_points(points)
    if fit is None: raise SystemExit("标定点不足 2 个，无法拟合")
    a, y0 = fit
    print(f"拟合结果：d = {a:.4f} / (y_norm - {y0:.4f})")
    for y, d in points:
        pred = a / (y - y0) if y > y0 else float("inf")
        print(f"    y={y:.4f}  实际 {d:.2f} m  预测 {pred:.2f} m")
    
    if args.write:
        _write_config(y0, a, args.max_m)
    else:
        print("\n确认无误后加 --write 写回 config.yaml")
    return 0

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", type=float, default=None, help="锥桶到车头的实测距离（m）")
    ap.add_argument("--image", default=None, help="用静态图代替相机")
    ap.add_argument("--device", default=None, help="指定相机路径")
    ap.add_argument("--points-file", default="distance_points.json", help="标定点文件")
    ap.add_argument("--label", default="any", choices=["any", "blue", "red"])
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--max-m", dest="max_m", type=float, default=6.0)
    args = ap.parse_args(argv)

    if args.fit: return cmd_fit(args)
    if args.dist is None: ap.error("要采集就加 --dist 1.0；要拟合就加 --fit")
    return cmd_measure(args)

if __name__ == "__main__":
    raise SystemExit(main())
