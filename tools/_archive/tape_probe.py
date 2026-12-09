#!/usr/bin/env python3
"""停车区黄线（park_tape）现场探针 —— 只读，不输出 PWM（2026-11-28 14:36）。

按**生产链路**取图与判定：
  H65 主相机 1280x720 -> 裁掉下部 25%（lane_crop_ratio 0.75）-> 320x240
  -> vision.park_tape.detect_park_tape()

并同时按任务层的两条判据给出"会不会触发"：
  · 阶段 5 进 PARK_APPROACH: cx 0.25~0.75 且 (cy > 0.62 或 0 < d <= park_approach_dist_m... 见下)
  · 接近段进 PARK_SELECT : cx 0.18~0.82 且 (cy > park_tape_cy_near 或 0 < d <= park_tape_near_m)

用法：
    python3 tools/tape_probe.py                 # 8 帧
    python3 tools/tape_probe.py --frames 15
    python3 tools/tape_probe.py --save /tmp
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vision.park_tape import detect_park_tape  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="停车区黄线现场探针（只读）")
    ap.add_argument("-c", "--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--save", default="/tmp")
    ap.add_argument("--device", default="")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    m = cfg.get("mission", {}) or {}
    cam = cfg.get("camera", {}) or {}
    crop = float(cam.get("lane_crop_ratio", 1.0) or 1.0)
    cy_near = float(m.get("park_tape_cy_near", 0.62))
    near_m = float(m.get("park_tape_near_m", 0.60))
    appr_m = float(m.get("park_approach_dist_m", 5.0))

    dev = args.device or str(cam.get("device", ""))
    print(f"主相机: {dev}  裁剪 {crop:.2f}")
    print(f"判据: 进泊车 cx0.25~0.75 且 (cy>{cy_near:.2f} 或 d<={appr_m:.1f}) | "
          f"选位 cx0.18~0.82 且 (cy>{cy_near:.2f} 或 d<={near_m:.2f})")

    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        print("打不开相机", file=sys.stderr)
        return 2
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    for _ in range(15):
        cap.read()

    hit = 0
    for i in range(max(1, args.frames)):
        ok, frame = cap.read()
        if not ok or frame is None:
            print(f"f{i:02d} 读帧失败")
            continue
        cut = max(2, int(frame.shape[0] * crop)) if crop < 0.999 else frame.shape[0]
        img = cv2.resize(frame[:cut, :], (320, 240), interpolation=cv2.INTER_AREA)
        ts = detect_park_tape(img)
        if not ts:
            print(f"f{i:02d} 无黄线")
            continue
        hit += 1
        for t in ts:
            cx = float(t.cx); cy = float(t.cy)
            d = float(getattr(t, "distance_m", -1.0) or -1.0)
            v5 = (0.25 <= cx <= 0.75) and (cy > cy_near or (0 < d <= appr_m))
            vsel = (0.18 <= cx <= 0.82) and (cy > cy_near or (0 < d <= near_m))
            print(f"f{i:02d} cx={cx:.3f} cy={cy:.3f} w={t.w:.3f} h={t.h:.3f} "
                  f"d={d:5.2f}m  进泊车={'过' if v5 else '拒'}  选位={'过' if vsel else '拒'}")
        if i == 0:
            ann = img.copy()
            for t in ts:
                x1 = int((t.cx - t.w / 2) * 320); x2 = int((t.cx + t.w / 2) * 320)
                y1 = int((t.cy - t.h / 2) * 240); y2 = int((t.cy + t.h / 2) * 240)
                cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 0, 255), 1)
            p = os.path.join(args.save, "tape_probe.jpg")
            cv2.imwrite(p, ann)
            print(f"标注图: {p}")

    cap.release()
    print("-" * 60)
    print(f"检出 {hit}/{args.frames} 帧")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
