#!/usr/bin/env python3
"""单独测试蓝色挡板检测：跑视频或摄像头，画 mask + 框，终端打印每个检测。"""

import argparse
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.expanduser("~/5G"))
from vision.barrier import detect_barrier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=os.path.expanduser("~/5G/logs/sp.mp4"))
    ap.add_argument("--camera", type=int, default=-1, help=">=0 时用摄像头")
    ap.add_argument("--out", default=os.path.expanduser("~/5G/logs/debug/barrier_only.mp4"))
    ap.add_argument("--area", type=float, default=500.0, help="面积阈值，覆盖 barrier.py 里的 500")
    args = ap.parse_args()

    if args.camera >= 0:
        cap = cv2.VideoCapture(args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        src = f"camera {args.camera}"
    else:
        cap = cv2.VideoCapture(args.video)
        src = args.video
    if not cap.isOpened():
        print(f"❌ 打不开 {src}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = 320, 240
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W * 2, H))

    frames = 0
    hit_frames = 0
    print(f">>> 测试蓝色挡板检测: {src}")
    print(f">>> 面积阈值: {args.area}")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames += 1
            small = cv2.resize(frame, (W, H))

            # 原始 barrier 检测
            dets = detect_barrier(small)

            # 自己重算 mask，方便可视化（barrier.py 没返回 mask）
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array([90, 70, 50]), np.array([130, 255, 255]))
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            left = small.copy()
            right = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

            # 用 args.area 再过一遍阈值，避免 barrier.py 写死 500
            shown = []
            for d in dets:
                x1 = int((d.cx - d.w / 2) * W)
                y1 = int((d.cy - d.h / 2) * H)
                x2 = int((d.cx + d.w / 2) * W)
                y2 = int((d.cy + d.h / 2) * H)
                area_px = d.area_ratio * W * H
                if area_px < args.area:
                    continue
                shown.append(d)
                color = (0, 255, 0)
                cv2.rectangle(left, (x1, y1), (x2, y2), color, 2)
                cv2.rectangle(right, (x1, y1), (x2, y2), color, 1)
                cv2.putText(left, f"barrier {area_px:.0f}px", (x1, max(12, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            if shown:
                hit_frames += 1
                if frames % 10 == 0:
                    for d in shown:
                        print(f"[帧 {frames:4d}] barrier cx={d.cx:.2f} cy={d.cy:.2f} "
                              f"w={d.w:.2f} h={d.h:.2f} area={d.area_ratio*W*H:.0f}px "
                              f"dist={d.distance_m:.2f}m")
            else:
                cv2.putText(left, "no barrier", (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.putText(left, f"frame {frames}", (10, H - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            cv2.putText(right, "blue mask", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            out.write(np.hstack([left, right]))
    finally:
        cap.release()
        out.release()
        print(f"\n✅ 共 {frames} 帧，命中 {hit_frames} 帧 ({100.0*hit_frames/max(1,frames):.1f}%)")
        print(f"✅ 视频: {args.out}")


if __name__ == "__main__":
    main()
