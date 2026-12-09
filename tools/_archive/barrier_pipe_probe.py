#!/usr/bin/env python3
"""用**真实 Pipeline**跑一帧，看 barrier 到底在哪一步丢的。

为什么需要：`tools/barrier_shot.py` 是直接调 detect_barrier，能检出；
但主程序里 `det: 无`。两者之间还有 Pipeline 的预处理（crop / INTER_AREA /
undistort）和白名单门，必须用同一条路径复现才能定位。

用法（车上）：
    python3 tools/barrier_pipe_probe.py            # 阶段 5 白名单
    python3 tools/barrier_pipe_probe.py --allow 4  # 阶段 4 白名单
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mission.state_machine import PHASE_ALLOW  # noqa: E402
from vision.barrier import detect_barrier      # noqa: E402
from vision.pipeline import VisionPipeline     # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--phase", type=int, default=5)
    ap.add_argument("--allow-none", action="store_true", help="不设白名单（全跑）")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    vcfg = cfg.get("vision") or {}
    cam = cfg["camera"]
    dev = str(cam["device"])

    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam.get("width", 1280)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam.get("height", 720)))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    if not cap.isOpened():
        print("[FAIL] 相机打不开")
        return 2
    fr = None
    for _ in range(15):
        ok, tmp = cap.read()
        if ok:
            fr = tmp
    cap.release()
    if fr is None:
        print("[FAIL] 读不到帧")
        return 2
    print(f"相机帧 {fr.shape[1]}x{fr.shape[0]}")

    pl = VisionPipeline(vcfg)
    pl.allow = None if a.allow_none else PHASE_ALLOW.get(a.phase)
    print(f"allow = {pl.allow}")

    per = pl.process(fr)
    print(f"engine={getattr(pl, 'last_engine', '?')}  dets={list((per.detections or {}).keys())}")
    for k, d in (per.detections or {}).items():
        print(f"   {k}: cx={d.cx:.2f} cy={d.cy:.2f} w={d.w:.2f} h={d.h:.2f} "
              f"dist={d.distance_m:.2f}m conf={d.confidence:.2f}")

    # 拿到 Pipeline 内部实际喂给检测器的那张图，直接再跑一次原始检测器
    img = getattr(pl, "last_lane_img", None)
    if img is None:
        print("[WARN] 拿不到 pipeline 内部图（last_lane_img 为空）")
        return 0
    print(f"pipeline 内部图 {img.shape[1]}x{img.shape[0]}  dtype={img.dtype}")
    raw = detect_barrier(img)
    print(f"对同一张图直接跑 detect_barrier -> {len(raw)} 个")
    for d in raw:
        print(f"   cx={d.cx:.2f} cy={d.cy:.2f} dist={d.distance_m:.2f}m")
    cv2.imwrite("/tmp/pipe_img.jpg", img)
    print("已存 /tmp/pipe_img.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
