#!/usr/bin/env python3
"""测 VisionPipeline 每帧耗时（不含录像/调试存图），用来判断"复杂度是不是累赘"。

    python3 tools/bench_pipeline.py --video logs/sp2.mp4 --frames 300
    python3 tools/bench_pipeline.py --video logs/sp2.mp4 --frames 300 --set enable_lineguard=false
    python3 tools/bench_pipeline.py --video logs/sp2.mp4 --frames 300 --set enable_hough=false \
        --set lane_max_probe_up=0 --set width_min_samples=100000

为什么要单独量：树莓派控制环 30fps，每帧预算 33ms。功能再正确，只要超预算
就是"累赘"。这个脚本把"加了什么功能 -> 多花多少 ms"变成可比较的数字。
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

import cv2
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vision.pipeline import VisionPipeline  # noqa: E402


def _cast(v: str):
    low = v.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def build(cfg: dict, overrides: dict) -> VisionPipeline:
    v = dict(cfg.get("camera", {}))
    v["lane_half_width_px"] = cfg["control"].get("lane_half_width_px", 96)
    v.update(cfg.get("vision", {}))
    v.update(overrides)
    v["debug"] = False            # 存图会污染计时
    return VisionPipeline(v)


def measure(pipe: VisionPipeline, video: str, frames: int, warmup: int) -> list:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"打不开 {video}")
    buf = []
    i = 0
    while i < frames + warmup:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        if i <= warmup:
            pipe.process(f, stamp=i / 30.0)     # 预热：让宽度学习/低通收敛
            continue
        t0 = time.perf_counter()
        pipe.process(f, stamp=i / 30.0)
        buf.append((time.perf_counter() - t0) * 1000.0)
    cap.release()
    return buf


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--set", action="append", default=[],
                    metavar="KEY=VAL", help="覆盖 vision 段参数，可多次")
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)

    ov = {}
    for item in a.set:
        k, _, v = item.partition("=")
        ov[k.strip()] = _cast(v)
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    pipe = build(cfg, ov)
    ms = measure(pipe, a.video, a.frames, a.warmup)
    if not ms:
        raise SystemExit("没读到帧")
    ms_sorted = sorted(ms)
    n = len(ms_sorted)
    label = a.label or ("默认" if not ov else " ".join(f"{k}={v}" for k, v in ov.items()))
    print(f"{label:52s} n={n:4d}  "
          f"mean={statistics.mean(ms):6.2f}ms  "
          f"p50={ms_sorted[n // 2]:6.2f}  "
          f"p95={ms_sorted[int(n * 0.95)]:6.2f}  "
          f"max={ms_sorted[-1]:7.2f}  "
          f"-> {1000.0 / statistics.mean(ms):5.1f} fps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
