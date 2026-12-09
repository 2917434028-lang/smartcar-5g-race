#!/usr/bin/env python3
"""视觉性能基准：确认 RK3588 上还能跑满 30 Hz。

    python tools/bench_vision.py --dir ../image/images --loops 20
    python tools/bench_vision.py --video run.avi --loops 5
"""

from __future__ import annotations

import argparse
import glob
import os
import statistics
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import yaml  # noqa: E402

from vision.pipeline import VisionPipeline  # noqa: E402


def _imread(path: str):
    try:
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def _frames_from_dir(path: str, limit: int):
    files = sorted(glob.glob(os.path.join(path, "*.jpg")) + glob.glob(os.path.join(path, "*.png")))
    return [f for f in (_imread(p) for p in files[:limit]) if f is not None]


def _frames_from_video(path: str, limit: int):
    cap = cv2.VideoCapture(path)
    out = []
    while len(out) < limit and cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        out.append(frame)
    cap.release()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="视觉流水线基准")
    ap.add_argument("--dir", help="图片目录")
    ap.add_argument("--video", help="视频文件")
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--frames", type=int, default=60, help="最多取多少帧")
    ap.add_argument("--loops", type=int, default=10, help="重复多少轮")
    args = ap.parse_args(argv)

    if not args.dir and not args.video:
        print("需要 --dir 或 --video", file=sys.stderr)
        return 2

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    pipe = VisionPipeline(
        {
            "width": cfg["camera"]["width"],
            "height": cfg["camera"]["height"],
            "lane_half_width_px": cfg["control"].get("lane_half_width_px", 96),
        }
    )
    pipe.signal_cfg = cfg.get("signal", {}) or {}

    frames = _frames_from_dir(args.dir, args.frames) if args.dir else _frames_from_video(args.video, args.frames)
    if not frames:
        print("没有可读帧", file=sys.stderr)
        return 2
    print(f"素材 {len(frames)} 帧，重复 {args.loops} 轮，处理分辨率 {pipe.width}x{pipe.height}")

    totals = []
    per = {}
    for _ in range(args.loops):
        for img in frames:
            t0 = time.perf_counter()
            pipe.process(img, stamp=time.monotonic())
            totals.append((time.perf_counter() - t0) * 1000.0)
            for k, v in pipe.timings.items():
                per.setdefault(k, []).append(v)

    med = statistics.median(totals)
    p95 = sorted(totals)[int(len(totals) * 0.95) - 1]
    print(f"\n总耗时  中位数 {med:6.2f} ms   P95 {p95:6.2f} ms   最大 {max(totals):6.2f} ms")
    print(f"理论上限 {1000.0 / med:6.1f} fps（30 Hz 预算 33.3 ms）")
    print("\n各检测器（中位数）:")
    for name, vals in sorted(per.items(), key=lambda kv: -statistics.median(kv[1])):
        print(f"  {name:<10} {statistics.median(vals):6.2f} ms")

    if p95 > 33.3:
        print("\n警告: P95 超过 33.3 ms，30 Hz 会掉帧；建议降低处理分辨率或减少检测器频率")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
