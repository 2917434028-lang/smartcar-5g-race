#!/usr/bin/env python3
"""近场亮度 / 曝光参数对照实验（车不动）。

跑法：python3 tools/exp_probe.py --tag blc3 --blc 3 --auto 3
     python3 tools/exp_probe.py --tag e250 --auto 1 --exp 250

做的事：用 v4l2-ctl 改曝光类控制 -> 打开相机 -> 丢暖机帧 -> 采 N 帧，
输出：近场亮度（y=380~470 的灰度均值/最大值）、车道线可看到的最低行、
      VisionPipeline 的 err / probe_y / 引擎、以及存一张 jpg。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision.pipeline import VisionPipeline  # noqa: E402


def set_ctrls(dev: str, auto: int | None, exp: int | None, gain: int | None,
              blc: int | None, bright: int | None) -> None:
    args = []
    if auto is not None:
        args.append(f"auto_exposure={auto}")
    if exp is not None:
        args.append(f"exposure_time_absolute={exp}")
    if gain is not None:
        args.append(f"gain={gain}")
    if blc is not None:
        args.append(f"backlight_compensation={blc}")
    if bright is not None:
        args.append(f"brightness={bright}")
    if not args:
        return
    cmd = f"v4l2-ctl -d {dev} --set-ctrl=" + ",".join(args)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(f"[ctrl] {cmd}  rc={r.returncode} {r.stderr.strip()}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="test")
    ap.add_argument("--dev", default="/dev/video0")
    ap.add_argument("--idx", type=int, default=0)
    ap.add_argument("--auto", type=int, default=None)
    ap.add_argument("--exp", type=int, default=None)
    ap.add_argument("--gain", type=int, default=None)
    ap.add_argument("--blc", type=int, default=None)
    ap.add_argument("--bright", type=int, default=None)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=25)
    a = ap.parse_args()

    set_ctrls(a.dev, a.auto, a.exp, a.gain, a.blc, a.bright)

    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
    vcfg = dict(cfg["camera"])
    vcfg["lane_half_width_px"] = cfg["control"].get("lane_half_width_px", 96.0)
    vcfg.update(cfg.get("vision", {}) or {})
    vcfg["debug"] = False
    pipe = VisionPipeline(vcfg)
    pipe.signal_cfg = cfg.get("signal", {}) or {}

    cap = cv2.VideoCapture(a.idx, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(a.warmup):
        cap.read()

    errs, pys, engs = [], [], []
    last = None
    gray_stats = []
    for i in range(a.frames):
        ok, frame = cap.read()
        if not ok or frame is None:
            print("[WARN] 读帧失败")
            continue
        last = frame
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        near = g[380:470, :]
        gray_stats.append((near.mean(), near.max(), np.percentile(near, 99)))
        perc = pipe.process(frame)
        tr = pipe.last_trace or {}
        if perc.lane.valid:
            errs.append(perc.lane.error_px)
            engs.append(str(tr.get("engine", "?")))
        pys.append(float(perc.lane.probe_y or 0))
    cap.release()

    if last is not None:
        out = os.path.join(ROOT, "logs", f"exp_{a.tag}.jpg")
        cv2.imwrite(out, last)
    if gray_stats:
        m = np.asarray(gray_stats)
        print(f"[近场 y380~470] 均值 {m[:,0].mean():5.1f}  最大 {m[:,1].mean():5.1f}  P99 {m[:,2].mean():5.1f}")
    if errs:
        e = np.asarray(errs)
        print(f"[视觉] 有效 {len(errs)}/{a.frames}  err 中位 {np.median(e):+.1f} 标准差 {e.std():.1f}"
              f" | probe_y 中位 {np.median(pys):.0f}（0=线的位置就是底部，越大=越得往上看）"
              f" | 引擎 {sorted(set(engs))}")
    else:
        print(f"[视觉] 0 帧有效 | probe_y 中位 {np.median(pys) if pys else -1:.0f}")
    print(f"[jpg] logs/exp_{a.tag}.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
