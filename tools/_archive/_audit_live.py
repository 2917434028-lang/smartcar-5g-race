#!/usr/bin/env python3
"""静态实测帧审计：同一帧分别跑 HOUGH / STABLE 两个引擎，画线对比。

用途（2026-11-19 跑道现场）：
  live_probe 只给融合结果（conf 恒 0.95，无区分度）。
  本脚本把每帧拆开看两个引擎各自锁到哪两条线、conf 多少、err 差多少，
  用于判断"双线跨度 202 vs 基准 230"到底锁的是车道边线还是分道线。

用法：
    python tools/_audit_live.py logs/car_live_1119
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision.pipeline import HoughTracker, PureStableTracker, VisionPipeline  # noqa: E402


def build_cfg():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
    v = dict(cfg["camera"])
    v["lane_half_width_px"] = cfg["control"]["lane_half_width_px"]
    v.update(cfg["vision"])
    v["debug"] = False
    return cfg, v


def draw_line(img, x_bottom, x_probe, color, y_bottom, y_probe, tag):
    if x_bottom <= 0:
        return
    cv2.line(img, (int(x_bottom), int(y_bottom)), (int(x_probe), int(y_probe)), color, 2)
    cv2.putText(img, tag, (int(x_bottom) - 20, int(y_bottom) - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "logs/car_live_1119"
    outdir = os.path.join(ROOT, src, "audit")
    os.makedirs(outdir, exist_ok=True)
    cfg, v = build_cfg()
    W, H = int(v.get("width", 320)), int(v.get("height", 240))

    pipe = VisionPipeline(v)
    pipe.signal_cfg = cfg.get("signal", {}) or {}
    hough = HoughTracker(W, H, v)
    stable = PureStableTracker(W, H, v)

    rows = []
    files = sorted(f for f in os.listdir(os.path.join(ROOT, src)) if f.endswith(".jpg"))
    for name in files:
        img = cv2.imread(os.path.join(ROOT, src, name))
        if img is None:
            continue
        perc = pipe.process(img)
        lane = perc.lane
        tr = pipe.last_trace or {}

        # 两个引擎单独跑（同样的缩放口径）
        small = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        hi = hough.detect(small.copy())
        si = stable.detect(small.copy())

        y_bot, y_probe = int(H * 0.95), int(H * 0.70)
        canvas = small.copy()
        draw_line(canvas, hi.left_px, hi.left_px, (0, 255, 255), y_bot, y_probe, "H")
        draw_line(canvas, hi.right_px, hi.right_px, (0, 255, 255), y_bot, y_probe, "")
        draw_line(canvas, si.left_px, si.left_px, (255, 0, 255), y_bot - 8, y_probe, "S")
        draw_line(canvas, si.right_px, si.right_px, (255, 0, 255), y_bot - 8, y_probe, "")
        cv2.putText(canvas, f"F err={lane.error_px:+.1f} c={lane.confidence:.2f} {tr.get('engine','?')}",
                    (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        cv2.putText(canvas, f"H err={hi.error_px:+.1f} c={hi.confidence:.2f} v={int(hi.valid)}",
                    (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        cv2.putText(canvas, f"S err={si.error_px:+.1f} c={si.confidence:.2f} v={int(si.valid)}",
                    (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 255), 1)
        cv2.imwrite(os.path.join(outdir, "audit_" + name), canvas)

        span_h = hi.right_px - hi.left_px if (hi.left_px > 0 and hi.right_px > 0) else -1
        span_s = si.right_px - si.left_px if (si.left_px > 0 and si.right_px > 0) else -1
        rows.append((name, lane.error_px, lane.confidence, tr.get("engine", "?"),
                     hi.error_px, hi.confidence, int(hi.valid), span_h,
                     si.error_px, si.confidence, int(si.valid), span_s))
        print(f"{name:14s} F err={lane.error_px:+6.1f} c={lane.confidence:.2f} {tr.get('engine','?'):16s} | "
              f"H err={hi.error_px:+6.1f} c={hi.confidence:.2f} v={int(hi.valid)} span={span_h:5.1f} | "
              f"S err={si.error_px:+6.1f} c={si.confidence:.2f} v={int(si.valid)} span={span_s:5.1f}")

    if rows:
        print("-" * 100)
        for idx, tag in ((1, "F"), (4, "H"), (8, "S")):
            errs = np.array([r[idx] for r in rows if r[3] != "NONE"] or [0])
            print(f"{tag}: err 中位 {np.median(errs):+.1f}  std {errs.std():.1f}")
        hs = [r[7] for r in rows if r[7] > 0]
        ss = [r[11] for r in rows if r[11] > 0]
        if hs: print(f"H span 中位 {np.median(hs):.0f}")
        if ss: print(f"S span 中位 {np.median(ss):.0f}")
    print(f"叠图 -> {outdir}")


if __name__ == "__main__":
    main()
