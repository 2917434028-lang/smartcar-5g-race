#!/usr/bin/env python3
"""巡线鲁棒性统计（逐帧，不做抽样）。

回答的问题：
  - 多少帧是"双线真配对"，多少帧靠单线补全？
  - 跨度是否落在配置基准附近（基准 lane_half_width_px*2）？
  - 右线/左线有没有贴到画面边缘（=跟到跑道边界或背景）？
  - 检测线是否真的压在白色像素上（掩码覆盖率）？

为什么必须逐帧：抽样会漏掉"偶发偏一下"。sp f119 就是这样漏掉的
——单看 10 张没觉得偏，逐帧统计才发现跨度长期在 240~280（应为 192）。

用法：
  python tools/lane_robustness.py --video logs/sp2.mp4
  python tools/lane_robustness.py --video logs/sp.mp4 --start 1 --end 800
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "tools"))

from config import load_config  # noqa: E402
from lane_shot import build_pipe, tracker_mask  # noqa: E402


def coverage(mask, x, y0=180, y1=238, half=6):
    """检测线 ±half 列内，掩码像素占比。0 = 完全悬空。"""
    if x is None or x <= 0 or x >= mask.shape[1]:
        return -1.0
    x = int(round(x))
    a, b = max(0, x - half), min(mask.shape[1], x + half + 1)
    seg = mask[y0:y1, a:b]
    if seg.size == 0:
        return -1.0
    return float((seg > 0).sum()) / seg.size


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=0)
    a = ap.parse_args()

    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    base_w = float(cfg["control"]["lane_half_width_px"]) * 2.0
    lo, hi = 0.80 * base_w, 1.25 * base_w
    pipe = build_pipe(cfg)

    cap = cv2.VideoCapture(a.video)
    idx = 0
    n = n_valid = 0
    n_double = n_single = 0
    span_in = 0
    edge_r = edge_l = 0
    spans, covs_l, covs_r = [], [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        idx += 1
        if idx < a.start:
            continue
        if a.end and idx > a.end:
            break
        per = pipe.process(fr)
        lane = per.lane
        n += 1
        if not lane.valid:
            continue
        n_valid += 1
        span = lane.right_px - lane.left_px
        spans.append(span)
        if lane.confidence >= 0.9:
            n_double += 1
            m = tracker_mask(pipe)
            covs_l.append(coverage(m, lane.left_px))
            covs_r.append(coverage(m, lane.right_px))
        else:
            n_single += 1
        if lo <= span <= hi:
            span_in += 1
        if lane.right_px >= 300:
            edge_r += 1
        if lane.left_px <= 8:
            edge_l += 1
    cap.release()

    def pct(x, d=n):
        return f"{x}/{d} ({x / max(1, d) * 100:.1f}%)"

    print("=" * 76)
    print(f"{os.path.basename(a.video)}  帧 {n}  valid {pct(n_valid)}")
    print(f"配置基准跨度 {base_w:.0f}px，合理区间 [{lo:.0f}, {hi:.0f}]")
    print("-" * 76)
    print(f"双线真配对(conf>=0.9)  {pct(n_double)}")
    print(f"单线补全(conf<0.9)     {pct(n_single)}")
    print(f"跨度在合理区间         {pct(span_in)}")
    print(f"右线贴边(R>=300)       {pct(edge_r)}")
    print(f"左线贴边(L<=8)         {pct(edge_l)}")
    if spans:
        s = np.array(spans)
        print(f"跨度 p10/50/90 = {np.percentile(s,10):.0f} / {np.percentile(s,50):.0f} / {np.percentile(s,90):.0f}")
    if covs_l:
        cl = np.array([c for c in covs_l if c >= 0])
        cr = np.array([c for c in covs_r if c >= 0])
        if cl.size:
            print(f"左线掩码覆盖率 中位 {np.median(cl):.2f}  <0.15 占 {100*(cl<0.15).mean():.0f}%")
        if cr.size:
            print(f"右线掩码覆盖率 中位 {np.median(cr):.2f}  <0.15 占 {100*(cr<0.15).mean():.0f}%")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
