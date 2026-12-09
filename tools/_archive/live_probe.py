#!/usr/bin/env python3
"""原地取景 + 视觉读数（车不动、不发 PWM）。

只做三件事：
  1. 打开相机（640x480 MJPG，纯自动曝光），丢掉前 N 帧等曝光稳定；
  2. 把连续若干帧喂进 VisionPipeline（正常流水线，含历史/自学习），
     逐帧打印 err / conf / 引擎 / 左右线 / 跨度 / 学到半宽 / 探测行；
  3. 存 3 张原始帧到 logs/live_*.jpg，供人眼复核。

用法（车上）：
    python3 tools/live_probe.py            # 默认 30 帧
    python3 tools/live_probe.py --frames 60
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision.pipeline import VisionPipeline  # noqa: E402


def open_cam(device, cfg_cam=None) -> cv2.VideoCapture:
    cfg_cam = cfg_cam or {}
    # device 可以是 int 索引或 /dev/v4l/by-id/... 路径（2026-11-19 教训：
    # USB 重新枚举后 index 0 变成 H65 红绿灯相机，索引方式会打错相机）。
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        raise SystemExit(f"[ERR] 相机打不开: {device}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    # 2026-11-19：采集分辨率跟 config 的 capture_width/height 一致。
    # 相机在非全分辨率下会换传感器模式（H65 实测 640x480 与 720p 视角完全不同），
    # 探测脚本用别的分辨率会得到与主循环不一致的结论。
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg_cam.get("capture_width", 1280)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg_cam.get("capture_height", 720)))
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=20, help="丢弃前多少帧等自动曝光")
    ap.add_argument("--device", default=None,
                    help="相机索引或 by-id 路径；缺省读 config.yaml 的 camera.device")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "logs"))
    a = ap.parse_args()

    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
    vcfg = dict(cfg["camera"])
    vcfg["lane_half_width_px"] = cfg["control"].get("lane_half_width_px", 96.0)
    vcfg.update(cfg.get("vision", {}) or {})
    vcfg["debug"] = False
    pipe = VisionPipeline(vcfg)
    pipe.signal_cfg = cfg.get("signal", {}) or {}

    dev = a.device
    if dev is None:
        dev = (cfg.get("camera") or {}).get("device", 0)
        if isinstance(dev, str) and not dev.startswith("/dev/"):
            dev = 0
    cap = open_cam(dev, cfg.get("camera") or {})
    print(f"[CAM] device = {dev}")
    for _ in range(max(0, a.warmup)):
        cap.read()

    os.makedirs(a.outdir, exist_ok=True)
    keep = {0, a.frames // 2, a.frames - 1}
    errs, spans, rows = [], [], []
    fps_t = time.time()
    for i in range(a.frames):
        ok, frame = cap.read()
        if not ok or frame is None:
            print(f"[WARN] 第 {i} 帧读失败（相机掉线？）")
            continue
        if i in keep:
            cv2.imwrite(os.path.join(a.outdir, f"live_{i:02d}.jpg"), frame)
        perc = pipe.process(frame)
        lane = perc.lane
        tr = pipe.last_trace or {}
        l = lane.left_px
        r = lane.right_px
        span = (r - l) if (l > 0 and r > 0) else -1.0
        print(
            f"f{i:03d} err={lane.error_px:+7.1f} conf={lane.confidence:4.2f} "
            f"{str(tr.get('engine','?')):18s} l={l:7.1f} r={r:7.1f} span={span:6.1f} "
            f"hw={float(tr.get('hw',0) or 0):5.1f} py={float(tr.get('py',0) or 0):5.1f} "
            f"sl={float(tr.get('sl',0) or 0):+.2f} sr={float(tr.get('sr',0) or 0):+.2f} "
            f"valid={int(bool(lane.valid))}"
        )
        if lane.valid:
            errs.append(lane.error_px)
            if span > 0:
                spans.append(span)
        rows.append((lane.error_px, lane.confidence, span))
    cap.release()

    el = max(1e-6, time.time() - fps_t)
    print("-" * 78)
    if errs:
        e = np.asarray(errs, dtype=np.float64)
        print(
            f"有效帧 {len(errs)}/{a.frames}  err: 中位 {np.median(e):+.1f}  "
            f"均值 {e.mean():+.1f}  标准差 {e.std():.1f}  范围 {e.min():+.1f}~{e.max():+.1f}"
        )
    else:
        print("一帧有效车道线都没有：检查相机朝向/亮度/白线是否在视野里")
    if spans:
        s = np.asarray(spans, dtype=np.float64)
        print(
            f"双线跨度: 中位 {np.median(s):.0f}  范围 {s.min():.0f}~{s.max():.0f}"
            f"  （配置基准 2×{vcfg['lane_half_width_px']:.0f}={2*vcfg['lane_half_width_px']:.0f}）"
        )
    print(f"处理速度 {a.frames/el:.1f} fps")
    print(f"存图 -> {a.outdir}/live_*.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
