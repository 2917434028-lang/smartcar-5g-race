#!/usr/bin/env python3
"""生成循迹「原图 / 掩码 / 检测叠加」四联图（2026-11-14）。

为什么单独做这套图：
  replay_video.py 的 debug 帧只画了检测结果，看不到**检测器实际吃的掩码**。
  排查"跟错线""把反光当线"时，必须同时看原始像素和掩码。

掩码来源（两路并列，便于互相校验）：
  A. gray>150 二值化 —— 这是 vision/track.py TrackDetector.detect() 真正用的阈值
  B. HSV 白（S<60, V>140）—— "人眼认为的白线"，用于确认 ROI 里到底有没有线

A 与 B 差得远，说明检测器在跟非白线的东西（红跑道高光、白瓷砖、跑道划线）。

用法：
  python tools/lane_shot.py --video logs/sp.mp4 --frames 119,900,2390 --tag sp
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

from config import load_config  # noqa: E402
from vision.pipeline import VisionPipeline  # noqa: E402

OUT_DIR = os.path.join(ROOT, "logs", "lane_shots")


def build_pipe(cfg):
    v = dict(cfg["camera"])
    v["lane_half_width_px"] = cfg["control"]["lane_half_width_px"]
    v.update(cfg["vision"])
    v["debug"] = False
    return VisionPipeline(v)


def masks(small: np.ndarray):
    """对照用掩码：(gray>150, HSV 白)。small 必须是 320x240 处理尺寸。

    注意：这两个不是检测器真正用的掩码，只作"人眼认为的白线"对照。
    真掩码用 VisionPipeline.track.last_mask（PureStableTracker.detect 里
    第 260 行 self.last_mask = thresh），见 tracker_mask()。
    """
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    _, m_gray = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    m_white = cv2.inRange(hsv, np.array([0, 0, 140]), np.array([180, 60, 255]))
    return m_gray, m_white


def tracker_mask(pipe):
    """检测器真正使用的掩码（CLAHE + V/S 阈值 + 阴影剔除后的结果）。"""
    m = getattr(getattr(pipe, "track", None), "last_mask", None)
    if m is None or getattr(m, "size", 0) == 0:
        return np.zeros((240, 320), np.uint8)
    return m


def up(img, scale=2):
    return cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale),
                      interpolation=cv2.INTER_NEAREST)


def label(img, text, y=18, color=(0, 255, 255)):
    cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_overlay(small, lane, engine, raw_shape):
    vis = small.copy()
    h, w = vis.shape[:2]
    if lane.valid:
        # 左右边界（检测值）
        if lane.left_px > 0:
            cv2.line(vis, (int(lane.left_px), h - 2), (int(lane.left_px), int(h * 0.72)), (0, 255, 0), 1)
        if lane.right_px > 0:
            cv2.line(vis, (int(lane.right_px), h - 2), (int(lane.right_px), int(h * 0.72)), (0, 255, 0), 1)
        # 车道中心（橙） / 画面中心（白）
        cx = int(w / 2 - lane.error_px)
        cv2.line(vis, (w // 2, h - 2), (w // 2, int(h * 0.55)), (255, 255, 255), 1)
        cv2.line(vis, (cx, h - 2), (cx, int(h * 0.55)), (0, 165, 255), 1)
        cv2.circle(vis, (cx, h - 8), 3, (0, 165, 255), -1)
        txt = f"err={lane.error_px:+.1f}px  conf={lane.confidence:.2f}"
        col = (0, 255, 0)
    else:
        txt = "LANE INVALID"
        col = (0, 0, 255)
    vis = up(vis)
    cv2.putText(vis, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1, cv2.LINE_AA)
    label(vis, f"{engine}  raw={raw_shape[1]}x{raw_shape[0]}->320x240", 46, (200, 255, 200))
    return vis


def compose(small, m_tracker, m_gray, m_white, overlay, title, idx, out_base):
    m1 = up(cv2.cvtColor(m_tracker, cv2.COLOR_GRAY2BGR))
    m2 = up(cv2.cvtColor(m_gray, cv2.COLOR_GRAY2BGR))
    label(m1, "A tracker.last_mask (PureStableTracker 真掩码)", 22)
    label(m2, "B gray>150 (对照)", 22)
    top = np.hstack([up(small), overlay])
    bot = np.hstack([m1, m2])
    grid = np.vstack([top, bot])
    cv2.rectangle(grid, (0, 0), (grid.shape[1] - 1, grid.shape[0] - 1), (80, 80, 80), 1)
    cv2.putText(grid, title, (10, grid.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(grid, title, (10, grid.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1, cv2.LINE_AA)
    p = os.path.join(OUT_DIR, f"{out_base}_f{idx:05d}_quad.jpg")
    cv2.imwrite(p, grid)
    cv2.imwrite(os.path.join(OUT_DIR, f"{out_base}_f{idx:05d}_mask_tracker.png"), m_tracker)
    cv2.imwrite(os.path.join(OUT_DIR, f"{out_base}_f{idx:05d}_mask_gray150.png"), m_gray)
    cv2.imwrite(os.path.join(OUT_DIR, f"{out_base}_f{idx:05d}_mask_hsvwhite.png"), m_white)
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--frames", required=True, help="逗号分隔帧号（1-based）")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    pipe = build_pipe(cfg)
    want = {int(x) for x in a.frames.split(",") if x.strip()}
    tag = a.tag or os.path.splitext(os.path.basename(a.video))[0]

    # 关键：检测器有状态（left_base/right_base/cx 都是逐帧平滑的），
    # 只喂目标帧等于冷启动，err 会假性为 0、左右线还是初始基准。
    # 所以每个目标帧前面串 WARMUP 帧，让图反映"稳定工作"时的真实输出。
    WARMUP = 150
    cap = cv2.VideoCapture(a.video)
    idx = 0
    made = []
    pending = sorted(want)
    while pending:
        ok, fr = cap.read()
        if not ok:
            break
        idx += 1
        for t in list(pending):
            if t - WARMUP <= idx <= t:
                per = pipe.process(fr)
                if idx == t:
                    lane = per.lane
                    small = cv2.resize(fr, (320, 240), interpolation=cv2.INTER_AREA)
                    m_gray, m_white = masks(small)
                    m_tr = tracker_mask(pipe)
                    ov = draw_overlay(small, lane, pipe.last_engine, fr.shape)
                    title = f"{tag} f{idx} t={idx/30.0:.1f}s"
                    made.append(compose(small, m_tr, m_gray, m_white, ov, title, idx, tag))
                    print(f"[{tag}] f{idx} valid={lane.valid} err={lane.error_px:+.1f} "
                          f"L={lane.left_px:.0f} R={lane.right_px:.0f} eng={pipe.last_engine} "
                          f"gray_px={int((m_gray>0).sum())} white_px={int((m_white>0).sum())}")
                    pending.remove(t)
            elif idx > t:
                print(f"[{tag}] f{t} 超出视频长度，跳过")
                pending.remove(t)
    cap.release()
    for p in made:
        print("  ->", os.path.relpath(p, ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
