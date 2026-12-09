#!/usr/bin/env python3
"""把一段录制视频渲染成"能直接看"的调试图视频。

    python3 tools/render_video.py --video logs/sp2.mp4 --out logs/diag/videos/sp2.mp4
    python3 tools/render_video.py --video logs/sp2.mp4 --start 700 --end 1400 --scale 2

画面上会同时给出：
  左：原图 + 最终左右线（绿粗）+ HOUGH 线（蓝细）+ STABLE 线（红细）+ 中心/画面中线
  右上：该帧实际生效引擎的二值掩码
  上方文字：状态/动作、err、置信度、引擎、学到的半车道宽、连续丢线帧、检测项
  右下：err 历史曲线（最近 300 帧），能一眼看出"是不是越跑越偏"

为什么要这个工具：逐帧 CSV 只能看数字，单张 jpg 只能看一帧。评判"循迹有没有跑偏、
丢线时是什么画面"必须看连续播放，而且要能暂停在出问题的那一秒。
"""
from __future__ import annotations

import argparse
import collections
import os
import sys

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mission.state_machine import MissionStateMachine, PHASE_ALLOW  # noqa: E402
from vision.pipeline import VisionPipeline  # noqa: E402
from vision.lineguard import ground_ref as lg_ground  # noqa: E402

C_FINAL = (0, 235, 60)      # 最终线（绿）
C_HOUGH = (255, 150, 40)    # HOUGH（蓝）
C_STABLE = (60, 60, 240)    # STABLE（红）
C_MID = (200, 200, 200)     # 画面中线
C_WARN = (0, 200, 255)


def _mask_of(pipe, engine: str):
    e = engine or ""
    if "AGILE" in e:
        return pipe.hough_agile.last_mask
    if "LOW_LIGHT" in e:
        return pipe.low_light.last_mask
    if "HOUGH" in e:
        return pipe.hough.last_mask
    return pipe.track.last_mask


def _draw_line(canvas, x_bottom, slope, scale, color, thick):
    """按 x = a*y + b 把线画到画面上（x_bottom 是处理尺寸下底部的位置）。"""
    h = canvas.shape[0]
    xb = x_bottom * scale
    yb = h - 1
    spans = []
    for y in range(h - 1, -1, -1):
        x = xb + slope * scale * (y - yb) / scale
        if -50 <= x <= canvas.shape[1] + 50:
            spans.append((int(x), y))
        if len(spans) >= 2:
            break
    if not spans:
        return
    x0, y0 = spans[0]
    # 往上画 55% 画面高度，够看清方向
    y1 = max(0, int(h * 0.42))
    x1 = int(xb + slope * (y1 - yb) * 1.0)
    cv2.line(canvas, (x0, y0), (x1, y1), color, thick)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="渲染循迹调试图视频")
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--out", default="")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--out-fps", type=float, default=0.0, help="默认 = 源 fps")
    ap.add_argument("--scale", type=int, default=2, help="放大倍数（处理尺寸 320x240 -> x2）")
    ap.add_argument("--autostart", action="store_true", help="跳过挡板流程，直接从 CRUISE 开始")
    ap.add_argument("--no-mission", action="store_true", help="只跑视觉，不跑状态机")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    vcfg = dict(cfg.get("camera", {}))
    vcfg["lane_half_width_px"] = cfg["control"].get("lane_half_width_px", 96)
    vcfg.update(cfg.get("vision", {}))
    vcfg["debug"] = False
    pipe = VisionPipeline(vcfg)
    pipe.signal_cfg = cfg.get("signal", {}) or {}
    sm = None if a.no_mission else MissionStateMachine(cfg)

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        print(f"打不开 {a.video}", file=sys.stderr)
        return 2
    src_fps = cap.get(cv2.CAP_PROP_FPS) or a.fps
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    end = a.end or total
    out_fps = a.out_fps or src_fps

    out_path = a.out or os.path.join(ROOT, "logs", "diag", "videos",
                                     os.path.splitext(os.path.basename(a.video))[0] + "_trace.mp4")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    dt = 1.0 / max(1.0, a.fps)
    t = 0.0
    if sm is not None:
        sm.reset(t)
        if a.autostart:
            from mission.state_machine import State
            sm.state = State.CRUISE
            sm.phase = 1
            sm._t_state = t
            sm._t_run = t

    writer = None
    err_hist = collections.deque(maxlen=300)
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx < a.start:
            # 起点之前的帧也要真跑一遍（只是不写视频），否则状态机/宽度学习
            # 会从片段起点重新开始，画面上的阶段号和全片对不上：
            # 比如从 f700 开始渲染，车一进画面就"发现斑马线"停车，
            # 而全片里它其实到 f739 才停。
            small0 = cv2.resize(frame, (pipe.width, pipe.height), interpolation=cv2.INTER_AREA)
            perce0 = pipe.process(small0, stamp=t)
            if sm is not None:
                sm.step(t, "AUTO", perce0)
            t += dt
            continue
        if idx > end:
            break
        t += dt

        small = cv2.resize(frame, (pipe.width, pipe.height), interpolation=cv2.INTER_AREA)
        perce = pipe.process(small, stamp=t)
        out = sm.step(t, "AUTO", perce) if sm is not None else None

        sc = a.scale
        canvas = cv2.resize(small, (pipe.width * sc, pipe.height * sc),
                            interpolation=cv2.INTER_NEAREST)
        h, w = canvas.shape[:2]
        tr = pipe.last_trace or {}
        lane = perce.lane
        err_hist.append(lane.error_px if lane.valid else np.nan)

        # 画面中线
        cv2.line(canvas, (w // 2, 0), (w // 2, h), C_MID, 1)

        # 三个引擎的线（细）
        for key, color in (("hough", C_HOUGH), ("stable_raw", C_STABLE)):
            d = tr.get(key) or {}
            if d.get("valid"):
                if d.get("l", -1) > 0:
                    _draw_line(canvas, d["l"], d.get("sl", 0.0), sc, color, 1)
                if d.get("r", -1) > 0:
                    _draw_line(canvas, d["r"], d.get("sr", 0.0), sc, color, 1)

        # 最终线（粗）
        if lane.left_px > 0:
            _draw_line(canvas, lane.left_px, lane.left_slope, sc, C_FINAL, 2)
        if lane.right_px > 0:
            _draw_line(canvas, lane.right_px, lane.right_slope, sc, C_FINAL, 2)
        if lane.valid:
            cx = int(lane.center_px * sc)
            cv2.line(canvas, (cx, h), (cx, 0), C_FINAL, 1)
            cv2.circle(canvas, (cx, h - 12), 4, C_FINAL, -1)

        # 白漆掩码小窗（右下）：用 lineguard 同一套判据重新算，
        # 这样"线是不是压在白漆上"可以直接用眼睛验证。
        # （各引擎自己的 last_mask 太稀疏：hough 只有 0.59% 非零，缩到 1/4 后全黑，
        #   看图的人会以为检测失效。）
        try:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            gref = lg_ground(gray)
            white = (((gray.astype(np.int16) > gref + 40) &
                      (gray > 105)).astype(np.uint8)) * 255
            white = cv2.dilate(white, np.ones((3, 3), np.uint8), iterations=1)
        except Exception:
            white = None
        if white is not None:
            mb = cv2.cvtColor(white, cv2.COLOR_GRAY2BGR)
            bw = min(w // 3, 220 * sc // 2) or w // 3
            bh = int(bw * h / w)
            mb = cv2.resize(mb, (bw, bh), interpolation=cv2.INTER_NEAREST)
            # 在掩码上画出最终线的位置，看它压不压在白漆上
            for xx, ss in ((lane.left_px, lane.left_slope),
                           (lane.right_px, lane.right_slope)):
                if xx > 0:
                    xb = xx / pipe.width * bw
                    yb = bh - 1
                    x1 = int(xb + ss * (0 - yb) * (bh / pipe.height))
                    cv2.line(mb, (int(xb), yb), (x1, 0), C_FINAL, 1)
            cv2.putText(mb, "white mask", (3, 11), cv2.FONT_HERSHEY_SIMPLEX,
                        0.32, (0, 255, 255), 1)
            canvas[h - bh:, w - bw:] = mb

        # 文字面板
        ui = cv2.FONT_HERSHEY_SIMPLEX
        fs = 0.42 * max(1, sc) * 0.75
        y = int(16 * sc * 0.55) + 4
        st = str(out.state) if out is not None else "-"
        note = out.note if out is not None else ""
        ph = getattr(sm, "phase", -1) if sm is not None else -1
        # 阶段号 + 该阶段白名单，一眼看出"现在只该认什么"
        allow = PHASE_ALLOW.get(ph)
        ph_txt = f"P{ph}" if allow is None else f"P{ph}[{'/'.join(allow)}]"
        cv2.putText(canvas, f"{st}  {ph_txt}", (6, y), ui, fs, (0, 255, 255), 1, cv2.LINE_AA)
        y += int(15 * sc * 0.75)
        cv2.putText(canvas,
                    f"err={lane.error_px:+6.1f} conf={lane.confidence:.2f}",
                    (6, y), ui, fs, C_FINAL if lane.valid else C_WARN, 1, cv2.LINE_AA)
        y += int(15 * sc * 0.75)
        cv2.putText(canvas,
                    f"{tr.get('engine','?')} hw={float(tr.get('hw',0) or 0):.0f} lost={pipe.lost_keep_frames}",
                    (6, y), ui, fs, (200, 220, 255), 1, cv2.LINE_AA)
        y += int(15 * sc * 0.75)
        dets = " ".join(f"{k}" for k in (perce.detections or {})) or "-"
        cv2.putText(canvas, f"{dets}", (6, y), ui, fs * 0.9, (180, 255, 180), 1, cv2.LINE_AA)
        if note:
            y += int(15 * sc * 0.75)
            cv2.putText(canvas, note, (6, y), ui, fs * 0.9, (255, 255, 160), 1, cv2.LINE_AA)

        # err 曲线（底部）
        gh = int(46 * max(1, sc) * 0.7)
        gx0, gx1 = 6, min(w - w // 4 - 8, int(w * 0.62))
        gy0, gy1 = h - gh - 4, h - 4
        cv2.rectangle(canvas, (gx0, gy0), (gx1, gy1), (40, 40, 40), -1)
        mid = (gy0 + gy1) // 2
        cv2.line(canvas, (gx0, mid), (gx1, mid), (90, 90, 90), 1)
        n = len(err_hist)
        if n > 1:
            for i in range(1, n):
                v0, v1 = err_hist[i - 1], err_hist[i]
                if np.isnan(v0) or np.isnan(v1):
                    continue
                x0 = gx0 + int((i - 1) * (gx1 - gx0) / max(1, 299))
                x1 = gx0 + int(i * (gx1 - gx0) / max(1, 299))
                y0 = int(mid - max(-1.0, min(1.0, v0 / 60.0)) * (gh / 2 - 2))
                y1 = int(mid - max(-1.0, min(1.0, v1 / 60.0)) * (gh / 2 - 2))
                cv2.line(canvas, (x0, y0), (x1, y1), (80, 220, 255), 1)

        if writer is None:
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                     out_fps, (w, h))
            if not writer.isOpened():
                print(f"无法写 {out_path}", file=sys.stderr)
                return 3
        writer.write(canvas)
        if idx % 300 == 0:
            print(f"  {idx}/{end} 帧 ...", flush=True)

    cap.release()
    if writer is not None:
        writer.release()
    print(f"[OK] {out_path}  ({idx - a.start + 1} 帧, {w}x{h}, {out_fps:.0f}fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
