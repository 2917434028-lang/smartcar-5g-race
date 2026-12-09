#!/usr/bin/env python3
"""挡板"可信门槛"现场探针（2026-11-28 14:30）。

用**辅线 XWF 相机**（生产链路里挡板就走它）+ `xwf_aux.detect_barrier_xwf`
逐帧跑检测，再按任务层的三道门槛判断"这一帧会不会让车进泊车"：

  · cx 在 0.15 ~ 0.85          —— 贴边的近景块不是停车区挡板
  · d 在 park_entry_min_m ~ park_approach_dist_m
  · 横向偏移 lat <= park_lat_max_m
  · 连续 park_entry_confirm 帧都过 —— 才真的进 PARK_APPROACH

用法：
    python3 tools/barrier_gate_probe.py              # 10 帧
    python3 tools/barrier_gate_probe.py --frames 20 --save /tmp
    python3 tools/barrier_gate_probe.py --raw        # 不做 320x240 降采样，看原图

输出每一帧的候选框（cx/cy/w/h/d/lat）与判定，最后给"会不会进泊车"的结论。
不写任何 PWM，纯只读，安全。
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vision import xwf_aux  # noqa: E402


def find_xwf() -> str:
    for p in sorted(glob.glob("/dev/v4l/by-id/*")):
        if "XWF" in os.path.basename(p).upper():
            return os.path.realpath(p)
    return ""


def overlaps(a, b) -> bool:
    """与生产链路同一判据：中心点互落在对方框内（放宽 0.6 倍）。"""
    dx = abs(a.cx - b.cx) * 320.0
    dy = abs(a.cy - b.cy) * 240.0
    aw, bw = max(6.0, a.w * 320.0), max(6.0, b.w * 320.0)
    ah, bh = max(6.0, a.h * 240.0), max(6.0, b.h * 240.0)
    return dx <= 0.6 * (aw + bw) / 2.0 and dy <= 0.6 * (ah + bh) / 2.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="挡板可信门槛现场探针（只读）")
    ap.add_argument("-c", "--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--save", default="/tmp")
    ap.add_argument("--raw", action="store_true", help="不降采样到 320x240")
    ap.add_argument("--device", default="", help="手动指定相机（默认自动找 XWF）")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    m = cfg.get("mission", {}) or {}
    d_min = float(m.get("park_entry_min_m", 0.30))
    d_max = float(m.get("park_approach_dist_m", 5.0))
    lat_max = float(m.get("park_lat_max_m", 0.45))
    w_max = float(m.get("park_entry_max_w", 0.60))
    need = int(m.get("park_entry_confirm", 2))

    dev = args.device or find_xwf()
    if not dev:
        print("没找到 XWF 辅线相机，用 --device 手动指定", file=sys.stderr)
        return 2
    print(f"辅线相机: {dev}")
    print(f"门槛: cx 0.15~0.85 | d {d_min:.2f}~{d_max:.1f}m | w<={w_max:.2f} "
          f"| lat<={lat_max:.2f}m | 连续{need}帧")

    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        print("打不开相机", file=sys.stderr)
        return 2
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    for _ in range(15):          # 暖机，丢掉自动曝光还没稳定的帧
        cap.read()

    ok_cnt = 0
    streak = 0
    best_streak = 0
    for i in range(max(1, args.frames)):
        ok, frame = cap.read()
        if not ok or frame is None:
            print(f"f{i:02d} 读帧失败")
            continue
        img = frame if args.raw else cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)

        dets = xwf_aux.detect_barrier_xwf(img)
        # 生产链路：和锥桶重叠的挡板一律丢弃（锥桶和挡板 HSV 重叠）
        try:
            from vision.cone import detect_cones
            cones = detect_cones(img)
        except Exception:
            cones = []
        keep = [d for d in dets if not any(overlaps(d, c) for c in cones)]

        if not keep:
            print(f"f{i:02d} 无挡板候选")
            streak = 0
            continue

        frame_ok = False
        for d in keep:
            lat = abs(float(d.cx) - 0.5) * 0.40 / max(1e-3, float(d.w))
            reasons = []
            if not (0.15 <= float(d.cx) <= 0.85):
                reasons.append("贴边")
            if not (d_min <= float(d.distance_m) <= d_max):
                reasons.append(f"距离{d:.2f}m出界")
            if lat > lat_max:
                reasons.append(f"横偏{lat:.2f}m过大")
            if float(d.w) > w_max:
                reasons.append(f"宽{d.w:.2f}画幅(满幅假框)")
            verdict = "过" if not reasons else "拒(" + "/".join(reasons) + ")"
            frame_ok = frame_ok or not reasons
            print(f"f{i:02d} cx={d.cx:.3f} cy={d.cy:.2f} w={d.w:.3f} h={d.h:.3f} "
                  f"d={d.distance_m:5.2f}m lat={lat:5.2f}m  {verdict}"
                  f"{'  [与锥桶重叠已丢]' if d in dets and d not in keep else ''}")

        if frame_ok:
            ok_cnt += 1
            streak += 1
            best_streak = max(best_streak, streak)
        else:
            streak = 0

        if i == 0:
            ann = img.copy() if not args.raw else cv2.resize(img, (320, 240))
            for d in keep:
                x1 = int((d.cx - d.w / 2) * 320); x2 = int((d.cx + d.w / 2) * 320)
                y1 = int((d.cy - d.h / 2) * 240); y2 = int((d.cy + d.h / 2) * 240)
                cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 0, 255), 1)
            p = os.path.join(args.save, "barrier_gate_probe.jpg")
            cv2.imwrite(p, ann)
            print(f"标注图: {p}")

    cap.release()
    print("-" * 60)
    print(f"可信帧 {ok_cnt}/{args.frames}，最长连续 {best_streak} 帧（门槛 {need} 帧）")
    if best_streak >= need:
        print("结论：>>> 会进 PARK_APPROACH <<<（真实场景请确认距离是否真的 <= "
              f"{d_max:.1f}m）")
    else:
        print("结论：不会进泊车（当前画面没有可信挡板）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
