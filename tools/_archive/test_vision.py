#!/usr/bin/env python3
"""锥桶 / 停车区 视觉检测现场测试（不放车、不写 PWM）。

用法（车上，先停掉 main.py，相机独占）：
    python3 tools/test_vision.py                 # 5 秒，全测（锥桶+挡板+黄线+车道）
    python3 tools/test_vision.py -s 10           # 采 10 秒
    python3 tools/test_vision.py --what cone     # 只看锥桶
    python3 tools/test_vision.py --what park     # 只看停车区（挡板 + 黄胶带）

它跑的是**和比赛完全相同的视觉管线**（VisionPipeline），所以这里看到的结果
就是状态机拿到的结果。输出三类信息：

    1) 每 0.3s 一行实时值（框高/cx/cy/米/置信度）
    2) 结束时的检出率与关键判据（会不会触发 / 会不会进泊车）
    3) logs/vision_test.jpg：画好框的对比图，可直接看有没有框对

判据对照（和 config 一致）：
    锥桶   : 框高 >= cone_trigger_h*240 (默认12px) 才算"该避障了"；
             米数用 d = cone_h_cal_m_px / 框高px
    挡板   : distance_m <= park_approach_dist_m 进泊车；选位用 |cx-车道中心|
    黄胶带 : cy > 0.62 或 distance_m < park_select_dist_m 算"贴到停车线"
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import yaml  # noqa: E402

from vision.cone import detect_cones  # noqa: E402
from vision.pipeline import VisionPipeline  # noqa: E402


def resolve_device(cfg) -> str:
    dev = str(cfg.get("camera", {}).get("device", 0))
    if "XWF" not in dev:                      # 主巡线必须是 XWF
        cands = glob.glob("/dev/v4l/by-id/*XWF*")
        if cands:
            print(f"⚠ 配置的相机不是 XWF（{dev}），改用 {cands[0]}")
            dev = cands[0]
    return dev


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(add_help=True, description="锥桶/停车区视觉检测测试")
    ap.add_argument("-s", "--seconds", type=float, default=5.0)
    ap.add_argument("--what", choices=["all", "cone", "park"], default="all")
    ap.add_argument("-c", "--config", default=os.path.join(ROOT, "config.yaml"))
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    dev = resolve_device(cfg)
    mission = cfg.get("mission", {}) or {}
    cal = float(mission.get("cone_h_cal_m_px", 24.0))
    trig_h = float(mission.get("cone_trigger_h", 0.05)) * 240.0
    park_dist = float(mission.get("park_approach_dist_m", 5.0))
    park_sel = float(mission.get("park_select_dist_m", 1.0))

    v = dict(cfg["camera"])
    v["lane_half_width_px"] = cfg["control"].get("lane_half_width_px", 96)
    v.update(cfg.get("vision", {}) or {})
    v["debug"] = False
    pipe = VisionPipeline(v)

    cap = cv2.VideoCapture(dev)
    if not cap.isOpened():
        print("相机打不开：main.py 还在跑？先 Ctrl+C 停掉（相机独占）。")
        return 2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    for _ in range(12):
        cap.read()

    print(f"相机 {dev}")
    print(f"锥桶触发高 {trig_h:.0f}px(≈{cal / max(1.0, trig_h):.2f}m) | "
          f"挡板进泊车 <= {park_dist:.1f}m | 黄线/挡板选中 <= {park_sel:.2f}m")
    print("-" * 78)

    stats = {"n": 0, "cone": 0, "barrier": 0, "tape": 0}
    best = {"cone": None, "barrier": None, "tape": None}
    shots = []
    t0 = time.time()
    next_print = 0.0
    while time.time() - t0 < args.seconds:
        ok, fr = cap.read()
        if not ok:
            break
        img = cv2.resize(fr, (320, 240))
        out = pipe.process(img, stamp=time.time() - t0)
        stats["n"] += 1
        dets = out.detections

        raw_cones = detect_cones(img)          # 绕过管线直接调检测器，用于区分
        cones = [d for k, d in dets.items() if k.startswith("cone")]
        barrier = dets.get("barrier")
        tape = dets.get("park_tape")

        if cones:
            d = max(cones, key=lambda x: float(x.h))
            stats["cone"] += 1
            if best["cone"] is None or d.h > best["cone"].h:
                best["cone"] = d
        if barrier is not None:
            stats["barrier"] += 1
            if best["barrier"] is None or barrier.confidence > best["barrier"].confidence:
                best["barrier"] = barrier
        if tape is not None:
            stats["tape"] += 1
            if best["tape"] is None or tape.cy > best["tape"].cy:
                best["tape"] = tape

        now = time.time() - t0
        if now >= next_print:
            next_print = now + 0.3
            parts = [f"{now:4.1f}s"]
            if args.what in ("all", "cone"):
                if cones:
                    d = max(cones, key=lambda x: float(x.h))
                    h_px = float(d.h) * 240.0
                    flag = "触发!" if h_px >= trig_h else ""
                    parts.append(f"锥 h={h_px:3.0f}px d={cal / max(1.0, h_px):4.2f}m "
                                 f"cx={d.cx:.2f} c={d.confidence:.2f} {flag}")
                else:
                    parts.append(f"锥 - (直连检出 {len(raw_cones)})")
            if args.what in ("all", "park"):
                if barrier is not None:
                    flag = "进泊车!" if 0 < barrier.distance_m <= park_dist else ""
                    parts.append(f"挡 cx={barrier.cx:.2f} cy={barrier.cy:.2f} "
                                 f"d={barrier.distance_m:.1f}m c={barrier.confidence:.2f} {flag}")
                else:
                    parts.append("挡 -")
                if tape is not None:
                    flag = "到线!" if (tape.cy > 0.62 or 0 < tape.distance_m < park_sel) else ""
                    parts.append(f"带 cy={tape.cy:.2f} d={tape.distance_m:.1f}m "
                                 f"c={tape.confidence:.2f} {flag}")
                else:
                    parts.append("带 -")
            print(" | ".join(parts))

        if len(shots) < 240:
            shots.append(img.copy())

    cap.release()
    n = max(1, stats["n"])
    print("-" * 78)
    print(f"帧数 {stats['n']} | 锥桶 {stats['cone']}/{n} ({stats['cone']*100//n}%) | "
          f"挡板 {stats['barrier']}/{n} ({stats['barrier']*100//n}%) | "
          f"黄线 {stats['tape']}/{n} ({stats['tape']*100//n}%)")

    for key, name in (("cone", "锥桶"), ("barrier", "挡板"), ("tape", "黄线")):
        d = best[key]
        if d is None:
            continue
        if key == "cone":
            h_px = float(d.h) * 240.0
            print(f"最佳{name}: 框高 {h_px:.0f}px = {cal / max(1.0, h_px):.2f}m "
                  f"cx={d.cx:.2f} cy={d.cy:.2f} conf={d.confidence:.2f} "
                  f"-> {'会触发' if h_px >= trig_h else '不会触发（太远/太小）'}")
            if d.cy < 0.45:
                print("  ⚠ cy<0.45：锥桶靠近 ROI 切割线(0.38)，框会被切一半，检出会不稳")
            if not (0.15 <= d.cx <= 0.85):
                print("  ⚠ cx 贴近画面边缘：框被切，检出率会掉，尽量让锥在画面中间再测")
        else:
            print(f"最佳{name}: cx={d.cx:.2f} cy={d.cy:.2f} w={d.w:.2f} h={d.h:.2f} "
                  f"d={d.distance_m:.2f}m conf={d.confidence:.2f}")

    if shots:
        canvas = shots[-1].copy()
        out_img = pipe.process(canvas, stamp=0.0)
        for k, d in out_img.detections.items():
            x1 = int((d.cx - d.w / 2) * 320); y1 = int((d.cy - d.h / 2) * 240)
            x2 = int((d.cx + d.w / 2) * 320); y2 = int((d.cy + d.h / 2) * 240)
            color = (0, 255, 0) if k.startswith("cone") else (
                (255, 128, 0) if k == "barrier" else ((0, 215, 255) if k == "park_tape" else (200, 200, 200)))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
            cv2.putText(canvas, k[:9], (x1, max(9, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.32, color, 1)
        if out_img.lane.valid:
            cv2.line(canvas, (int(out_img.lane.center_px), 240),
                     (int(out_img.lane.center_px), 120), (0, 0, 255), 1)
        path = os.path.join(ROOT, "logs", "vision_test.jpg")
        cv2.imwrite(path, canvas)
        print(f"存图 {path}（绿=锥桶 橙=挡板 黄=黄线 红线=车道中心）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
