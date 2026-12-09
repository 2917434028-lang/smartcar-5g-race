#!/usr/bin/env python3
"""现场快捷检查：抓一帧 -> 跑蓝色挡板检测 -> 存原图/掩码/带框图。

用法（车上）：
    python3 tools/barrier_shot.py                # 存 /tmp/barrier_*.jpg
    python3 tools/barrier_shot.py --raw          # 不裁 0.75，按全幅 320x240

为什么单独写：pipeline 里 barrier 吃的是 crop 0.75 后的 320x240，
直接用 cv2 抓 1280x720 跑检测，几何和运行时不一致，结论会假。
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision.barrier import detect_barrier  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--raw", action="store_true", help="不做 crop 0.75")
    ap.add_argument("--out", default="/tmp")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    cam = cfg["camera"]
    dev = str(cam["device"])
    W, H = int(cam.get("width", 1280)), int(cam.get("height", 720))
    crop = float((cfg.get("vision") or {}).get("lane_crop_ratio", 0.75) or 0.75)

    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    if not cap.isOpened():
        print(f"[FAIL] 打不开相机 {dev}")
        return 2
    fr = None
    for _ in range(15):          # 丢掉曝光未稳定的前几帧
        ok, tmp = cap.read()
        if ok:
            fr = tmp
    cap.release()
    if fr is None:
        print("[FAIL] 读不到帧")
        return 2

    img_raw = cv2.resize(fr, (320, 240)) if a.raw else None
    if a.raw:
        img = img_raw
    else:
        cut = max(2, int(fr.shape[0] * crop))
        img = cv2.resize(fr[:cut, :], (320, 240))

    dets = detect_barrier(img)

    # 蓝色像素体检：HSV H105~118、S>=120 的占比 + 实际 H 分布
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    loose = cv2.inRange(hsv, np.array([100, 100, 40]), np.array([125, 255, 255]))
    strict = cv2.inRange(hsv, np.array([105, 120, 55]), np.array([118, 255, 255]))
    n_loose = int(np.count_nonzero(loose))
    n_strict = int(np.count_nonzero(strict))
    ratio_loose = n_loose / float(img.shape[0] * img.shape[1])

    print(f"设备 {dev}  {W}x{H}  crop={1.0 if a.raw else crop}  -> {img.shape[1]}x{img.shape[0]}")
    print(f"蓝色像素: 宽松(H100-125,S>=100,V>=40) {n_loose}px ({ratio_loose*100:.1f}%)"
          f" | 严格(检测器用的 H105-118,S>=120) {n_strict}px")
    if n_loose:
        ys2, xs2 = np.nonzero(loose)
        print(f"      宽松蓝区域 bbox: x {xs2.min()}~{xs2.max()}  y {ys2.min()}~{ys2.max()}"
              f"  cy={(ys2.min()+ys2.max())/2/img.shape[0]:.2f}")
    if dets:
        for d in dets:
            print(f"[HIT] barrier cx={d.cx:.2f} cy={d.cy:.2f} w={d.w:.2f} h={d.h:.2f} "
                  f"area={d.area_ratio:.3f} dist={d.distance_m:.2f}m conf={d.confidence:.2f}")
    else:
        print("[MISS] detect_barrier 返回空")

    # ---- 候选块体检（2026-11-20 16:27 用户要求"先看颜色"）----
    # 宽口径 H90~130 / S>=40 / area>=80，把画面里所有偏蓝的东西连颜色一起报出来，
    # 肉眼判断"哪块是挡板、它的 H/S/V 到底多少"，再决定门限，不靠猜。
    H_, W_ = img.shape[:2]
    cand = cv2.inRange(hsv, np.array([90, 40, 40]), np.array([130, 255, 255]))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    cnts, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rows = []
    for c in cnts:
        ar = cv2.contourArea(c)
        if ar < 80:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        roi = hsv[y:y + bh, x:x + bw].reshape(-1, 3)
        bgr = img[y:y + bh, x:x + bw].reshape(-1, 3)
        sel = roi[roi[:, 1] >= 40]
        if len(sel) == 0:
            continue
        rows.append((ar, (x, y, bw, bh),
                     float(np.median(sel[:, 0])), float(np.median(sel[:, 1])),
                     float(np.median(sel[:, 2])),
                     float(np.median(bgr[:, 0])), float(np.median(bgr[:, 1])),
                     float(np.median(bgr[:, 2]))))
    rows.sort(key=lambda r: -r[0])
    print(f"候选蓝块（H90-130 S>=40 area>=80，共 {len(rows)} 块，列前 8）：")
    for ar, b, hh_, ss_, vv_, bb_, gg_, rr_ in rows[:8]:
        print(f"   area={ar:6.0f} bbox={b} cx={(b[0]+b[2]/2)/W_:.2f} cy={(b[1]+b[3]/2)/H_:.2f}"
              f" | H={hh_:.0f} S={ss_:.0f} V={vv_:.0f} | BGR {bb_:.0f},{gg_:.0f},{rr_:.0f}")

    os.makedirs(a.out, exist_ok=True)
    vis = img.copy()
    for d in dets:
        x0 = int((d.cx - d.w / 2) * img.shape[1])
        x1 = int((d.cx + d.w / 2) * img.shape[1])
        y0 = int((d.cy - d.h / 2) * img.shape[0])
        y1 = int((d.cy + d.h / 2) * img.shape[0])
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
    cv2.imwrite(os.path.join(a.out, "barrier_frame.jpg"), img)
    cv2.imwrite(os.path.join(a.out, "barrier_mask_loose.jpg"), loose)
    cv2.imwrite(os.path.join(a.out, "barrier_mask_strict.jpg"), strict)
    cv2.imwrite(os.path.join(a.out, "barrier_box.jpg"), vis)
    print(f"已存: {a.out}/barrier_frame.jpg / barrier_mask_loose.jpg / barrier_mask_strict.jpg / barrier_box.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
