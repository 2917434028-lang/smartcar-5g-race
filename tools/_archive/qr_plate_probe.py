#!/usr/bin/env python3
"""停车区尽头"白牌"现场探针（只读，2026-11-30 15:30）。

背景：停车区黄胶带在近处是视觉盲区（车头挡住 + lane_crop_ratio 0.75 裁掉底部），
`park_tape` 的 cy 永远到不了门限。停车区尽头立着一块白色二维码牌，它在
2~6m 处稳定可见，所以想用它当"距尽头还有多远"的尺子。

做法（不用 QR 解码，只找"白亮竖条"）：
  1) ROI = 画面上半中央带（y 2%~45%, x 30%~78%）—— 牌子立在地平线附近；
  2) 在 ROI 里用 Sobel-X 找左右竖边、Sobel-Y 找上下横边，取强峰；
  3) 两两组合成候选框，筛 高/宽 1.3~4.5、宽 8~60px、高 20~120px、
     框内低饱和高亮占比 >= 0.55；
  4) 打分取最高。

输出的 **h（框高像素）就是距离尺**：h 越大车越近。
把车分别停在距牌子 2.5m / 2.0m / 1.5m 各跑一次，记 h，就能反推阈值。

用法：
    python3 tools/qr_plate_probe.py                 # 12 帧
    python3 tools/qr_plate_probe.py --frames 20
    python3 tools/qr_plate_probe.py --save /tmp     # 存标注图 qr_plate.jpg
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def detect_plate(img: np.ndarray):
    """返回 (x, y, w, h, fill) 或 None。坐标基于传入图（320x240）。"""
    h, w = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    y0, y1 = int(h * 0.02), int(h * 0.45)
    x0, x1 = int(w * 0.30), int(w * 0.78)
    roi = g[y0:y1, x0:x1]
    roih = hsv[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    gx = np.abs(cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3))
    col = gx.mean(axis=0)
    row = gy.mean(axis=1)

    def top_peaks(p, k=6, d=6, ratio=1.3):
        cand = []
        for i in range(1, len(p) - 1):
            if p[i] >= p[i - 1] and p[i] >= p[i + 1] and p[i] > p.mean() * ratio:
                if all(abs(i - j) >= d for j, _ in cand):
                    cand.append((i, float(p[i])))
        cand.sort(key=lambda t: -t[1])
        return sorted(cand[:k])

    pxs = top_peaks(col)
    pys = top_peaks(row)
    if len(pxs) < 2 or len(pys) < 2:
        return None

    best = None
    for i in range(len(pxs)):
        for j in range(i + 1, len(pxs)):
            bw = pxs[j][0] - pxs[i][0]
            if not (8 <= bw <= 60):
                continue
            for a in range(len(pys)):
                for b in range(a + 1, len(pys)):
                    bh = pys[b][0] - pys[a][0]
                    if not (20 <= bh <= 120):
                        continue
                    ar = bh / float(bw)
                    if not (1.3 <= ar <= 4.5):
                        continue
                    px1 = pxs[i][0] + x0
                    px2 = pxs[j][0] + x0
                    py1 = pys[a][0] + y0
                    py2 = pys[b][0] + y0
                    sub = hsv[py1:py2, px1:px2]
                    if sub.size == 0:
                        continue
                    frac = float(((sub[:, :, 1] < 60) & (sub[:, :, 2] > 130)).mean())
                    if frac < 0.80:
                        continue
                    # 白像素数量为主（整块牌子），梯度强度只作微调
                    score = frac * bw * bh + 0.05 * (pxs[i][1] + pxs[j][1])
                    score = float(score)
                    if best is None or score > best[0]:
                        best = (score, px1, py1, px2 - px1, py2 - py1, frac)
    if best is None:
        return None
    return best[1:]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="停车区尽头白牌探针（只读）")
    ap.add_argument("-c", "--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--save", default="/tmp")
    ap.add_argument("--device", default="")
    args = ap.parse_args(argv)

    try:
        cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    except Exception as exc:                     # noqa: BLE001
        print(f"读配置失败: {exc}", file=sys.stderr)
        return 2
    cam = cfg.get("camera", {}) or {}
    crop = float(cam.get("lane_crop_ratio", 1.0) or 1.0)
    dev = args.device or str(cam.get("device", ""))
    print(f"主相机: {dev}  裁剪 {crop:.2f}")
    print("判据: ROI y2%~45% x30%~78% | 高/宽 1.3~4.5 | 宽 8~60px 高 20~120px | 框内白亮>=0.80")

    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        print("打不开相机", file=sys.stderr)
        return 2
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    for _ in range(12):
        cap.read()

    hit = 0
    saved = False
    hs = []
    for i in range(max(1, args.frames)):
        ok, frame = cap.read()
        if not ok or frame is None:
            print(f"f{i:02d} 读帧失败")
            continue
        cut = max(2, int(frame.shape[0] * crop)) if crop < 0.999 else frame.shape[0]
        img = cv2.resize(frame[:cut, :], (320, 240), interpolation=cv2.INTER_AREA)
        r = detect_plate(img)
        if r is None:
            print(f"f{i:02d} 未检出")
            continue
        hit += 1
        x, y, bw, bh, frac = r
        hs.append(bh)
        print(f"f{i:02d} x={x:3d} y={y:3d} w={bw:2d} h={bh:3d} "
              f"cx={(x + bw / 2) / 320:.3f} cy_bot={(y + bh) / 240:.3f} 白占比={frac:.2f}")
        if not saved:
            ann = cv2.resize(img, (640, 480), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(ann, (x * 2, y * 2), ((x + bw) * 2, (y + bh) * 2), (0, 0, 255), 2)
            cv2.putText(ann, f"h={bh}", (x * 2, max(12, y * 2 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            p = os.path.join(args.save, "qr_plate.jpg")
            cv2.imwrite(p, ann)
            print(f"标注图: {p}")
            saved = True

    cap.release()
    print("-" * 60)
    print(f"检出 {hit}/{args.frames}")
    if hs:
        print(f"框高 h: 中位 {sorted(hs)[len(hs) // 2]}  范围 {min(hs)}~{max(hs)}   "
              f"（h 越大车离牌子越近）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
