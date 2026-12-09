"""回放 `TrackDetector`（10-29 那套 follow_line 用的检测器）。

用来对比不同时期 `vision/track.py` 在同一段录像上的表现。

    python tools/replay_track.py --root <工程根> --video <mp4> [--sec 30] [--stride 1] [--flip-sign]

--flip-sign：旧版 error_px = cx - w/2（与当前约定相反），统计时先取反再比较。
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np


def _lane_view(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if w >= 600 and abs(w / 2.0 - h * 4.0 / 3.0) <= 4:      # 320x240 左右拼图
        return frame[:, : w // 2]
    return frame


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="要被导入的工程根（含 vision/track.py）")
    ap.add_argument("--video", required=True)
    ap.add_argument("--sec", type=float, default=30.0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--hw", type=float, default=115.0)
    ap.add_argument("--flip-sign", action="store_true")
    ap.add_argument("--save", default="", help="存几张 可视化+掩码 拼图")
    a = ap.parse_args()

    sys.path.insert(0, a.root)
    from vision.track import TrackDetector  # noqa: E402
    import vision.track as tm  # noqa: E402
    print("   模块:", tm.__file__)

    # 不同时期的 TrackDetector 参数名不同（lane_half_width_px / half_width_px）
    try:
        det = TrackDetector(320, 240, lane_half_width_px=a.hw)
    except TypeError:
        det = TrackDetector(320, 240, half_width_px=a.hw)

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    limit = int(a.sec * fps)
    errs, widths, jumps = [], [], []
    valid = 0
    n = 0
    last = None
    i = 0
    while i < limit:
        ok, frame = cap.read()
        if not ok:
            break
        if i % a.stride == 0:
            view = _lane_view(frame)
            small = cv2.resize(view, (320, 240), interpolation=cv2.INTER_AREA)
            info = det.detect(small)
            n += 1
            if a.save and n in (5, 15, 25, 35):
                vis = small.copy()
                if info.left_px > 0:
                    cv2.line(vis, (int(info.left_px), 239), (int(info.left_px), 150), (0, 255, 255), 1)
                if info.right_px > 0:
                    cv2.line(vis, (int(info.right_px), 239), (int(info.right_px), 150), (0, 165, 255), 1)
                if info.valid:
                    cv2.line(vis, (int(info.center_px), 239), (int(info.center_px), 150), (0, 0, 255), 2)
                try:
                    mk = det._mask(small)
                    mk = cv2.cvtColor(mk, cv2.COLOR_GRAY2BGR)
                except Exception:
                    mk = np.zeros_like(small)
                tile = np.vstack((vis, cv2.resize(mk, (320, 240))))
                cv2.putText(tile, "n=%d err=%+.0f valid=%d" % (n, info.error_px, info.valid),
                            (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                os.makedirs(a.save, exist_ok=True)
                cv2.imwrite(os.path.join(a.save, "t%03d.jpg" % n), tile)
            if info.valid:
                valid += 1
                e = float(info.error_px) * (-1.0 if a.flip_sign else 1.0)
                errs.append(e)
                w = float(getattr(info, "width_px", 0.0) or 0.0)
                if w > 0:
                    widths.append(w)
                if last is not None:
                    jumps.append(abs(e - last))
                last = e
            else:
                last = None
        i += 1
    cap.release()

    print("\n== TrackDetector @ %s" % os.path.basename(a.video))
    print("   采样 %d 帧  有效率 %5.1f%%" % (n, valid * 100.0 / max(1, n)))
    if errs:
        print("   err 中位 %+6.1f  std %5.1f  范围 %+.0f~%+.0f  跳变中位 %.1f  跨度中位 %s"
              % (float(np.median(errs)), float(np.std(errs)), min(errs), max(errs),
                 float(np.median(jumps)) if jumps else -1.0,
                 "%.0f" % float(np.median(widths)) if widths else "-"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
