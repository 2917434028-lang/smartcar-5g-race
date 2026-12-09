"""在 5G115 那套（单引擎）代码上跑同一段录像，用来和当前四引擎版本做 A/B。

用法：
    python tools/replay_5g115.py <video> [--sec 30] [--stride 1] [--hw 115]

⚠ 该脚本会把 `OLD_ROOT` 指向的旧版工程插到 sys.path 最前面，因此**只在这个进程里**
用的是旧版模块；不影响当前工程任何文件。
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import cv2
import numpy as np
import yaml

OLD_ROOT = r"C:\Users\29174\Desktop\5G1027"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--sec", type=float, default=30.0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--hw", type=float, default=None)
    ap.add_argument("--root", default=OLD_ROOT, help="工程根（默认 5G1027）")
    a = ap.parse_args()

    root = a.root
    sys.path.insert(0, root)
    from vision.pipeline import VisionPipeline  # noqa: E402  10-27 版（行扫描）

    with open(os.path.join(root, "config.yaml"), encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = dict(raw.get("camera") or {})
    cfg.update(raw.get("vision") or {})
    hw = a.hw if a.hw is not None else float((raw.get("control") or {}).get("lane_half_width_px", 115))
    cfg["lane_half_width_px"] = hw
    cfg["debug"] = False
    cfg.setdefault("width", 320)
    cfg.setdefault("height", 240)
    cfg["signal"] = raw.get("signal") or {}

    pipe = VisionPipeline(cfg)

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    limit = int(a.sec * fps)
    engines = Counter()
    errs, spans, per = [], [], {}
    i = 0
    while i < limit:
        ok, frame = cap.read()
        if not ok:
            break
        if i % a.stride == 0:
            h, w = frame.shape[:2]
            view = (frame[:, : w // 2]
                    if w >= 600 and abs(w / 2.0 - h * 4.0 / 3.0) <= 4 else frame)
            p = pipe.process(view)
            eng = getattr(pipe, "last_engine", "ROWSCAN")
            base = str(eng).split("+")[0] or "NONE"
            engines[base] += 1
            rec = per.setdefault(base, [0, 0, []])
            rec[0] += 1
            if p.lane.valid:
                rec[1] += 1
                rec[2].append(float(p.lane.error_px))
                errs.append(float(p.lane.error_px))
                if p.lane.left_px > 0 and p.lane.right_px > 0:
                    spans.append(float(p.lane.right_px - p.lane.left_px))
        i += 1
    cap.release()

    n = sum(engines.values())
    print("\n== [5G1027 行扫描] %s" % os.path.basename(a.video))
    print("   画面 %dx%d  采样 %d 帧  hw=%.0f" % (view.shape[1], view.shape[0], n, hw))
    print("   有效率 %5.1f%%   引擎 %s" % (len(errs) * 100.0 / max(1, n), dict(engines.most_common())))
    if errs:
        print("   err 中位 %+6.1f  std %5.1f  范围 %+.0f~%+.0f  跨度中位 %s"
              % (float(np.median(errs)), float(np.std(errs)), min(errs), max(errs),
                 "%.0f" % float(np.median(spans)) if spans else "-"))
    for k, (cnt, vcnt, ev) in sorted(per.items(), key=lambda kv: -kv[1][0]):
        if ev:
            print("     %-16s %4d   %5.1f%%   %+7.1f   %5.1f"
                  % (k, cnt, vcnt * 100.0 / cnt, float(np.median(ev)), float(np.std(ev))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
