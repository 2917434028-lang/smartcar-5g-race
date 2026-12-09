"""把录像喂进 VisionPipeline：既出掩码图，也出验收数字。"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from config import load_config
from vision.pipeline import VisionPipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="视频路径（相对 ~/5G 或绝对路径）")
    ap.add_argument("--debug", action="store_true", help="存 画面+线掩码 拼图")
    ap.add_argument("--every", type=int, default=30, help="每多少帧存一张（默认 30）")
    args = ap.parse_args()

    # 用真 config：分辨率、vision 参数、距离标定、检测器开关全都和实车一致
    cfg = load_config("config.yaml")
    cam = dict(cfg["camera"])
    cam.update(cfg.get("vision", {}) or {})
    cam["lane_half_width_px"] = cfg["control"].get("lane_half_width_px", 96.0)
    cam["debug"] = False                      # 拼图由本脚本按帧号存，不用 pipeline 的时钟节流
    pipe = VisionPipeline(cam)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit("打不开视频: %s （车上是 ~/5G 下的相对路径，先确认文件在）" % args.video)

    out_dir = ""
    if args.debug:
        out_dir = os.path.join("logs", "debug", "feed_" + time.strftime("%H%M%S"))
        os.makedirs(out_dir, exist_ok=True)
        print("掩码拼图目录:", os.path.abspath(out_dir))

    vals, errs, diffs, ms = [], [], [], []
    det_kinds = set()
    prev = None
    n = 0
    saved = 0
    t0 = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        n += 1
        p = pipe.process(frame, time.time())
        vals.append(bool(p.lane.valid))
        errs.append(abs(p.lane.error_px))
        if prev is not None:
            diffs.append(abs(p.lane.error_px - prev))
        prev = p.lane.error_px
        ms.append(pipe.last_total_ms)
        det_kinds.update(p.detections.keys())

        if args.debug and n % max(1, args.every) == 0:
            disp = cv2.resize(frame, (pipe.width, pipe.height))
            cv2.putText(disp, ("err:%.0f" % p.lane.error_px) if p.lane.valid else "LANE LOST",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0) if p.lane.valid else (0, 0, 255), 2)
            mask = pipe.track.last_mask
            if mask is None:
                mask = np.zeros((pipe.height, pipe.width), dtype=np.uint8)
            combo = np.vstack([disp, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
            cv2.imwrite(os.path.join(out_dir, "f%05d_valid%d.jpg" % (n, int(p.lane.valid))), combo)
            saved += 1

        if n % 300 == 0:
            print("处理帧 %d | 巡线: %s" % (n, ("err:%.0f" % p.lane.error_px) if p.lane.valid else "LOST"))
    cap.release()

    if n == 0:
        raise SystemExit("一帧都没读到，检查视频文件是否损坏")
    print("-" * 60)
    print("帧数 %d | 耗时 %.1fs | valid 全片 %.1f%% / 校准后 %.1f%%"
          % (n, time.time() - t0, 100 * np.mean(vals), 100 * np.mean(vals[30:])))
    print("|err| 中位 %.1f / p95 %.1f / max %.1f | 帧间抖动 p95 %.1f"
          % (np.median(errs), np.percentile(errs, 95), max(errs), np.percentile(diffs, 95) if diffs else 0))
    print("单帧耗时 中位 %.1fms / p95 %.1fms | 检出类别: %s"
          % (np.median(ms), np.percentile(ms, 95), sorted(det_kinds) or "无"))
    print("校准完成: %s | base_offset: %.1f" % (pipe.track.calibrated, pipe.track.base_offset))
    if args.debug:
        print("已存拼图 %d 张 -> %s" % (saved, os.path.abspath(out_dir)))
    ok = np.mean(vals[30:]) >= 0.95 and np.percentile(ms, 95) < 20.0
    print(">>> %s" % ("验收通过：可以上车" if ok else "验收未过：别上车，先把 valid/耗时 查清楚"))


if __name__ == "__main__":
    main()
