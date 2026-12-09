#!/usr/bin/env python3
"""现场锥桶标定：把车对着锥桶停好，实时读出"框高 px -> 距离 m"。

用法（车上）：
    python3 tools/cone_calibrate.py            # 默认 3 秒采样
    python3 tools/cone_calibrate.py -s 6       # 采样 6 秒
    python3 tools/cone_calibrate.py --set 1.0  # 按"现在这个距离是多少米"反算标定常数

为什么需要它：
    这台车配的距离模型（cy→m）是错的，所有距离判断都改用"锥桶框高"换算：
        d = cone_h_cal_m_px / 框高px
    现场标尺（2026-11-18 统一）1m = 24px。换锥桶/换机位/换相机高度后必须重标，
    否则"2m 触发"实际可能是 0.8m 或 3m。

读法：
    - 把锥桶摆到 1.00m（卷尺量车头到锥底），跑一次，看"中位框高"是不是 24px；
    - 不是就用 --set 1.0 让它算出新的 cone_h_cal_m_px，写回 config.yaml。
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision.cone import detect_cones  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(add_help=True, description="锥桶框高 <-> 距离标定")
    ap.add_argument("-s", "--seconds", type=float, default=3.0, help="采样时长（秒）")
    ap.add_argument("-c", "--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--set", type=float, default=None,
                    help="按当前实际距离标定（米），例如 --set 1.0")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    dev = cfg.get("camera", {}).get("device", 0)
    # 主巡线必须是 XWF 相机（H65 是红绿灯那台，分辨率/视角都不同，标定会错）
    if "XWF" not in str(dev):
        import glob
        # 2026-12-05：XWF 有 video-index0/1 两个 by-id 链接，只有 index0 是视频流。
        # 之前 cands[0] 会随机拿到 index1 -> "Could not read from resource"。
        cands = (sorted(glob.glob("/dev/v4l/by-id/*XWF*video-index0"))
                 or sorted(glob.glob("/dev/v4l/by-id/*XWF*")))
        if cands:
            print(f"⚠ 配置里的相机不是 XWF：{dev} -> 改用 {cands[0]}")
            dev = cands[0]
        else:
            print(f"⚠ 配置里的相机不是 XWF 且没找到 XWF 设备：{dev}")
    cal = float(cfg.get("mission", {}).get("cone_h_cal_m_px", 24.0))
    trig_h = float(cfg.get("mission", {}).get("cone_trigger_h", 0.05)) * 240.0

    cap = cv2.VideoCapture(dev)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    for _ in range(15):          # 丢掉自动曝光收敛前的帧
        cap.read()

    print(f"相机 {dev} | 当前标定 {cal:.1f}px/m | 触发高 {trig_h:.0f}px")
    print("把锥桶摆到已知距离，下面每行是一帧：")
    hs, cxs = [], []
    import time
    t0 = time.time()
    n = 0
    while time.time() - t0 < args.seconds:
        ok, fr = cap.read()
        if not ok:
            break
        n += 1
        img = cv2.resize(fr, (320, 240))
        dets = detect_cones(img)
        if not dets:
            continue
        d = max(dets, key=lambda x: float(x.h))     # 最近的
        h_px = float(d.h) * 240.0
        hs.append(h_px)
        cxs.append(float(d.cx))
        dist = cal / max(1.0, h_px)
        print(f"  框高 {h_px:5.1f}px  ->  {dist:4.2f}m   cx={d.cx:.2f} cy={d.cy:.2f} "
              f"conf={d.confidence:.2f}", end="\r")
    cap.release()
    print()

    if not hs:
        print("没检出锥桶：检查颜色（蓝）、光照、是否被遮挡；或把车再靠近一点。")
        return 2

    hs.sort()
    med = hs[len(hs) // 2]
    print(f"样本 {len(hs)}/{n} 帧 | 中位框高 {med:.1f}px | "
          f"按当前标定 = {cal / max(1.0, med):.2f}m | 触发高 {trig_h:.0f}px "
          f"= {cal / max(1.0, trig_h):.2f}m 处触发")

    if args.set is not None and args.set > 0:
        new_cal = med * args.set
        print(f"--set {args.set}m：建议 cone_h_cal_m_px = {new_cal:.1f}（当前 {cal:.1f}）")
        print(f"  改法：config.yaml -> mission: cone_h_cal_m_px: {new_cal:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
