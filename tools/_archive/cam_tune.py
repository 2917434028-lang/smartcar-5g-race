#!/usr/bin/env python3
"""相机补光调参：改曝光/增益，直接看亮度和锥桶检出（不放车）。

用法（车上，先 Ctrl+C 停掉 main.py，相机是独占的）：
    python3 tools/cam_tune.py                       # 用 config 里的值，只测一次
    python3 tools/cam_tune.py --exposure 600 --gain 30
    python3 tools/cam_tune.py --auto                # 恢复自动曝光（对比用）

输出：平均亮度 V、过曝/过暗像素比例、锥桶检出（框高/置信度），并存一张对比图。
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import yaml  # noqa: E402

from vision.cone import detect_cones  # noqa: E402


def resolve_device(cfg) -> str:
    dev = str(cfg.get("camera", {}).get("device", 0))
    if "XWF" not in dev:                      # 主巡线必须是 XWF（H65 是红绿灯那台）
        cands = glob.glob("/dev/v4l/by-id/*XWF*")
        if cands:
            print(f"⚠ 配置的相机不是 XWF（{dev}），改用 {cands[0]}")
            dev = cands[0]
    return dev


def set_ctrl(dev: str, **kv) -> None:
    order = ["auto_exposure", "exposure_time_absolute", "gain", "brightness"]
    parts = [f"{k}={kv[k]}" for k in order if k in kv]
    if not parts:
        return
    r = subprocess.run(["v4l2-ctl", "-d", dev, "--set-ctrl=" + ",".join(parts)],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    print("设置:", ",".join(parts),
          "->", "ok" if r.returncode == 0 else (r.stdout or b"").decode("utf-8", "ignore").strip()[:80])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(add_help=True, description="相机补光调参")
    ap.add_argument("--exposure", type=int, default=None, help="exposure_time_absolute（100us 单位，400=40ms）")
    ap.add_argument("--gain", type=int, default=None, help="0~63")
    ap.add_argument("--brightness", type=int, default=None, help="-128~127")
    ap.add_argument("--auto", action="store_true", help="恢复自动曝光（auto_exposure=3）")
    ap.add_argument("-c", "--config", default=os.path.join(ROOT, "config.yaml"))
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    dev = resolve_device(cfg)

    if args.auto:
        set_ctrl(dev, auto_exposure=3)
    else:
        cur = dict((cfg.get("camera", {}) or {}).get("v4l2_controls") or {})
        if args.exposure is not None:
            cur["exposure_time_absolute"] = args.exposure
        if args.gain is not None:
            cur["gain"] = args.gain
        if args.brightness is not None:
            cur["brightness"] = args.brightness
        cur.setdefault("auto_exposure", 1)
        set_ctrl(dev, **{k: v for k, v in cur.items()})

    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        print("相机打不开：main.py 还在跑？先 Ctrl+C 停掉它（相机独占）。")
        return 2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    for _ in range(20):          # 等自动/手动曝光稳定
        cap.read()

    vs, over, dark = [], 0, 0
    best = None
    for _ in range(12):
        ok, fr = cap.read()
        if not ok:
            break
        img = cv2.resize(fr, (320, 240))
        v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
        vs.append(float(v.mean()))
        over += float((v > 250).mean())
        dark += float((v < 40).mean())
        ds = detect_cones(img)
        if ds and (best is None or max(d.h for d in ds) > best[1]):
            d = max(ds, key=lambda x: x.h)
            best = (d, float(d.h) * 240.0, img.copy())
    cap.release()

    if not vs:
        print("没读到画面")
        return 2
    print(f"平均亮度 V = {np.mean(vs):.0f} | 过曝像素 {over / len(vs) * 100:.1f}% | "
          f"过暗像素 {dark / len(vs) * 100:.1f}%")
    if best is None:
        print("锥桶：未检出")
    else:
        d, h_px, img = best
        print(f"锥桶：框高 {h_px:.0f}px  cx={d.cx:.2f} cy={d.cy:.2f} conf={d.confidence:.2f}")
        cv2.imwrite(os.path.join(ROOT, "logs", "cam_tune.jpg"), img)
        print(f"存图 logs/cam_tune.jpg")

    print("\n参考：V<70 偏暗（锥桶检出会晚）；过低/过曝都别要。"
          "\n满意后把数值写进 config.yaml -> camera.v4l2_controls")
    return 0


if __name__ == "__main__":
    sys.exit(main())
