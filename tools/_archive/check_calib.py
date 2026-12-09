#!/usr/bin/env python3
"""检查相机标定是否可用，并直观看出畸变被拉直的效果。

    python3 tools/check_calib.py                          # 用相机取一帧
    python3 tools/check_calib.py --image snap.jpg
    python3 tools/check_calib.py --calib camera_calib.npz --out calib_dbg

输出：控制台打印内参/畸变/缩放后的内参 + 像素位移统计；
图片：左=原图，右=去畸变，叠加绿色网格，看直线是否被拉直。
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import yaml  # noqa: E402

from vision.undistort import Undistorter  # noqa: E402


def _grab_frame(cfg: dict):
    cam = cfg["camera"]
    cap = cv2.VideoCapture(str(cam["device"]), cv2.CAP_V4L2)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*str(cam.get("fourcc", "MJPG"))[:4]))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam.get("capture_width", 1280)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam.get("capture_height", 720)))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def _grid(img: np.ndarray, step: int = 40) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for x in range(0, w, step):
        cv2.line(out, (x, 0), (x, h - 1), (0, 255, 0), 1)
    for y in range(0, h, step):
        cv2.line(out, (0, y), (w - 1, y), (0, 255, 0), 1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="检查相机标定")
    ap.add_argument("-c", "--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--calib", default="", help="默认取 config 的 camera.calib_file")
    ap.add_argument("--image", default="", help="不给就用相机取一帧")
    ap.add_argument("--out", default="calib_dbg")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    calib = args.calib or str(cfg["camera"].get("calib_file", "camera_calib.npz"))
    ref_w = int(cfg["camera"].get("calib_width", 1280))
    ref_h = int(cfg["camera"].get("calib_height", 720))

    und = Undistorter(calib, ref_size=(ref_w, ref_h))
    if not und.enabled:
        print(f"标定不可用：{calib}（先跑 calib.py 生成 camera_calib.npz）", file=sys.stderr)
        return 2

    print("标定文件:", os.path.abspath(calib))
    print("内参 K (%.0f×%.0f):\n%s" % (ref_w, ref_h, np.array2string(und.K, precision=2)))
    print("畸变 dist:", np.array2string(und.dist, precision=4))
    pw, ph = int(cfg["camera"]["width"]), int(cfg["camera"]["height"])
    Kp = und.scaled_k(pw, ph)
    print(f"\n缩放到处理分辨率 {pw}×{ph} 的内参:\n{np.array2string(Kp, precision=2)}")

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            img = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print("读不了这张图", file=sys.stderr)
            return 2
    else:
        img = _grab_frame(cfg)
        if img is None:
            print("相机取帧失败（检查 camera.device）", file=sys.stderr)
            return 2

    h, w = img.shape[:2]
    fixed = und.apply(img)
    print(f"输入 {w}×{h}")

    # 像素位移统计（map1 相对理想网格）
    map1, _ = und.maps_for(w, h)
    xs = np.tile(np.arange(w, dtype=np.int32), (h, 1))
    ys = np.tile(np.arange(h, dtype=np.int32).reshape(-1, 1), (1, w))
    dx = np.abs(map1[:, :, 0].astype(np.int32) - xs)
    dy = np.abs(map1[:, :, 1].astype(np.int32) - ys)
    print(f"去畸变像素位移: 平均 {dx.mean() + dy.mean():.1f}px，最大 {max(dx.max(), dy.max())}px")
    if max(dx.max(), dy.max()) > 0.25 * min(w, h):
        print("位移过大：标定分辨率可能填错（camera.calib_width/height 应与标定照片一致）")

    os.makedirs(args.out, exist_ok=True)
    combo = np.hstack([_grid(img), _grid(fixed)])
    name = os.path.join(args.out, "compare.jpg")
    cv2.imwrite(name, combo)
    print(f"\n对比图已保存: {name}（左=原始，右=去畸变）")
    print("确认直线被拉直后，把 config.yaml 的 camera.undistort 改成 true")
    return 0


if __name__ == "__main__":
    sys.exit(main())
