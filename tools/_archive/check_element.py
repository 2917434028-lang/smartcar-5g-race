#!/usr/bin/env python3
"""单项元素检测调试工具：人行横道 / 红绿灯 / 锥桶（不接电机、不跑状态机）。

目的：把某一个元素单独拿出来，看"能不能认出来、距离够不够、阈值该往哪调"。

用法：

    python3 tools/check_element.py --what crosswalk   # 人行横道
    python3 tools/check_element.py --what signal      # 红绿灯
    python3 tools/check_element.py --what cone        # 锥桶（含避让方向）
    python3 tools/check_element.py --what all         # 三个一起

    python3 tools/check_element.py --what cone --video test.jpg   # 离线看一张图

输出示例：

    [  3.2s] crosswalk  n=1  dist= 1.45m  w=0.62  conf=0.85  too far     (触发 <=1.20m)
            signal     RED     w=0.081  lamps=1  conf=0.89  TRIGGER       (触发 >=0.055)
            cone       n=2  red  dist= 1.42m  cx=0.30  conf=0.81  TRIGGER   | 锥桶偏左 -> 向右避让 +110px

现场怎么摆：

  * 人行横道：A4 白纸剪 5 条（约 8cm 宽），横贴地面、条间距 20~30cm，整组盖住车道。
  * 红绿灯：手机全屏显示实心红/绿圆（不要用文字），亮度最大，举到车前 1.5~2 m。
  * 锥桶：两个锥桶错开摆，间距 1.5 m 左右；先放一个在正前方，看 `dist` 何时进入触发距离。

判读要点：

  * `cx` 是锥桶的横向归一化位置（0=最左，1=最右）。
  * `bias` 是状态机会打的横向偏置：正=向右打舵。锥桶在左（cx<0.5）就往右绕。
  * `dist` 进入 `cone_trigger_m` 才触发绕行；低于 0.3 m 的会被丢掉（已驶过）。
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import yaml  # noqa: E402

from vision.barrier import detect_barrier  # noqa: E402
from vision.cone import detect_cones  # noqa: E402
from vision.crosswalk import detect_crosswalk, nearest  # noqa: E402
from vision.signal import detect_signal  # noqa: E402

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _imwrite(path: str, img: np.ndarray) -> bool:
    """中文路径也能写（cv2.imwrite 在 Windows 上会静默失败）。"""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    try:
        buf.tofile(path)
        return True
    except Exception:
        return False


def _box(img: np.ndarray, det, color, label: str = "") -> None:
    h, w = img.shape[:2]
    x1 = int((det.cx - det.w * 0.5) * w)
    x2 = int((det.cx + det.w * 0.5) * w)
    y1 = int((det.cy - det.h * 0.5) * h)
    y2 = int((det.cy + det.h * 0.5) * h)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
    if label:
        cv2.putText(img, label, (max(0, x1), max(10, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)


def _open_source(args, cfg):
    if args.video:
        if not os.path.exists(args.video):
            raise FileNotFoundError(args.video)
        return cv2.VideoCapture(args.video)
    cam = cfg["camera"]
    cap = cv2.VideoCapture(str(cam["device"]), cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*str(cam.get("fourcc", "MJPG"))[:4]))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam.get("capture_width", 1280)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam.get("capture_height", 720)))
    cap.set(cv2.CAP_PROP_FPS, int(cam.get("fps", 30)))
    return cap


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="人行横道 / 红绿灯 / 锥桶 单项检测调试")
    ap.add_argument("-c", "--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--what", default="all",
                    choices=["crosswalk", "signal", "cone", "barrier", "all"])
    ap.add_argument("--video", help="图片或视频；不给则用相机")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--save", default="", help="调试图目录（默认 logs/check_<what>_<时间>）")
    ap.add_argument("--relax", action="store_true",
                    help="临时放宽人行横道门槛（条纹 3->2、面积 25->12、跨度 0.35->0.20），用来判断是不是阈值太严")
    args = ap.parse_args(argv)

    if args.relax:
        import vision.crosswalk as cw
        cw.MIN_STRIPES = 2
        cw.MIN_BLOB_AREA = 12
        cw.MIN_SPAN_RATIO = 0.20
        cw.MAX_DISTANCE_M = 5.0
        print("已放宽人行横道门槛：条纹>=2 面积>=12 跨度>=0.20 距离<=5m")
        print("（真实判据仍以 config 为准，这里只用于定位问题）")

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    w_proc = int(cfg["camera"]["width"])
    h_proc = int(cfg["camera"]["height"])
    m = cfg.get("mission", {}) or {}

    # 这里不走 VisionPipeline，得自己装一次距离模型，否则显示的永远是内置默认表
    from vision.common import configure_distance

    if configure_distance(cfg.get("vision", {}) or {}):
        print("距离模型：已按 config 标定")
    else:
        print("距离模型：[警告] 未标定，用内置默认表，距离可能整体偏大/偏小")
        print("          标定: python3 tools/calibrate_distance.py --dist 1.0")

    # 与状态机一致的阈值，让"摆多远"有明确参照
    trig_cross = float(m.get("crosswalk_trigger_m", 1.20))
    trig_signal = float(m.get("signal_trigger_width", 0.055))
    trig_cone = float(m.get("cone_trigger_m", 1.70))
    avoid_px = float(m.get("cone_avoid_px", 110.0))
    sig_cfg = cfg.get("signal", {}) or {}

    do_cross = args.what in ("crosswalk", "all")
    do_signal = args.what in ("signal", "all")
    do_cone = args.what in ("cone", "all")
    do_barrier = args.what in ("barrier", "all")

    try:
        cap = _open_source(args, cfg)
    except FileNotFoundError as exc:
        print(f"文件不存在: {exc}", file=sys.stderr)
        return 2
    if cap is None or not cap.isOpened():
        print("打不开视频源（检查 camera.device 或文件路径）", file=sys.stderr)
        return 2

    save_dir = args.save or os.path.join(
        ROOT, "logs", f"check_{args.what}_" + time.strftime("%Y%m%d_%H%M%S")
    )
    os.makedirs(save_dir, exist_ok=True)

    print(f"检测项: {args.what}   处理分辨率: {w_proc}x{h_proc}")
    if do_cross:
        print(f"  人行横道：距离 <= {trig_cross:.2f} m 触发")
    if do_signal:
        print(f"  红绿灯  ：灯宽 >= {trig_signal:.3f} 触发")
    if do_cone:
        print(f"  锥桶    ：距离 <= {trig_cone:.2f} m 触发，避让偏置 {avoid_px:.0f} px")
    if do_barrier:
        print("  蓝色挡板：任意一帧检出即视为“看到挡板”（面积>=2%、中心在画面下半、凸实度>=0.72）")
    print(f"调试图目录: {save_dir}")
    print("-" * 78)

    is_image = bool(args.video) and os.path.splitext(args.video)[1].lower() in IMAGE_EXTS
    cached = None
    t0 = time.monotonic()
    last_print = 0.0
    last_save = 0.0
    frames = 0
    hit = {"crosswalk": 0, "signal": 0, "cone": 0, "barrier": 0}

    try:
        while time.monotonic() - t0 < args.seconds:
            if is_image and cached is not None:
                ok, frame = True, cached
                time.sleep(0.03)
            else:
                ok, frame = cap.read()
                if is_image and ok and frame is not None:
                    cached = frame
            if not ok or frame is None:
                if args.video:
                    break
                time.sleep(0.05)
                continue

            frames += 1
            now = time.monotonic()
            small = cv2.resize(frame, (w_proc, h_proc), interpolation=cv2.INTER_AREA)
            vis = small.copy()
            lines = []

            # ---------------- 人行横道 ----------------
            if do_cross:
                dets = detect_crosswalk(small)
                near = nearest(dets)
                good = near is not None and 0 < near.distance_m <= trig_cross
                hit["crosswalk"] += int(good)
                for d in dets:
                    _box(vis, d, (0, 255, 0), f"cw {d.distance_m:.1f}m")
                y = int(0.50 * h_proc)
                cv2.line(vis, (0, y), (w_proc, y), (0, 200, 0), 1)
                if near is None:
                    lines.append("crosswalk  n=0  未检测到")
                else:
                    flag = "TRIGGER" if good else "too far"
                    lines.append(f"crosswalk  n={len(dets)}  dist={near.distance_m:5.2f}m  "
                                 f"w={near.w:.2f}  conf={near.confidence:.2f}  {flag}")

            # ---------------- 红绿灯 ----------------
            if do_signal:
                sig_dets, sig_state = detect_signal(small, sig_cfg)
                color = (getattr(sig_state, "state", "") or "unknown").lower()
                width = max((d.w for d in sig_dets), default=0.0)
                good = color in ("red", "green") and width >= trig_signal
                hit["signal"] += int(good)
                for d in sig_dets:
                    _box(vis, d, (0, 0, 255) if "red" in d.label else (0, 255, 0), d.label)
                for r in (0.10, 0.55):
                    yy = int(r * h_proc)
                    cv2.line(vis, (0, yy), (w_proc, yy), (128, 128, 128), 1)
                flag = "TRIGGER" if good else ("too small" if color in ("red", "green") else "")
                lines.append(f"signal     {color.upper():<7} w={width:.3f}  lamps={len(sig_dets)}  "
                             f"conf={(sig_dets[0].confidence if sig_dets else 0):.2f}  {flag}")

            # ---------------- 锥桶 ----------------
            if do_cone:
                cones = detect_cones(small)
                near_cone = min(cones, key=lambda d: d.distance_m) if cones else None
                good = near_cone is not None and 0 < near_cone.distance_m <= trig_cone
                hit["cone"] += int(good)
                for d in cones:
                    col = (0, 0, 255) if "red" in d.label else (255, 0, 0)
                    _box(vis, d, col, f"{d.label[5:]} {d.distance_m:.1f}m")
                if near_cone is None:
                    lines.append("cone       n=0  未检测到")
                else:
                    bias = math.copysign(avoid_px, 0.5 - near_cone.cx)
                    side = "向右避让" if bias > 0 else "向左避让"
                    why = "锥桶偏左" if near_cone.cx < 0.5 else "锥桶偏右"
                    flag = "TRIGGER" if good else "too far"
                    lines.append(f"cone       n={len(cones)}  {near_cone.label[5:]:<4} dist={near_cone.distance_m:5.2f}m  "
                                 f"cx={near_cone.cx:.2f}  conf={near_cone.confidence:.2f}  {flag}"
                                 f"   | {why} -> {side} {abs(bias):.0f}px")

            # ---------------- 蓝色挡板 ----------------
            if do_barrier:
                bars = detect_barrier(small)
                hit["barrier"] += int(bool(bars))
                for d in bars:
                    _box(vis, d, (255, 0, 0), f"barrier {d.area_ratio:.1%}")
                if bars:
                    b = bars[0]
                    lines.append(f"barrier    n={len(bars)}  area={b.area_ratio:5.1%}  cy={b.cy:.2f}  "
                                 f"w={b.w:.2f}  conf={b.confidence:.2f}  SEEN")
                else:
                    lines.append("barrier    n=0  未检测到（面积不够/贴底边/太不规则）")

            if now - last_print >= 0.2:
                last_print = now
                for i, line in enumerate(lines):
                    prefix = f"[{now - t0:5.1f}s] " if i == 0 else "            "
                    fps_txt = f"   fps={frames / max(1e-3, now - t0):4.1f}" if i == 0 else ""
                    print(f"{prefix}{line}{fps_txt}")

            if now - last_save >= 0.5:
                last_save = now
                cv2.putText(vis, f"{now - t0:5.1f}s", (w_proc - 52, 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
                _imwrite(os.path.join(save_dir, f"{frames:05d}.jpg"), vis)
    except KeyboardInterrupt:
        print("\n中断")
    finally:
        cap.release()

    print("-" * 78)
    print(f"共 {frames} 帧，调试图在 {save_dir}")
    names = {"crosswalk": "人行横道", "signal": "红绿灯  ", "cone": "锥桶    ", "barrier": "蓝色挡板"}
    for key in ("crosswalk", "signal", "cone", "barrier"):
        if not hit[key] and key not in (args.what, "all"):
            continue
        if key == "crosswalk" and not do_cross:
            continue
        if key == "signal" and not do_signal:
            continue
        if key == "cone" and not do_cone:
            continue
        if key == "barrier" and not do_barrier:
            continue
        ratio = hit[key] / max(1, frames)
        tip = ""
        if ratio < 0.5:
            tip = ("   —— 横道：白条加宽/缩短距离" if key == "crosswalk"
                   else "   —— 灯：调亮/放大圆" if key == "signal"
                   else "   —— 锥桶：靠近点或换更纯的红/蓝")
        print(f"  {names[key]}命中 {hit[key]:4d}/{frames}（{ratio:.0%}）{tip}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
