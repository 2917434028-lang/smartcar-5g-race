"""H65 相机角度校准（2026-11-19）。

云台被搬运碰过后，用它快速判断"相机还对着车道吗、偏了多少"。

车上的场景是**没有显示器**，所以全部走终端 + 存图：

    # 1) 车摆在跑道中央，检查当前角度
    python3 tools/calib_h65_angle.py --sec 8

    # 2) 调到满意后，把这套指标存成基准
    python3 tools/calib_h65_angle.py --save-ref

    # 3) 下次搬完车，先跟基准比一眼
    python3 tools/calib_h65_angle.py --compare

三个指标分别对应什么：

    err      中位 |err| 大  -> 偏航（左右转）不对，车道整体偏在画面一侧
    conf     低            -> 俯仰（上下）不对，ROI 里没盖住白线
    跨度     不在 180~230  -> 俯仰/距离不对，车道在画面里的宽度变了
    有效率   < 80%         -> 上述任一问题，或现场根本不在车道上

⚠ 必须停掉主程序再跑（相机会被占用）。
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vision import lane                      # noqa: E402
from vision.common import resize_for_processing  # noqa: E402

REF_DIR = os.path.join(ROOT, "logs", "calib")
REF_JSON = os.path.join(REF_DIR, "h65_ref.json")

# H65 水平视场约 70°（1080p 广角），处理宽度 320px。仅用于把 px 误差
# 换算成"云台大约要转多少度"，实际以画面为准，不必苛求精度。
DEG_PER_PX = 70.0 / 320.0

OK = {
    "err": 10.0,       # |err| 中位  <= 10px
    "conf": 0.45,      # conf 中位  >= 0.45
    "span_lo": 180.0,  # 跨度中位   >= 180px（H65 + crop 0.75 实测 190~220）
    "span_hi": 235.0,  # 跨度中位   <= 235px
    "valid": 80.0,     # 有效率     >= 80%
}


def _open_camera(dev: str, cw: int, ch: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        # 允许传 "0" 这类索引
        cap = cv2.VideoCapture(int(dev) if str(dev).isdigit() else dev)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cw)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ch)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _measure(dev, cw, ch, crop_ratio, half_w, sec, show_every=0.5):
    cap = _open_camera(dev, cw, ch)
    if not cap.isOpened():
        print("[ERR] 打不开相机 %s（主程序还在跑？先停掉）" % dev, file=sys.stderr)
        return None

    t0 = time.monotonic()
    last_print = 0.0
    errs, confs, spans = [], [], []
    frames = 0
    best = None          # (conf, 原图) 存一张最好的当参考图
    print("采集中…（Ctrl+C 提前结束）")
    print("%6s %8s %7s %7s %7s" % ("t", "err", "conf", "跨度", "丢线"))
    try:
        while True:
            now = time.monotonic()
            if now - t0 > sec:
                break
            ok, frame = cap.read()
            if not ok:
                continue
            frames += 1
            # 与车上完全同口径：先按 lane_crop_ratio 裁，再缩到 320x240
            h = frame.shape[0]
            if 0.0 < crop_ratio < 1.0:
                frame = frame[: int(h * crop_ratio), :]
            img = resize_for_processing(frame, 320, 240)
            li = lane.detect_lane(img, half_w)
            confs.append(float(li.confidence))
            if li.valid:
                errs.append(float(li.error_px))
                if li.left_px > 0 and li.right_px > 0:
                    spans.append(float(li.right_px - li.left_px))
            if best is None or li.confidence > best[0]:
                best = (float(li.confidence), img.copy())
            if now - last_print >= show_every:
                last_print = now
                print("%6.1f %8s %7.2f %7s %7d" % (
                    now - t0,
                    ("%+.1f" % li.error_px) if li.valid else "  --",
                    li.confidence,
                    ("%.0f" % (li.right_px - li.left_px))
                    if (li.valid and li.left_px > 0 and li.right_px > 0) else "--",
                    frames - len(errs)))
    except KeyboardInterrupt:
        print("\n提前结束")
    finally:
        cap.release()

    if frames == 0:
        print("[ERR] 一帧都没读到")
        return None

    res = {
        "frames": frames,
        "sec": round(time.monotonic() - t0, 1),
        "valid": 100.0 * len(errs) / frames,
        "err_med": st.median(errs) if errs else 0.0,
        "err_std": float(np.std(errs)) if errs else 0.0,
        "conf_med": st.median(confs) if confs else 0.0,
        "span_med": st.median(spans) if spans else 0.0,
        "span_min": min(spans) if spans else 0.0,
        "span_max": max(spans) if spans else 0.0,
        "crop": crop_ratio,
        "half_w": half_w,
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if best is not None:
        os.makedirs(REF_DIR, exist_ok=True)
        p = os.path.join(REF_DIR, "last_view.jpg")
        cv2.imwrite(p, best[1])
        res["shot"] = p
    return res


def _verdict(r):
    """把指标翻成人话：哪个轴不对、往哪边转。"""
    bad = []
    if r["valid"] < OK["valid"]:
        bad.append("有效率 %.0f%% < %.0f%%：画面里基本没车道线，先确认车在车道上" %
                   (r["valid"], OK["valid"]))
    if abs(r["err_med"]) > OK["err"]:
        side = "右" if r["err_med"] > 0 else "左"
        deg = abs(r["err_med"]) * DEG_PER_PX
        # err>0 = 车道中心偏左 = 相机往右看了 -> 云台要往回（左）转
        fix = "左" if r["err_med"] > 0 else "右"
        bad.append("偏航偏了 %+.1fpx（车看起来偏%s）：云台往%s转约 %.1f°" %
                   (r["err_med"], "左" if side == "右" else "右", fix, deg))
    if r["conf_med"] < OK["conf"]:
        bad.append("conf %.2f < %.2f：ROI 里白线太少，俯仰角不对（太高/太低）" %
                   (r["conf_med"], OK["conf"]))
    if r["span_med"] and not (OK["span_lo"] <= r["span_med"] <= OK["span_hi"]):
        bad.append("跨度 %.0f 不在 %.0f~%.0f：俯仰角或安装距离变了" %
                   (r["span_med"], OK["span_lo"], OK["span_hi"]))
    return bad


def _show(r):
    print()
    print("采样 %d 帧 / %.1fs   有效率 %.0f%%" % (r["frames"], r["sec"], r["valid"]))
    print("─" * 58)
    print("err    中位 %+7.1f   std %5.1f     (合格 |err| <= %.0f)" %
          (r["err_med"], r["err_std"], OK["err"]))
    print("conf   中位 %7.2f                   (合格 >= %.2f)" %
          (r["conf_med"], OK["conf"]))
    print("跨度   中位 %7.0f   范围 %.0f~%.0f  (合格 %.0f~%.0f)" %
          (r["span_med"], r["span_min"], r["span_max"], OK["span_lo"], OK["span_hi"]))
    if r.get("shot"):
        print("参考图 %s" % r["shot"])
    print("─" * 58)
    bad = _verdict(r)
    if not bad:
        print("结论：角度合格 ✅")
    else:
        print("结论：需要调整")
        for b in bad:
            print("  · " + b)


def main(argv=None):
    ap = argparse.ArgumentParser(description="H65 相机角度校准")
    ap.add_argument("--sec", type=float, default=8.0, help="采样多少秒")
    ap.add_argument("--device", default=None, help="默认读 config.yaml 的 camera.device")
    ap.add_argument("--crop", type=float, default=None, help="覆盖 lane_crop_ratio")
    ap.add_argument("--half-width", type=float, default=None, help="覆盖 lane_half_width_px")
    ap.add_argument("--save-ref", action="store_true", help="把这套指标存成基准")
    ap.add_argument("--compare", action="store_true", help="先跟基准比，再给结论")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
    cam = cfg.get("camera", {}) or {}
    dev = args.device or cam.get("device", "0")
    cw = int(cam.get("capture_width", 1280))
    ch = int(cam.get("capture_height", 720))
    crop = float(args.crop if args.crop is not None else cam.get("lane_crop_ratio", 1.0))
    half_w = float(args.half_width if args.half_width is not None
                   else cfg.get("control", {}).get("lane_half_width_px", 96.0))

    print("相机 %s  %dx%d  crop=%.2f  half_w=%.0f" % (dev, cw, ch, crop, half_w))

    # --compare：先算一遍，再和基准对
    ref = None
    if args.compare and os.path.exists(REF_JSON):
        try:
            ref = json.load(open(REF_JSON, encoding="utf-8"))
        except Exception:
            ref = None
    if args.compare and ref is None:
        print("[WARN] 没有基准（先跑一次 --save-ref）")

    r = _measure(dev, cw, ch, crop, half_w, args.sec)
    if r is None:
        return 2
    _show(r)

    if ref is not None:
        print()
        print("── 与基准对比 ──")
        d_err = r["err_med"] - ref.get("err_med", 0.0)
        d_conf = r["conf_med"] - ref.get("conf_med", 0.0)
        d_span = r["span_med"] - ref.get("span_med", 0.0)
        print("基准(%s): err %+.1f  conf %.2f  跨度 %.0f" %
              (ref.get("ts", "?"), ref.get("err_med", 0), ref.get("conf_med", 0),
               ref.get("span_med", 0)))
        print("现在      : err %+.1f  conf %.2f  跨度 %.0f" %
              (r["err_med"], r["conf_med"], r["span_med"]))
        print("差值      : Δerr %+.1fpx  Δconf %+.2f  Δ跨度 %+.0f" % (d_err, d_conf, d_span))
        if abs(d_err) >= 8.0:
            fix = "左" if d_err > 0 else "右"
            print("→ 偏航相对基准变了 %.1fpx，云台往%s转约 %.1f°" %
                  (abs(d_err), fix, abs(d_err) * DEG_PER_PX))
        else:
            print("→ 偏航与基准一致（|Δerr| < 8px）")

    if args.save_ref:
        os.makedirs(REF_DIR, exist_ok=True)
        if r.get("shot"):
            import shutil
            shutil.copyfile(r["shot"], os.path.join(REF_DIR, "h65_ref.jpg"))
        json.dump(r, open(REF_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("\n已存基准: %s" % REF_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
