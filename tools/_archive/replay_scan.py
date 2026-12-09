"""离线回放扫描：用当前管线跑任意录像的前 N 秒，输出统计 + 掩码拼图。

只读，不改任何配置/代码。用途：回答"哪个引擎真的能用""哪段录像最接近可用"。

用法：
    python tools/replay_scan.py <video> [--sec 30] [--stride 5] [--outdir logs/replay]

统计口径（全部按**实际参与统计的帧**算）：
    valid_rate  : lane.valid 的比例
    engines     : last_engine 去掉 +PRED/+LOST/+OCCLUDED 后缀后的分布
    err         : 有效帧的 error_px 中位 / std / 范围
    span        : 有效双线帧的 right-left 中位
    jump        : 相邻两帧都有效时的 |Δerr| 中位（越小越稳，>10 说明在跳）
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision.pipeline import VisionPipeline  # noqa: E402
import yaml  # noqa: E402


def _load_cfg() -> dict:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_pipe(cfg: dict, half_width: float | None = None, crop: float = 1.0) -> VisionPipeline:
    v = dict(cfg["camera"])
    v["lane_half_width_px"] = float(
        half_width if half_width is not None else cfg["control"]["lane_half_width_px"])
    v.update(cfg.get("vision") or {})
    v["debug"] = False
    v["lane_crop_ratio"] = crop
    p = VisionPipeline(v)
    p.signal_cfg = cfg.get("signal", {}) or {}
    return p


def _lane_view(frame: np.ndarray) -> np.ndarray:
    """录像如果是"左原图+右掩码"的 640x240 拼图，只取左半。"""
    h, w = frame.shape[:2]
    # ⚠ 判据必须是 w ≈ 2h（320x240 左右拼图）。早先写成 abs(w-2h)<=8 时
    # 640x240 被判成整帧，结果是在左右挤压后的图上跑统计（结论全错）。
    # 每半幅是 4:3（320x240），所以判据是 w/2 ≈ h*4/3；写成 w≈2h 会漏掉 640x240。
    if w >= 600 and abs(w / 2.0 - h * 4.0 / 3.0) <= 4:
        return frame[:, : w // 2]
    return frame


def _norm_engine(name: str) -> str:
    base = (name or "").split("+")[0]
    return base if base else "NONE"


def scan(path: str, sec: float, stride: int, outdir: str, crop: float,
         half_width: float | None, save_montage: bool = True) -> dict:
    cfg = _load_cfg()
    pipe = _build_pipe(cfg, half_width=half_width, crop=crop)

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {"path": path, "error": "打不开"}
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = int(sec * fps)

    engines = Counter()
    errs, spans, jumps = [], [], []
    per_engine = {}   # base -> [n, valid_n, errs]
    n = 0
    last_err = None
    shots = []
    idx = 0
    shape = None
    while idx < limit:
        ok, frame = cap.read()
        if not ok:
            break
        if shape is None:
            shape = frame.shape
        if idx % stride == 0:
            view = _lane_view(frame)
            p = pipe.process(view)
            lane = p.lane
            eng = _norm_engine(pipe.last_engine)
            engines[eng] += 1
            n += 1
            rec = per_engine.setdefault(eng, [0, 0, []])
            rec[0] += 1
            if lane.valid:
                rec[1] += 1
                rec[2].append(float(lane.error_px))
                errs.append(float(lane.error_px))
                if lane.left_px > 0 and lane.right_px > 0:
                    spans.append(float(lane.right_px - lane.left_px))
                if last_err is not None:
                    jumps.append(abs(float(lane.error_px) - last_err))
                last_err = float(lane.error_px)
            else:
                last_err = None
            # 拼图用的中间几帧
            if save_montage and n in (3, 8, 14, 20, 26, 32):
                m = getattr(pipe, "last_mask", None)
                left = view.copy()
                if m is not None and getattr(m, "size", 0):
                    mb = m if m.ndim == 2 else cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
                    mb = cv2.resize(mb, (view.shape[1], view.shape[0]))
                    mb = cv2.cvtColor(mb, cv2.COLOR_GRAY2BGR)
                else:
                    mb = np.zeros_like(left)
                tile = np.hstack((left, mb))
                cv2.putText(tile, "%s f%d" % (eng, idx), (4, 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                shots.append(tile)
        idx += 1
    cap.release()

    res = {
        "path": path,
        "size": "%dx%d" % (shape[1], shape[0]) if shape else "?",
        "frames": "%d/%d@%.0ffps" % (min(idx, limit), total, fps),
        "n": n,
        "valid_rate": (len(errs) / n * 100.0) if n else 0.0,
        "engines": dict(engines.most_common()),
        "err_med": float(np.median(errs)) if errs else None,
        "err_std": float(np.std(errs)) if errs else None,
        "err_range": (min(errs), max(errs)) if errs else None,
        "span_med": float(np.median(spans)) if spans else None,
        "jump_med": float(np.median(jumps)) if jumps else None,
        "per_engine": per_engine,
    }

    if save_montage and shots:
        os.makedirs(outdir, exist_ok=True)
        name = os.path.splitext(os.path.basename(path))[0]
        sheet = np.vstack([cv2.resize(s, (640, 240)) for s in shots[:6]])
        cv2.imwrite(os.path.join(outdir, "sheet_%s.jpg" % name[-18:]), sheet)
        res["sheet"] = os.path.join(outdir, "sheet_%s.jpg" % name[-18:])
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--sec", type=float, default=30.0)
    ap.add_argument("--stride", type=int, default=5, help="每 N 帧采样一次（25fps 下 5≈5Hz）")
    ap.add_argument("--crop", type=float, default=1.0, help="巡线裁切比，H65 原始帧用 0.75")
    ap.add_argument("--half-width", type=float, default=None, help="覆盖 lane_half_width_px")
    ap.add_argument("--outdir", default="logs/replay")
    a = ap.parse_args()

    for v in a.videos:
        if not os.path.isfile(v):
            print("跳过（不存在）:", v)
            continue
        r = scan(v, a.sec, a.stride, a.outdir, a.crop, a.half_width)
        print("\n==", os.path.basename(v))
        if "error" in r:
            print("   ", r["error"])
            continue
        print("   画面 %s  采样 %s 帧  %s" % (r["size"], r["n"], r["frames"]))
        print("   有效率 %5.1f%%   引擎 %s" % (r["valid_rate"], r["engines"]))
        if r["err_med"] is not None:
            print("   err 中位 %+6.1f  std %5.1f  范围 %+.0f~%+.0f   跨度中位 %s   相邻跳变中位 %s"
                  % (r["err_med"], r["err_std"], r["err_range"][0], r["err_range"][1],
                     "%.0f" % r["span_med"] if r["span_med"] else "-",
                     "%.1f" % r["jump_med"] if r["jump_med"] else "-"))
        pe = r.get("per_engine") or {}
        if pe:
            print("   引擎明细（n / 有效% / err中位 / err std）:")
            for k, (cnt, vcnt, ev) in sorted(pe.items(), key=lambda kv: -kv[1][0]):
                if ev:
                    print("     %-16s %4d   %5.1f%%   %+7.1f   %5.1f"
                          % (k, cnt, vcnt * 100.0 / cnt, float(np.median(ev)), float(np.std(ev))))
                else:
                    print("     %-16s %4d   %5.1f%%      -        -" % (k, cnt, 0.0))
        if "sheet" in r:
            print("   拼图:", r["sheet"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
