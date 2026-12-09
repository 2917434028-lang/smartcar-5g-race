"""同一段录像、同一批帧，对比 lane_algo=track（四引擎融合）与 pure（行扫描）。

用法：
    python tools/replay_ab.py <video> [<video> ...] [--sec 30] [--stride 5] [--crop 1.0]

为什么要有这个工具
------------------
2026-11-19 晚上复盘 10-29 那份"跑得特别好"的代码，发现它的主链路
`vision/lane.py::detect_lane`（141 行，行扫描 + 逐行最近两条边）在本工程里
**逐字节存在**，只是被 config 的 `lane_algo: track` 绕过没用。也就是说
"换不换"从来不是重写问题，而是"哪条分支真的在跑"的问题。

口径
----
* 同一批帧按同一顺序喂两个独立管线实例，保证 EMA/宽度学习互不干扰。
* 统计只算**实际参与**的帧（valid 帧）。
* jump  = 相邻两个有效帧的 |Δerr| 中位；>10 说明输出在自己跳。
* big   = |Δerr|>30px 的帧占比。25fps→5Hz 采样下 0.2s，车物理上不可能横移 30px，
          这个比例高就是"读数在跳"而不是"车在动"。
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


def _load_cfg():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build(cfg, algo: str, half_width: float | None, crop: float) -> VisionPipeline:
    v = dict(cfg["camera"])
    v["lane_half_width_px"] = float(
        half_width if half_width is not None else cfg["control"]["lane_half_width_px"])
    v.update(cfg.get("vision") or {})
    v["debug"] = False
    v["lane_crop_ratio"] = crop
    v["lane_algo"] = algo
    p = VisionPipeline(v)
    p.signal_cfg = cfg.get("signal", {}) or {}
    return p


def _lane_view(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if w >= 600 and abs(w / 2.0 - h * 4.0 / 3.0) <= 4:
        return frame[:, : w // 2]
    return frame


def _frames(path: str, sec: float, stride: int):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_max = int(fps * sec)
    out = []
    i = 0
    while i < n_max:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0 and frame is not None:
            out.append(_lane_view(frame).copy())
        i += 1
    cap.release()
    return out, fps


def _stats(errs, spans, jumps, engines, n_frames):
    errs = np.asarray(errs, np.float32) if errs else np.zeros(0, np.float32)
    d = {
        "n": n_frames,
        "valid": len(errs),
        "rate": (len(errs) / n_frames * 100.0) if n_frames else 0.0,
        "med": float(np.median(errs)) if errs.size else float("nan"),
        "std": float(np.std(errs)) if errs.size else float("nan"),
        "lo": float(errs.min()) if errs.size else float("nan"),
        "hi": float(errs.max()) if errs.size else float("nan"),
        "span": float(np.median(spans)) if spans else float("nan"),
        "jump": float(np.median(jumps)) if jumps else float("nan"),
        "big": (100.0 * sum(1 for j in jumps if j > 30.0) / len(jumps)) if jumps else 0.0,
        "eng": Counter(engines).most_common(4),
    }
    return d


def run_one(path, cfg, sec, stride, half_width, crop):
    frames, fps = _frames(path, sec, stride)
    if not frames:
        return None
    res = {}
    for algo in ("track", "pure"):
        p = _build(cfg, algo, half_width, crop)
        errs, spans, engs = [], [], []
        jumps = []
        prev = None
        for f in frames:
            perc = p.process(f)
            li = perc.lane
            eng = p.last_engine or ("ROWSCAN" if algo == "pure" else "?")
            if li is not None and li.valid:
                e = float(li.error_px)
                errs.append(e)
                engs.append(eng.split("+")[0].replace("_SINGLE", ""))
                if li.left_px > 0 and li.right_px > 0:
                    spans.append(float(li.right_px - li.left_px))
                if prev is not None:
                    jumps.append(abs(e - prev))
                prev = e
            else:
                prev = None
        res[algo] = _stats(errs, spans, jumps, engs, len(frames))
    return res, len(frames), fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--sec", type=float, default=30.0)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--crop", type=float, default=1.0)
    ap.add_argument("--half-width", type=float, default=None)
    args = ap.parse_args()

    cfg = _load_cfg()
    print(f"config: lane_half_width_px={cfg['control'].get('lane_half_width_px')} "
          f"crop={args.crop} stride={args.stride} sec={args.sec}")
    print()

    for v in args.videos:
        name = os.path.basename(v)
        got = run_one(v, cfg, args.sec, args.stride, args.half_width, args.crop)
        if got is None:
            print(f"!! {name}: 读不到帧")
            continue
        res, n, fps = got
        print(f"=== {name}  ({n} 帧 @ {fps:.1f}fps, 采样 {args.stride}) ===")
        print(f"{'algo':6} {'有效':>7} {'err中位':>8} {'std':>7} {'范围':>16} "
              f"{'跨度':>6} {'jump':>6} {'>30px':>6}  主力")
        for algo in ("track", "pure"):
            d = res[algo]
            eng = ",".join(f"{k}:{c}" for k, c in d["eng"])
            print(f"{algo:6} {d['rate']:6.1f}% {d['med']:+8.1f} {d['std']:7.1f} "
                  f"{d['lo']:+7.1f}~{d['hi']:+6.1f} {d['span']:6.0f} "
                  f"{d['jump']:6.1f} {d['big']:5.1f}%  {eng}")
        print()


if __name__ == "__main__":
    main()
