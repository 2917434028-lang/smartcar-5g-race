"""SP 仿真 + 掩码诊断图（2026-11-19）。

用当前配置（lane_algo: pure = 29 版行扫描）跑 SP 录像，输出：

  1. 统计：有效率 / err 中位与 std / 跨度 / **成对行占比**（这是 pure 的命门）
  2. 掩码拼图：每格 = 左「原图 + 检出线」 右「边缘诊断」

右图配色（每种颜色对应链路上的一环，看哪一环断了）：
    灰  = Canny 原始边缘（29 版的输入）
    黄  = 通过白度校验的点（_white_at 之后还活着的）
    橙  = 成对行（左右同时在白线上，gap 在合法区间）—— **只有这些行参与拟合**
    青/品红 = 最终输出的 left / right
    绿  = 输出中心

用法：
    python tools/sp_mask_sim.py logs/sp.mp4 --sec 10
    python tools/sp_mask_sim.py logs/sp.mp4 logs/sp2.mp4 --sec 6 --stride 3
"""

from __future__ import annotations

import argparse
import os
import sys
from statistics import median

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision import lane  # noqa: E402
from vision.common import resize_for_processing  # noqa: E402


def _prep(frame: np.ndarray) -> np.ndarray:
    """把录像帧变成车上真实的 320x240 口径。

    ⚠ SP 是 960x540（16:9），直接 resize 到 320x240（4:3）会同时做三件事：
    横向压缩 3 倍、纵向只压 2.25 倍、白线从 6px 变成 2px 再被 5x5 高斯抹平。
    实测直接缩的结果是 Canny 只剩画面边框，车道线一条都检不到 —— 这不是算法
    不行，是喂错了图。先按 4:3 居中裁切（960x540 -> 720x540）再缩，斜率与线宽
    才和车上一致。
    """
    h, w = frame.shape[:2]
    if w * 3 > h * 4 + 4:          # 比 4:3 更宽 -> 居中裁掉两侧
        nw = int(h * 4.0 / 3.0)
        x0 = max(0, (w - nw) // 2)
        frame = frame[:, x0:x0 + nw]
    elif h * 4 > w * 3 + 4:        # 比 4:3 更高 -> 居中裁掉上下
        nh = int(w * 3.0 / 4.0)
        y0 = max(0, (h - nh) // 2)
        frame = frame[y0:y0 + nh, :]
    return resize_for_processing(frame, 320, 240)


def _run(path: str, sec: float, stride: int, half_width: float, outdir: str):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = min(total, int(fps * sec))

    errs, spans, pairs_ratio = [], [], []
    n = 0
    shots = []
    idx = 0
    shoot_at = {2, 5, 9, 14, 20, 27}

    while idx < limit:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride:
            idx += 1
            continue
        img = _prep(frame)
        dbg: dict = {}
        try:
            info = lane.detect_lane(img, half_width, debug_out=dbg)
        except TypeError:
            # 29 版原版没有 debug_out（2026-11-19 回滚后）：只画检出线，不画中间量
            info = lane.detect_lane(img, half_width)
            # 29 原版没有 debug 出口：按它的预处理原样复现一份边缘图（固定 60/140、5x5 模糊），
            # 只是为了让诊断图右半边不空着，不参与任何计算。
            y0 = int(round(lane.ROI_TOP_RATIO * img.shape[0]))
            _g = cv2.cvtColor(img[y0:], cv2.COLOR_BGR2GRAY)
            _g = cv2.GaussianBlur(_g, (5, 5), 0)
            dbg = {"edges": cv2.Canny(_g, 60, 140), "y0": y0,
                   "y_ref": int(round(img.shape[0] * 0.90)), "rows": 0,
                   "pairs": 0, "solo_l": [], "solo_r": [], "pair_l": [], "pair_r": [], "gaps": []}
        n += 1
        pairs_ratio.append(dbg["pairs"] / max(1, dbg["rows"]))
        if info.valid:
            errs.append(float(info.error_px))
            if info.left_px > 0 and info.right_px > 0:
                spans.append(float(info.right_px - info.left_px))

        if n in shoot_at:
            left = _draw_overlay(img, info)
            right = _draw_debug(img, dbg, info)
            tile = np.hstack((left, right))
            cv2.putText(tile, "f%d err=%+.0f conf=%.2f rows=%d pair=%d"
                        % (idx, info.error_px, info.confidence,
                           dbg["rows"], dbg["pairs"]),
                        (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
            shots.append(tile)
        idx += 1
    cap.release()

    name = os.path.splitext(os.path.basename(path))[0]
    res = {
        "name": name,
        "size": "%dx%d" % (frame.shape[1], frame.shape[0]),
        "frames": "%d/%d" % (n, total),
        "valid": 100.0 * len(errs) / n if n else 0.0,
        "err_med": median(errs) if errs else float("nan"),
        "err_std": float(np.std(errs)) if errs else float("nan"),
        "span": median(spans) if spans else float("nan"),
        "pair": 100.0 * median(pairs_ratio) if pairs_ratio else 0.0,
    }

    if shots:
        os.makedirs(outdir, exist_ok=True)
        sheet = np.vstack([cv2.resize(s, (800, 300)) for s in shots[:6]])
        p = os.path.join(outdir, "spmask_%s.jpg" % name)
        cv2.imwrite(p, sheet)
        res["sheet"] = p
    return res


def _draw_overlay(img, info):
    """左图：原图 + 检出结果。"""
    out = img.copy()
    h = out.shape[0]
    y0 = int(round(lane.ROI_TOP_RATIO * h))
    cv2.line(out, (0, y0), (out.shape[1] - 1, y0), (90, 90, 90), 1)
    yr = int(round(h * 0.90))
    cv2.line(out, (0, yr), (out.shape[1] - 1, yr), (0, 140, 255), 1)
    if info.left_px > 0:
        cv2.line(out, (int(info.left_px), y0), (int(info.left_px), h - 1), (255, 255, 0), 1)
    if info.right_px > 0:
        cv2.line(out, (int(info.right_px), y0), (int(info.right_px), h - 1), (255, 0, 255), 1)
    if info.valid:
        cv2.line(out, (int(info.center_px), y0), (int(info.center_px), h - 1), (0, 255, 0), 1)
    return out


def _draw_debug(img, dbg, info):
    """右图：Canny 灰 + 白度点 黄 + 成对行 橙 + 输出线。

    ⚠ 坐标必须用**原图坐标**：edges 只有 ROI 高度（h-y0），
    早先把 edges resize 到整幅再按 ROI 行号画点，结果点全落在顶部一小条。
    """
    h, w = img.shape[:2]
    vis = np.zeros((h, w, 3), np.uint8)
    edges = dbg.get("edges")
    y0 = int(dbg.get("y0", 0))
    if edges is not None and edges.size:
        eh = min(edges.shape[0], h - y0)
        vis[y0:y0 + eh, :][edges[:eh] > 0] = (200, 200, 200)
    for (y, x) in dbg["solo_l"] + dbg["solo_r"]:
        cv2.circle(vis, (int(x), int(y)), 2, (0, 255, 255), -1)
    for (y, x) in dbg["pair_l"] + dbg["pair_r"]:
        cv2.circle(vis, (int(x), int(y)), 2, (0, 140, 255), -1)
    if info.left_px > 0:
        cv2.line(vis, (int(info.left_px), y0), (int(info.left_px), h - 1),
                 (255, 255, 0), 2)
    if info.right_px > 0:
        cv2.line(vis, (int(info.right_px), y0), (int(info.right_px), h - 1),
                 (255, 0, 255), 2)
    if info.valid:
        cv2.line(vis, (int(info.center_px), y0), (int(info.center_px), h - 1),
                 (0, 255, 0), 2)
    cv2.line(vis, (0, y0), (w - 1, y0), (80, 80, 80), 1)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--sec", type=float, default=10.0)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--half-width", type=float, default=96.0)
    ap.add_argument("--outdir", default="logs/replay")
    args = ap.parse_args()

    print("%-8s %-11s %8s %9s %8s %7s %7s" %
          ("视频", "分辨率", "有效%", "err中位", "err std", "跨度", "成对行%"))
    print("-" * 66)
    for v in args.videos:
        r = _run(v, args.sec, args.stride, args.half_width, args.outdir)
        print("%-8s %-11s %7.1f%% %+9.1f %8.1f %7.0f %6.1f%%" %
              (r["name"], r["size"], r["valid"], r["err_med"],
               r["err_std"], r["span"], r["pair"]))
        if r.get("sheet"):
            print("         掩码图: %s" % r["sheet"])


if __name__ == "__main__":
    main()
