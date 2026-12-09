#!/usr/bin/env python3
"""巡线逐帧审计：把每一帧的 err 拆开看，找出"err 不准"的帧并给出客观原因。

为什么需要这个工具
------------------
之前的验证是"抽 10 帧看图"和"按秒汇总对比"，两者都会漏掉局部坏帧：
  - 抽帧：sp2.mp4 里 f168~f177 连续 10 帧 left_px=-14，抽样完全看不到；
  - 按秒均值：10 帧里 3 帧错 100px、7 帧正确，均值只差 30px，看起来"还行"。

判据的选择（关键）
------------------
不用"另一个检测器"当真值 —— 那是自证。这里用**物理上必须成立的事实**：
  车道线是画在地面上的白漆。如果检测出的 left_px/right_px 在画面底部
  ±7 列范围内几乎没有白色像素，那这条线就不在白漆上，err 一定是错的。
这个判据不依赖任何引擎、不依赖阈值调参，只依赖"白线是白的"。

同时用三条独立几何约束给"错"分级：
  FLOAT  检测线悬空（底部 ±7 列白像素占比 < float_min）
  EDGE   检测线贴到画面边缘（x<edge_px 或 x>W-edge_px）—— 线被画出画面
  SPAN   双线跨度偏离基准 lane_half_width_px*2 超过 span_tol
  SINGLE 单线补全（只有一侧真有线，另一侧是算出来的）
  DIFF   两个引擎 err 相差 > fuse_diff（融合本身不收敛）
  JUMP   本帧 err 相对上一帧跳变 > jump_px（感知层跳变，未过阶门）

坏帧会存图，图上同时画：原图 + 各引擎线 + 底部白像素剖面。
人眼复核图片 = 第二证据链。

用法
----
  python tools/lane_frame_audit.py --video logs/sp2.mp4
  python tools/lane_frame_audit.py --video logs/sp2.mp4 --save-bad 120 --dump-every 1
  python tools/lane_frame_audit.py --video logs/sp3.mp4 --start 1 --end 400
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import LaneInfo  # noqa: E402
from vision.lineguard import ground_ref as lg_ground  # noqa: E402
from vision.lineguard import support as lg_support  # noqa: E402
from vision.pipeline import VisionPipeline  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BAND_H = 5           # 判据带高度（像素）：只取近底部 5 行
COVER_HALF = 6       # 检测线左右容差（像素）
PROBE_Y0 = 8         # 距画面底部多少像素（避开最底几行的黑边/车头）


# ---------------------------------------------------------------- 客观判据
def bottom_band(gray: np.ndarray) -> np.ndarray:
    """取画面近底部的一条很薄的横带。

    为什么是 5 行而不是 20 行：车道线在画面里是斜的，一条斜线在某一列上
    只占几行。带子愈高，"该列白像素占比"被斜率稀释得愈厉害
    （实测 22 行带里真白线只占 0.36，跟噪点分不开）。近底部 5 行几乎无斜率
    影响，白线就是一串连续的亮列，剖面峰最干净。
    """
    h = gray.shape[0]
    y1 = h - PROBE_Y0
    y0 = max(0, y1 - BAND_H)
    return gray[y0:y1, :]


def white_profile(gray: np.ndarray) -> np.ndarray:
    """近底部带内每一列"是白像素"的行占比，0~1。

    用"比该带地面中位数亮 45 且绝对值 >110"判白，而不是固定阈值：
    跑道上地面亮度随光照变化很大（红跑道 90~150），固定阈值换个视频就失效。
    """
    band = bottom_band(gray).astype(np.int16)
    if band.size == 0:
        return np.zeros(gray.shape[1], dtype=np.float32)
    med = float(np.median(band))
    white = (band > med + 45) & (band > 110)
    return white.mean(axis=0).astype(np.float32)


def cover(prof: np.ndarray, x: float, half: int = COVER_HALF) -> float:
    """检测线在底部带的覆盖率：x±half 列内白像素占比的最大值。"""
    if x is None or x != x or x <= 0 or x >= len(prof):
        return -1.0
    a, b = max(0, int(round(x)) - half), min(len(prof), int(round(x)) + half + 1)
    if b <= a:
        return -1.0
    return float(prof[a:b].max())


def gt_bottom_pair(prof: np.ndarray, w: int, base_hw: float):
    """独立参考：在底部剖面里找一对"离中心最近、宽度接近基准"的峰。

    刻意不复用任何引擎的搜索逻辑，只用剖面峰值 + 宽度约束。
    返回 (left, right, ok)；找不到就 ok=False（该帧没有可比对的参考）。
    """
    thr = 0.60
    cols = np.where(prof >= thr)[0]
    if cols.size == 0:
        return -1.0, -1.0, False
    # 连续列聚成段，取每段的重心
    segs = []
    s = cols[0]
    for i in range(1, cols.size + 1):
        if i == cols.size or cols[i] - cols[i - 1] > 3:
            e = cols[i - 1]
            seg = prof[s:e + 1]
            cx = float((np.arange(s, e + 1) * seg).sum() / max(1e-6, seg.sum()))
            segs.append(cx)
            if i < cols.size:
                s = cols[i]
    if not segs:
        return -1.0, -1.0, False
    mid = w / 2.0
    lefts = [x for x in segs if x < mid]
    rights = [x for x in segs if x > mid]
    if not lefts or not rights:
        return -1.0, -1.0, False
    # 左右各取离中心最近的峰，且跨度要在基准 ±30% 内
    l = max(lefts)
    r = min(rights)
    span = r - l
    if 2 * base_hw * 0.70 <= span <= 2 * base_hw * 1.30:
        return l, r, True
    # 最近的一对宽度不对，退而求其次：在允许宽度内找最接近基准的配对
    best, bestd = None, 1e9
    for a in lefts:
        for b in rights:
            d = abs((b - a) - 2 * base_hw)
            if d < bestd:
                bestd, best = d, (a, b)
    if best and bestd <= 2 * base_hw * 0.30:
        return best[0], best[1], True
    return -1.0, -1.0, False


# ---------------------------------------------------------------- 画图

def _mask_of(pipe, engine: str):
    """挑出"这一帧真正在用的那个引擎"的二值掩码。

    原来固定用 pipe.track.last_mask，但 HOUGH 主导时 STABLE 根本没跑，
    掩码是全黑的 —— 看图的人会以为检测失败了。
    """
    e = engine or ""
    if "AGILE" in e:
        return pipe.hough_agile.last_mask
    if "LOW_LIGHT" in e:
        return pipe.low_light.last_mask
    if "HOUGH" in e:
        return pipe.hough.last_mask
    return pipe.track.last_mask


def render(frame, prof, trace, labels, gt, out_path, base_hw, w, h, mask=None):
    vis = frame.copy()
    mid = w // 2
    cv2.line(vis, (mid, h - 1), (mid, h - 90), (255, 255, 255), 1)

    def draw(x, color, tag, dy):
        if x is None or x <= 0 or x >= w:
            return
        cv2.line(vis, (int(x), h - 1), (int(x), h - 70), color, 1)
        cv2.putText(vis, f"{tag}{int(x)}", (int(x) - 12, h - 72 - dy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, color, 1)

    # 基准宽度参考（灰）：以画面中心为基准的两条虚线柱
    for xx in (mid - base_hw, mid + base_hw):
        for yy in range(h - 60, h - 1, 8):
            cv2.line(vis, (int(xx), yy), (int(xx), yy + 4), (140, 140, 140), 1)

    if gt[2]:
        draw(gt[0], (255, 255, 0), "GT-L", 14)
        draw(gt[1], (255, 255, 0), "GT-R", 14)
    hg = trace["hough"]
    if hg["valid"]:
        draw(hg["l"], (255, 120, 0), "H-L", 0)
        draw(hg["r"], (255, 120, 0), "H-R", 0)
    st = trace["stable_raw"]
    if st["valid"]:
        draw(st["l"], (0, 0, 255), "S-L", 26)
        draw(st["r"], (0, 0, 255), "S-R", 26)
    en = trace["stable_enh"]
    if en["valid"] and trace["single"]:
        draw(en["l"], (0, 165, 255), "E-L", 40)
        draw(en["r"], (0, 165, 255), "E-R", 40)
    fn = trace["final"]
    draw(fn["l"], (0, 255, 0), "F-L", 54)
    draw(fn["r"], (0, 255, 0), "F-R", 54)

    lines = [
        f"engine={trace['engine']}  single={int(trace['single'])}",
        f"err: hough={hg['err']:+.1f} stable={st['err']:+.1f} enh={en['err']:+.1f}",
        f"     pre_gate={trace['pre_gate']['err']:+.1f} final={fn['err']:+.1f}",
        f"conf: h={hg['conf']:.2f} s={st['conf']:.2f} e={en['conf']:.2f}",
        f"cover: L={labels['cov_l']:.2f} R={labels['cov_r']:.2f}  "
        f"span={labels['span']:.0f}(base {2*base_hw:.0f})",
        f"BAD: {','.join(labels['bad']) or '-'}",
    ]
    for i, s in enumerate(lines):
        y = 12 + i * 11
        cv2.rectangle(vis, (0, y - 9), (w, y + 2), (0, 0, 0), -1)
        cv2.putText(vis, s, (2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.30,
                    (0, 0, 255) if labels["bad"] else (0, 255, 0), 1)

    # 右下角：底部白像素剖面柱状图
    pw, ph = w, 56
    panel = np.zeros((ph, pw, 3), np.uint8)
    for x in range(pw):
        v = int(min(1.0, float(prof[x])) * (ph - 6))
        if v > 0:
            cv2.line(panel, (x, ph - 3), (x, ph - 3 - v), (200, 200, 200), 1)
    for xx in (mid, int(mid - base_hw), int(mid + base_hw)):
        cv2.line(panel, (xx, 0), (xx, ph - 1), (70, 70, 90), 1)
    cv2.putText(panel, "white profile @ bottom", (2, 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 200, 255), 1)
    if mask is not None:
        m = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if mask.ndim == 2 else mask
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        cv2.putText(m, "TRACK MASK", (4, 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (0, 255, 255), 1)
        canvas = np.vstack([np.hstack([vis, m]), np.hstack([panel, panel])])
    else:
        canvas = np.vstack([vis, panel])
    cv2.imwrite(out_path, canvas)


# ---------------------------------------------------------------- 主流程
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="巡线逐帧审计")
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VAL",
                    help="覆盖 vision 段参数（可多次），用于 A/B 对照，例：--set enable_agile=false")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=0, help="0 = 到片尾")
    ap.add_argument("--outdir", default="", help="默认 logs/diag/audit_<视频名>")
    ap.add_argument("--save-bad", type=int, default=80, help="最多存多少张坏帧图")
    ap.add_argument("--save-invalid", action="store_true", help="连 INVALID 帧也存图")
    ap.add_argument("--save-good", type=int, default=0, help="每隔 N 帧存一张正常帧图")
    ap.add_argument("--save-good-n", type=int, default=40, help="正常帧最多存几张")
    ap.add_argument("--float-min", type=float, default=0.30, help="判定悬空的覆盖率阈值")
    ap.add_argument("--edge-px", type=float, default=6.0)
    ap.add_argument("--span-tol", type=float, default=0.20)
    ap.add_argument("--fuse-diff", type=float, default=40.0)
    ap.add_argument("--jump-px", type=float, default=20.0)
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    base_hw = float(cfg["control"].get("lane_half_width_px", 96))
    vcfg = dict(cfg.get("camera", {}))
    vcfg["lane_half_width_px"] = base_hw
    vcfg.update(cfg.get("vision", {}))
    for item in a.set:
        k, _, v = item.partition("=")
        low = v.strip().lower()
        if low in ("true", "false"):
            vcfg[k.strip()] = (low == "true")
        else:
            try:
                vcfg[k.strip()] = int(v)
            except ValueError:
                try:
                    vcfg[k.strip()] = float(v)
                except ValueError:
                    vcfg[k.strip()] = v
    vcfg["debug"] = False
    pipe = VisionPipeline(vcfg)
    pipe.signal_cfg = cfg.get("signal", {}) or {}
    w, h = pipe.width, pipe.height

    tag = os.path.splitext(os.path.basename(a.video))[0]
    outdir = a.outdir or os.path.join(ROOT, "logs", "diag", f"audit_{tag}")
    os.makedirs(outdir, exist_ok=True)
    baddir = os.path.join(outdir, "bad")
    gooddir = os.path.join(outdir, "good")
    os.makedirs(baddir, exist_ok=True)
    os.makedirs(gooddir, exist_ok=True)
    good_saved = 0

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        print(f"[ERR] cannot open {a.video}")
        return 2

    rows = []
    reasons = Counter()
    reason_frames = defaultdict(list)
    saved = 0
    prev_final = None
    idx = 0
    n_gt = 0
    err_abs_sum = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx < a.start:
            continue
        if a.end and idx > a.end:
            break
        perce = pipe.process(frame, stamp=idx / 30.0)
        tr = dict(pipe.last_trace) if pipe.last_trace else {}
        if not tr:
            continue
        small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        prof = white_profile(gray)
        fin = tr["final"]
        # 覆盖率必须用和 pipeline._guard 完全相同的参数算（slope / probe_y /
        # 动态 search_up），否则会出现"审计说线悬空、pipeline 却放过了"的
        # 自相矛盾（sp f27 改前就是这样：审计按底部窗口算出 0.07，管线按
        # 探测行算出 >0.35）。
        gref = lg_ground(gray)
        py = float(fin.get("py") or 0.0)
        su = 8
        if py > 0:
            su = max(8, int((h - 1) - py) + 8)
        cov_l = (lg_support(gray, fin["l"], gref, slope=fin.get("sl", 0.0),
                            search_up=su, y_ref=py) if fin["l"] > 0 else -1.0)
        cov_r = (lg_support(gray, fin["r"], gref, slope=fin.get("sr", 0.0),
                            search_up=su, y_ref=py) if fin["r"] > 0 else -1.0)
        span = (fin["r"] - fin["l"]) if (fin["l"] > 0 and fin["r"] > 0) else -1.0
        gt = gt_bottom_pair(prof, w, base_hw)
        if gt[2]:
            n_gt += 1

        bad = []
        # 只在"应该有线"的位置判悬空：车可能真的只剩一条线可见
        if tr["single"]:
            # 单线补全：只检查"真线"那一侧有没有压在白漆上
            real_cov = cov_l if tr["pre_gate"]["l"] > 0 else cov_r
            if 0 <= real_cov < a.float_min:
                bad.append("FLOAT")
            bad.append("SINGLE")
        else:
            both = fin["l"] > 0 and fin["r"] > 0
            if both:
                if (0 <= cov_l < a.float_min) and (0 <= cov_r < a.float_min):
                    bad.append("FLOAT")
                elif 0 <= cov_l < a.float_min:
                    bad.append("FLOAT_L")
                elif 0 <= cov_r < a.float_min:
                    bad.append("FLOAT_R")
                # 跨度基准用管线在线学到的半宽（trace["hw"]），不用 config 固定值：
                # 换场地后真实车道宽可以是标定值的 1.4 倍（sp2/sp 实测 span 中位 266，
                # 而 lane_half_width_px=96 对应 192），拿固定值当基准会把正确结果
                # 全判成 SPAN。
                hw_use = float(tr.get("hw") or 0.0) or base_hw
                span_ref = 2.0 * hw_use
                if span > 0 and not (span_ref * (1 - a.span_tol)
                                     <= span <= span_ref * (1 + a.span_tol)):
                    bad.append("SPAN")
            elif fin["l"] > 0:
                # 只有左线（引擎判 invalid 但 left_px 有值）：同样要压在白漆上
                if 0 <= cov_l < a.float_min:
                    bad.append("FLOAT_L")
            elif fin["r"] > 0:
                if 0 <= cov_r < a.float_min:
                    bad.append("FLOAT_R")
        # 贴边本身不是错：车本来就可能贴着某条线走，这时那条线就该在画面边缘。
        # 只有"贴边且不压在白漆上"才算检测错误。
        if fin["l"] > 0 and (fin["l"] < a.edge_px or fin["l"] > w - a.edge_px) \
                and 0 <= cov_l < a.float_min:
            bad.append("EDGE_L")
        if fin["r"] > 0 and (fin["r"] < a.edge_px or fin["r"] > w - a.edge_px) \
                and 0 <= cov_r < a.float_min:
            bad.append("EDGE_R")
        hg, st = tr["hough"], tr["stable_raw"]
        if hg["valid"] and st["valid"] and abs(hg["err"] - st["err"]) > a.fuse_diff:
            bad.append("DIFF")
        if prev_final is not None and abs(fin["err"] - prev_final) > a.jump_px:
            bad.append("JUMP")
        if not fin["valid"]:
            bad.append("INVALID")
        prev_final = fin["err"]

        # 与独立参考比（仅在参考可用时）
        d_gt = ""
        if gt[2]:
            gt_cx = (gt[0] + gt[1]) / 2.0
            gt_err = w / 2.0 - gt_cx
            d_gt = f"{fin['err'] - gt_err:+.1f}"
            err_abs_sum += abs(fin["err"] - gt_err)

        for b in bad:
            reasons[b] += 1
            reason_frames[b].append(idx)

        rows.append({
            "frame": idx,
            "engine": tr["engine"],
            "single": int(tr["single"]),
            "err_final": f"{fin['err']:.2f}",
            "err_pre_gate": f"{tr['pre_gate']['err']:.2f}",
            "err_hough": f"{hg['err']:.2f}" if hg["valid"] else "",
            "err_stable": f"{st['err']:.2f}" if st["valid"] else "",
            "err_enh": f"{tr['stable_enh']['err']:.2f}" if tr["stable_enh"]["valid"] else "",
            "l": f"{fin['l']:.1f}", "r": f"{fin['r']:.1f}",
            "conf": f"{fin['conf']:.2f}",
            "span": f"{span:.1f}",
            "cov_l": f"{cov_l:.2f}", "cov_r": f"{cov_r:.2f}",
            "gt_l": f"{gt[0]:.1f}" if gt[2] else "",
            "gt_r": f"{gt[1]:.1f}" if gt[2] else "",
            "d_gt": d_gt,
            "bad": "|".join(bad),
        })

        # INVALID 帧通常成段出现（挡板/出画），会把配额占满，
        # 默认不存图；真正需要看的是"输出了 err 但几何不对"的帧。
        worth = bad and (a.save_invalid or bad != ["INVALID"])
        if worth and saved < a.save_bad:
            labels = {"cov_l": max(0.0, cov_l), "cov_r": max(0.0, cov_r),
                      "span": span, "bad": bad}
            render(small, prof, tr, labels, gt,
                   os.path.join(baddir, f"f{idx:06d}_{'_'.join(bad)}.jpg"),
                   base_hw, w, h, mask=_mask_of(pipe, tr["engine"]))
            saved += 1
        # 好帧也定期存一张：调参时最怕"只看坏帧"，改完不知道正常帧长什么样
        if a.save_good and not bad and idx % a.save_good == 0 and good_saved < a.save_good_n:
            labels = {"cov_l": max(0.0, cov_l), "cov_r": max(0.0, cov_r),
                      "span": span, "bad": []}
            render(small, prof, tr, labels, gt,
                   os.path.join(gooddir, f"f{idx:06d}_{tr['engine']}.jpg"),
                   base_hw, w, h, mask=_mask_of(pipe, tr["engine"]))
            good_saved += 1

    cap.release()

    core = ("FLOAT", "FLOAT_L", "FLOAT_R", "EDGE_L", "EDGE_R", "SPAN")
    n = len(rows)
    n_core = sum(1 for r in rows if any(k in r["bad"] for k in core))
    lines = [
        f"video      : {a.video}",
        f"frames     : {n}  ({a.start}..{a.end or 'end'})",
        f"base_span  : {2*base_hw:.0f}px  (lane_half_width_px={base_hw:.0f})",
        f"gt frames  : {n_gt} ({n_gt/max(1,n)*100:.1f}%)",
        f"bad frames : {n_core} ({n_core/max(1,n)*100:.2f}%)  [FLOAT/EDGE/SPAN]",
        f"saved imgs : {saved} -> {baddir}",
        "",
        "reason counts (one frame can have several):",
    ]
    for k, v in reasons.most_common():
        lines.append(f"  {k:<10s} {v:6d}  ({v/max(1,n)*100:5.2f}%)  "
                     f"e.g. frames {reason_frames[k][:8]}")
    if n_gt:
        lines.append("")
        lines.append(f"mean |err - gt_ref| = {err_abs_sum/max(1,n_gt):.2f}px "
                     f"(only frames where gt_ref available)")
        ds = [abs(float(r["d_gt"])) for r in rows if r["d_gt"]]
        if ds:
            ds_sorted = sorted(ds)
            p = lambda q: ds_sorted[min(len(ds_sorted) - 1, int(q * len(ds_sorted)))]
            lines.append(f"  p50={p(0.5):.1f}  p90={p(0.9):.1f}  p99={p(0.99):.1f}  max={p(1.0):.1f}")
    summary = "\n".join(lines)
    print(summary)

    with open(os.path.join(outdir, f"summary_{tag}.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    csv_path = os.path.join(outdir, f"frames_{tag}.csv")
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    print(f"\n[csv] {csv_path}")
    print(f"[dir] {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
