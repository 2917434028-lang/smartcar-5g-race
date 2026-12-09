#!/usr/bin/env python3
"""把 replay_video.py 的回放结果（track.csv）转成 sim_hardware 能跑的赛道文件。

用法：
    # 1) 先回放（如果还没跑过）
    python3 tools/replay_video.py <视频.mp4> --save-every 200

    # 2) 从回放结果生成赛道
    python3 tools/replay_to_track.py                 # 自动找最新的 logs/replay_*
    python3 tools/replay_to_track.py --speed 1.2     # 换个假设车速
    python3 tools/replay_to_track.py --show          # 只看检测段时间线，不写文件

    # 3) 直接跑
    python3 -m tools.sim_hardware --what race --track track_from_video.yaml

假设与局限（必读）：
- 视频里没有里程计，**距离只能靠"时间 × 假设车速"估**。--speed 就是这个假设值，
  拿不准就用 1.0，之后按现场实测元素间距等比缩放。
- 起点（s=0）定在视频第 0 帧，即假设"视频开头 ≈ 发车线"。如果视频是半路开始拍的，
  所有距离整体偏移，需要手工减去偏移量（--offset 秒）。
- track.csv 的检测段有误检（分道线被认成锥桶之类），本工具只取**每个标签
  最长的一段**当真事件，其余段忽略；生成后打印每一步的依据，肉眼核对。
"""
from __future__ import annotations

import argparse
import glob
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OUT_PATH = os.path.join(ROOT, "track_from_video.yaml")

# 标签 -> 赛道元素 kind。sim_hardware 认的是 kind，不是视觉标签名。
# kind: barrier / crosswalk / signal / cone / park
LABEL_KIND = {
    "barrier": None,          # barrier 可能是发车挡板也可能是停车区蓝板，按位置分
    "crosswalk": "crosswalk",
    "signal_red": "signal",
    "signal_green": "signal",
    "cone_blue": "cone",
    "cone_red": "cone",
    "sign_a": "park",
    "sign_b": "park",
    "arrow_left": None,       # 箭头不是赛道元素
    "arrow_right": None,
}

# 各元素"多远能认出"（米）—— 仿真用的可见距离，现场可改
VISIBLE = {"barrier": 2.0, "crosswalk": 6.0, "signal": 3.0, "cone": 5.0, "park": 12.0}


def load_segments(csv_path: str, min_gap: int = 25, min_len: int = 8):
    """track.csv -> {标签: [(首帧, 末帧), ...]}，只保留 >= min_len 帧的连续段。"""
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    segs: dict[str, list[tuple[int, int]]] = {}
    for lab in LABEL_KIND:
        fs = [int(r["frame"]) for r in rows if lab in r["dets"]]
        if not fs:
            continue
        out = []
        s = p = fs[0]
        for f in fs[1:]:
            if f - p > min_gap:
                out.append((s, p))
                s = f
            p = f
        out.append((s, p))
        segs[lab] = [x for x in out if x[1] - x[0] >= min_len]
    return segs


def main() -> int:
    ap = argparse.ArgumentParser(description="回放结果 -> 赛道文件")
    ap.add_argument("--replay", default="", help="replay 输出目录（默认取最新 logs/replay_*）")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--speed", type=float, default=1.0, help="假设车速 m/s（视频里没里程，只能估）")
    ap.add_argument("--offset", type=float, default=0.0,
                    help="时间偏移秒：视频不是从发车线开始拍时，正=车已开了这么久")
    ap.add_argument("--show", action="store_true", help="只打印时间线，不写文件")
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()

    d = args.replay or sorted(glob.glob(os.path.join(ROOT, "logs", "replay_*")))[-1]
    csv_path = os.path.join(d, "track.csv")
    if not os.path.exists(csv_path):
        print(f"!! 找不到 {csv_path}，先跑 replay_video.py")
        return 2
    print(f"回放目录: {d}")
    print(f"假设: fps={args.fps}  车速={args.speed} m/s  偏移={args.offset:+.1f} s\n")

    segs = load_segments(csv_path)
    m_per_frame = args.speed / args.fps

    def t_of(f: int) -> float:
        return f / args.fps + args.offset

    def s_of(f: int) -> float:
        return t_of(f) * args.speed

    # ---- 打印时间线 ----
    print(f"{'标签':14} {'段数':>3}  最长段(帧)        中心时刻   估算距离")
    best: dict[str, tuple[int, int]] = {}
    for lab, ss in segs.items():
        if not ss:
            continue
        longest = max(ss, key=lambda x: x[1] - x[0])
        best[lab] = longest
        c = (longest[0] + longest[1]) / 2
        print(f"{lab:14} {len(ss):>3}  {longest[0]:>5}-{longest[1]:<5}"
              f"  {t_of(c):7.1f} s   {s_of(c):6.1f} m")

    # ---- 判定元素 ----
    elements: list[dict] = []
    notes: list[str] = []

    def add(kind: str, s: float, note: str, **extra):
        el = {"kind": kind, "s": round(s, 1)}
        el.update(extra)
        elements.append(el)
        notes.append(note)

    # 发车挡板：视频开头（前 5 s 内）的 barrier 段才算发车；没有就当视频从发车后开始
    if "barrier" in best and t_of((best["barrier"][0] + best["barrier"][1]) / 2) < 8.0:
        c = (best["barrier"][0] + best["barrier"][1]) / 2
        add("barrier", s_of(c), "发车挡板：视频开头的 barrier 段")
    else:
        add("barrier", 0.8, "没看到开头的挡板段，按默认 0.8 m 放（视频可能从发车后开始）")

    # 横道：crosswalk 最长段，但**不能和红灯段重叠**（重叠说明是误检串段）
    if "crosswalk" in segs and segs["crosswalk"]:
        red = best.get("signal_red")
        cands = [x for x in segs["crosswalk"]
                 if not (red and x[0] < red[1] and x[1] > red[0])]
        pool = cands or segs["crosswalk"]
        pick = max(pool, key=lambda x: x[1] - x[0])
        if not cands:
            notes.append("  ! 横道所有段都和红灯段重叠，取了最长的一段（大概率误检，人工核对）")
        c = (pick[0] + pick[1]) / 2
        add("crosswalk", s_of(c), f"横道：段 {pick[0]}-{pick[1]}")

    # 红绿灯：signal_red 最长段（红灯停留时间长，段也长）；绿段只是确认
    if "signal_red" in best:
        c = (best["signal_red"][0] + best["signal_red"][1]) / 2
        add("signal", s_of(c), f"红绿灯：红灯最长段 {best['signal_red'][0]}-{best['signal_red'][1]}",
            extra="red")
        if "signal_green" in best:
            g = best["signal_green"]
            notes.append(f"  绿灯段 {g[0]}-{g[1]}（{(g[1] - g[0]) / args.fps:.1f} s 后转绿），"
                         f"仿真的 red_sec 可对照改")

    # 锥桶：cone_* 段取候选，但按规则顺序必须在红绿灯**之后**（灯前的锥桶
    # 检出基本是误检——那段往往和横道/红灯重叠）。没有灯段时不限制。
    red = best.get("signal_red")
    red_s = s_of((red[0] + red[1]) / 2) if red else None
    cone_centers: list[tuple[str, float]] = []
    for lab in ("cone_blue", "cone_red"):
        cands = [x for x in segs.get(lab, [])
                 if red_s is None or s_of((x[0] + x[1]) / 2) > red_s]
        if not cands:
            continue
        pick = max(cands, key=lambda x: x[1] - x[0])
        c = (pick[0] + pick[1]) / 2
        cone_centers.append((lab, s_of(c)))
    cone_centers.sort(key=lambda x: x[1])
    picked: list[float] = []
    for lab, s in cone_centers:
        if not picked:
            picked.append(s)
            add("cone", s, f"锥桶1：{lab} 段中心", side=-0.7)
        elif abs(s - picked[0]) <= 3.5:      # 规则：两锥间距 ≤3 m
            picked.append(s)
            add("cone", s, f"锥桶2：{lab} 段中心", side=0.7)
        else:
            notes.append(f"  ! {lab} 在 {s:.1f} m，离第一只 {s - picked[0]:.1f} m ——"
                         f"超过规则间距 3 m，判为误检丢弃")
    if len(picked) == 1:
        notes.append("  只确认一只锥桶，第二只按 +2.5 m 补（规则间距 ≤3 m）")
        add("cone", picked[0] + 2.5, "补的第二只锥桶", side=0.7)

    # 停车区：视频末尾的 barrier / sign 段（在全部段里找，不只最长段——
    # 因为该标签更早的段可能更长，把末尾这段盖住了）
    n_frames = int(max((x[1] for ss in segs.values() for x in ss), default=0))
    tail = None
    for lab in ("sign_a", "sign_b", "barrier"):
        for a, b in segs.get(lab, []):
            if (a + b) / 2 > n_frames * 0.85:
                tail = (lab, (a + b) / 2)
                break
        if tail:
            break
    if tail:
        add("park", s_of(tail[1]), f"停车区：末尾 {tail[0]} 段", extra="left")
    else:
        add("park", s_of(n_frames), "没找到末尾停车段，按视频结尾放", extra="left")

    elements.sort(key=lambda e: e["s"])
    track_len = round(max(e["s"] for e in elements) + 10.0, 1)

    print("\n--- 判定结果 ---")
    for e in elements:
        print(f"  {e['s']:7.1f} m  {e['kind']:<10} {e.get('extra', '')}{e.get('side', '')}")
    for n in notes:
        print(n)
    print(f"  track_len = {track_len} m（最远元素 +10）")

    if args.show:
        return 0

    # ---- 写赛道文件（sim_hardware --track 直接吃的格式）----
    vis = ", ".join(f"{k}: {v}" for k, v in VISIBLE.items())
    lines = [
        "# 由现场视频回放生成的赛道（tools/replay_to_track.py）",
        f"# 来源: {os.path.basename(d)}/track.csv",
        f"# 假设车速 {args.speed} m/s —— 距离全是 时间×速度 估的，现场量了再改",
        f"# 跑法: python3 -m tools.sim_hardware --what race --track {os.path.basename(args.out)}",
        "track_len: " + str(track_len),
        "barrier_remove_sec: 3.0",
        "red_sec: 6.0",
        "visible_m: {" + vis + "}",
        "elements:",
    ]
    for e in elements:
        parts = [f"kind: {e['kind']}", f"s: {e['s']}"]
        if "extra" in e:
            parts.append(f"extra: {e['extra']}")
        if "side" in e:
            parts.append(f"side: {e['side']}")
        lines.append("    - {" + ", ".join(parts) + "}")
    open(args.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"\n已写 {args.out}")
    print(f"试跑: python3 -m tools.sim_hardware --what race --track {os.path.basename(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
