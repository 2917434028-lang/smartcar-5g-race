#!/usr/bin/env python3
"""用现场视频回放整条视觉链路，记录检测结果和推算出的行车轨迹。

和 `sim_hardware.py --what race` 的区别：
  · 那个用的是**假感知**（按位置编造 detections），验证状态机逻辑
  · 这个是**真视觉**——把视频帧喂给 `VisionPipeline.process()`，跑真实的
    OpenCV 检测（巡线 / 横道 / 锥桶 / 挡板 / 红绿灯），能看到阈值到底行不行

轨迹是推算的：视频里没有真实车速，所以用恒定速度假设 + PD 舵角 + 自行车模型积分。
横向偏差直接来自视觉的 `lane.error_px`（这是真实测到的），纵向里程是估的。

用法：
    python3 tools/replay_video.py 视频.mp4
    python3 tools/replay_video.py 视频.mp4 --speed 0.8 --stride 1
    python3 tools/replay_video.py 视频.mp4 --lane-width 0.6 --save-every 30
    python3 tools/replay_video.py 视频.mp4 --limit 300     # 只跑前 300 帧试

输出目录（默认 logs/replay_<时间>/）：
    frames/     每 N 帧一张原图（默认 30 帧存一张）
    debug/      标注帧：车道中心、误差方向、检测框
    track.csv   逐帧数据（时间/帧号/巡线状态/误差/舵角/位置）
    path.png    俯视轨迹图
    report.md   汇总报告
    summary.json 机器可读的汇总
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from control.pd import PDController  # noqa: E402
from vision.pipeline import VisionPipeline  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8")) or {}

# 检测标签 -> 报告里的中文名
LABELS = {
    "crosswalk": "人行横道",
    "barrier": "蓝色挡板",
    "signal_red": "红灯",
    "signal_green": "绿灯",
    "signal_yellow": "黄灯",
    "cone_blue": "蓝锥桶",
    "cone_red": "红锥桶",
    "sign_a": "A 标志",
    "sign_b": "B 标志",
    "arrow_left": "左箭头",
    "arrow_right": "右箭头",
}


def imwrite_unicode(path: str, img) -> bool:
    """cv2.imwrite 在 Windows 下遇到中文路径会静默失败，必须走 imencode + tofile。"""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        try:
            buf.tofile(path)
            return True
        except Exception as exc:
            print(f"!! 写图失败 {path}: {exc}")
    return False


def build_pipeline() -> VisionPipeline:
    vcfg = dict(CFG["camera"])
    vcfg["lane_half_width_px"] = CFG["control"].get("lane_half_width_px", 96.0)
    vcfg.update(CFG.get("vision", {}) or {})
    return VisionPipeline(vcfg)


def build_pd() -> PDController:
    c, v = CFG["control"], CFG["vehicle"]
    return PDController(
        kp=c["kp"], kd=c["kd"], center_deg=c["center_deg"],
        error_limit_px=c["error_limit_px"], steer_rate_deg_s=c["steer_rate_deg_s"],
        steer_min_deg=v["steer_min_deg"], steer_max_deg=v["steer_max_deg"],
    )


def draw_debug(frame: np.ndarray, perce, steer_deg: float, t: float) -> np.ndarray:
    """在原图上画检测框 + 车道误差方向。坐标是归一化的，乘回原图尺寸。"""
    vis = frame.copy()
    h, w = vis.shape[:2]
    lane = perce.lane
    if lane.valid:
        cx = int(lane.center_px / 320.0 * w)
        err = int(lane.error_px / 320.0 * w)
        cv2.line(vis, (cx, h), (cx, int(h * 0.55)), (0, 255, 0), 2)
        cv2.arrowedLine(vis, (cx, int(h * 0.75)), (cx - err, int(h * 0.75)),
                        (0, 255, 255), 2, tipLength=0.2)
        cv2.putText(vis, f"err={lane.error_px:+.0f}px conf={lane.confidence:.2f}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
    else:
        cv2.putText(vis, f"NO LANE ({getattr(lane, 'reason', '')})",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)

    for name, d in perce.detections.items():
        x1 = int((d.cx - d.w / 2) * w)
        y1 = int((d.cy - d.h / 2) * h)
        x2 = int((d.cx + d.w / 2) * w)
        y2 = int((d.cy + d.h / 2) * h)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 255), 2)
        tag = f"{name} {d.distance_m:.1f}m"
        cv2.putText(vis, tag, (x1, max(14, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)

    cv2.putText(vis, f"t={t:6.2f}s steer={steer_deg:5.1f}deg", (8, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    return vis


def draw_path(pts: list, out_path: str, title: str) -> None:
    """俯视轨迹：x 横向，y 纵向里程。没有 matplotlib，用 cv2 画。"""
    W, H, M = 900, 640, 60
    canvas = np.full((H, W, 3), 245, np.uint8)
    if len(pts) < 2:
        cv2.putText(canvas, "no trajectory", (W // 2 - 90, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        imwrite_unicode(out_path, canvas)
        return

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    span_x = max(0.3, x1 - x0)
    span_y = max(0.3, y1 - y0)
    scale = min((W - 2 * M) / span_x, (H - 2 * M) / span_y)

    def m2p(x, y):
        px = int(M + (x - x0) * scale)
        py = int(H - M - (y - y0) * scale)      # y 向上
        return px, py

    # 每米网格
    grid = 1.0 if max(span_x, span_y) < 20 else 5.0
    gx = math.ceil(x0 / grid) * grid
    while gx <= x1:
        cv2.line(canvas, m2p(gx, y0), m2p(gx, y1), (225, 225, 225), 1)
        gx += grid
    gy = math.ceil(y0 / grid) * grid
    while gy <= y1:
        cv2.line(canvas, m2p(x0, gy), m2p(x1, gy), (225, 225, 225), 1)
        gy += grid

    for i in range(1, len(pts)):
        cv2.line(canvas, m2p(*pts[i - 1]), m2p(*pts[i]), (60, 120, 200), 2)
    cv2.circle(canvas, m2p(*pts[0]), 7, (0, 170, 0), -1)
    cv2.circle(canvas, m2p(*pts[-1]), 7, (0, 0, 220), -1)
    cv2.putText(canvas, "start", (m2p(*pts[0])[0] + 8, m2p(*pts[0])[1] + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 0), 1)
    cv2.putText(canvas, "end", (m2p(*pts[-1])[0] + 8, m2p(*pts[-1])[1] + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
    cv2.putText(canvas, title, (M, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
    cv2.putText(canvas, f"grid {grid:g} m   x {span_x:.1f} m   y {span_y:.1f} m",
                (M, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1)
    imwrite_unicode(out_path, canvas)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="现场视频回放：真视觉 + 轨迹记录")
    ap.add_argument("video", help="视频文件路径")
    ap.add_argument("--out", default="", help="输出目录（默认 logs/replay_<时间>）")
    ap.add_argument("--speed", type=float, default=0.8, help="推算车速 m/s（视频里没有真实车速）")
    ap.add_argument("--lane-width", dest="lane_width", type=float, default=0.6,
                    help="一条车道实际宽度 m，用于把像素误差换成米")
    ap.add_argument("--wheelbase", type=float, default=0.30, help="轴距 m")
    ap.add_argument("--stride", type=int, default=1, help="每 N 帧处理一帧（跳帧加速）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 帧（0=全部）")
    ap.add_argument("--save-every", dest="save_every", type=int, default=30,
                    help="每 N 帧存一张原图+调试图（0=不存图）")
    args = ap.parse_args(argv)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"打不开视频: {args.video}")
        return 2
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    outdir = args.out or os.path.join(ROOT, "logs", f"replay_{stamp}")
    fdir = os.path.join(outdir, "frames")
    ddir = os.path.join(outdir, "debug")
    os.makedirs(fdir, exist_ok=True)
    os.makedirs(ddir, exist_ok=True)

    print("=" * 64)
    print(" 视频回放（真视觉链路）")
    print("=" * 64)
    print(f" 视频   {os.path.basename(args.video)}")
    print(f" 规格   {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
          f" @ {fps:.0f} fps，{total} 帧（{total / fps:.1f} s）")
    print(f" 视觉   320x240 处理，lane_algo={CFG['vision'].get('lane_algo', 'rowscan')}"
          f"，ROI 顶 {CFG['vision'].get('track_roi_top', 0.55)}")
    print(f" 假设   车速 {args.speed:.2f} m/s，车道宽 {args.lane_width:.2f} m，"
          f"轴距 {args.wheelbase:.2f} m")
    print(f" 输出   {outdir}")
    print("=" * 64)

    pipe = build_pipeline()
    pd = build_pd()
    dt = args.stride / fps

    x = y = theta = 0.0
    pts = [(0.0, 0.0)]
    rows = []
    det_frames = {k: 0 for k in LABELS}
    for k in LABELS:
        det_frames[k + "__last"] = 0
    valid_n = 0
    errs = []
    steer_deg = float(CFG["control"]["center_deg"])
    t0 = time.perf_counter()

    idx = -1            # 视频帧号
    done = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if args.stride > 1 and idx % args.stride:
            continue
        if args.limit and done >= args.limit:
            break
        done += 1
        t = idx / fps

        perce = pipe.process(frame, t)
        lane = perce.lane
        if lane.valid:
            valid_n += 1
            errs.append(lane.error_px)
            steer_deg = pd.update(lane.error_px, dt)
        else:
            steer_deg = pd.hold(steer_deg, dt)

        for k in perce.detections:
            if k in det_frames:
                det_frames[k] += 1
                if det_frames[k] == 1:
                    det_frames[k + "__first"] = idx
                det_frames[k + "__last"] = idx

        # 横向位置直接取视觉误差：视频里车本来就在动，再用舵角积分一次
        # 等于把同一段运动算了两遍，轨迹会发散。这里 x 就是"车相对车道中心偏了多少米"。
        px2m = args.lane_width / float(CFG["control"].get("lane_width_px", 192) or 192)
        if lane.valid:
            x = lane.error_px * px2m
        y += args.speed * dt                      # 纵向仍是估的
        if len(pts) >= 2:
            dx, dy = x - pts[-1][0], max(1e-6, args.speed * dt)
            theta = math.atan2(dx, dy)
        pts.append((x, y))

        rows.append({
            "frame": idx, "t": round(t, 3), "valid": int(lane.valid),
            "error_px": round(lane.error_px, 1), "conf": round(lane.confidence, 2),
            "reason": getattr(lane, "reason", "") or "",
            "steer_deg": round(steer_deg, 2),
            "x": round(x, 3), "y": round(y, 3), "theta_deg": round(math.degrees(theta), 2),
            "dets": ";".join(sorted(perce.detections)),
        })

        if args.save_every and done % args.save_every == 0:
            imwrite_unicode(os.path.join(fdir, f"f{idx:06d}.jpg"), frame)
            dbg = draw_debug(frame, perce, steer_deg, t)
            imwrite_unicode(os.path.join(ddir, f"d{idx:06d}.jpg"),
                            cv2.resize(dbg, (640, int(640 * dbg.shape[0] / dbg.shape[1]))))

        if done % 100 == 0:
            print(f"  [{done:>5}] t={t:6.1f}s  valid={int(lane.valid)}  "
                  f"err={lane.error_px:+6.1f}  x={x:+5.2f} y={y:5.2f}", flush=True)

    cap.release()
    cost = time.perf_counter() - t0

    # ---------------- 写 csv
    csv_path = os.path.join(outdir, "track.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["frame"])
        w.writeheader()
        w.writerows(rows)

    # ---------------- 轨迹图
    draw_path(pts, os.path.join(outdir, "path.png"),
              f"replay {os.path.basename(args.video)}  v={args.speed:.2f} m/s")

    # ---------------- 统计
    max_dev = max((abs(v) for v in errs), default=0.0)
    rms = math.sqrt(sum(v * v for v in errs) / len(errs)) if errs else 0.0
    px2m = args.lane_width / float(CFG["control"].get("lane_width_px", 192) or 192)
    det_lines = [(LABELS[k], det_frames[k]) for k in LABELS if det_frames[k]]

    summary = {
        "video": os.path.basename(args.video),
        "frames_total": total,
        "frames_processed": len(rows),
        "fps": round(fps, 2),
        "duration_s": round(len(rows) * dt, 2),
        "lane_valid_frames": valid_n,
        "lane_valid_ratio": round(valid_n / max(1, len(rows)), 3),
        "error_px_max_abs": round(max_dev, 1),
        "error_px_rms": round(rms, 1),
        "error_m_max_abs": round(max_dev * px2m, 3),
        "error_m_rms": round(rms * px2m, 3),
        "detections": det_lines,
        "assumed_speed_mps": args.speed,
        "assumed_lane_width_m": args.lane_width,
        "path_length_m": round(args.speed * len(rows) * dt, 2),
        "lateral_span_m": round(max(0, max(pts, key=lambda p: p[0])[0] - min(pts, key=lambda p: p[0])[0]), 2),
        "process_seconds": round(cost, 1),
        "process_fps": round(len(rows) / max(0.01, cost), 1),
        "config": {
            "lane_algo": CFG["vision"].get("lane_algo"),
            "kp": CFG["control"].get("kp"),
            "kd": CFG["control"].get("kd"),
            "track_roi_top": CFG["vision"].get("track_roi_top"),
        },
    }
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ---------------- report
    lines = [
        f"# 视频回放报告",
        "",
        f"- 视频：`{os.path.basename(args.video)}`",
        f"- 处理：{len(rows)} / {total} 帧（{summary['duration_s']:.1f} s，{summary['process_fps']:.1f} fps）",
        f"- 视觉：320x240，`lane_algo={summary['config']['lane_algo']}`，"
        f"`track_roi_top={summary['config']['track_roi_top']}`",
        "",
        "## 巡线",
        "",
        f"| 指标 | 值 |",
        f"|---|---|",
        f"| 有效帧 | {valid_n} / {len(rows)}（{summary['lane_valid_ratio'] * 100:.1f}%） |",
        f"| 误差 RMS | {rms:.1f} px ≈ {summary['error_m_rms']:.3f} m |",
        f"| 误差最大 | {max_dev:.1f} px ≈ {summary['error_m_max_abs']:.3f} m |",
        "",
        "## 检测",
        "",
    ]
    if det_lines:
        # 占画面时间过长的，八成是误检：横道/挡板这类只在路过时出现一两秒
        SUSPECT_RATIO = 0.15
        lines += ["| 目标 | 命中帧数 | 占比 | 首次 | 末次 | 判读 |", "|---|---|---|---|---|---|"]
        # det_lines 里存的是中文名，det_frames 的键是英文 label，这里要转回去，
        # 否则 name+"__first" 永远 KeyError（旧版跑到报告阶段必崩）。
        name2key = {v: k for k, v in LABELS.items()}
        for name, n in det_lines:
            key = name2key.get(name, name)
            r = n / max(1, len(rows))
            fr = int(det_frames.get(key + "__first", 0))
            lr = int(det_frames.get(key + "__last", 0))
            if r > SUSPECT_RATIO:
                verdict = "⚠ 占比过高，疑似误检"
            elif r < 0.01:
                verdict = "零星，可能是噪声"
            else:
                verdict = "正常"
            lines.append(f"| {name} | {n} | {r * 100:.1f}% | {fr} | {lr} | {verdict} |")
        lines += [
            "",
            "> **占比 >15% 基本可以断定是误检。** 横道、挡板、锥桶在一段视频里通常只出现 1~3 秒，",
            "> 占不到 10%。如果某一项长期挂着，去看 `debug/` 里对应时刻的帧，多半是背景色被认成了目标。",
        ]
    else:
        lines.append("**一个目标都没检出。** 先跑 `tools/check_element.py` 看阈值。")

    lines += [
        "",
        "## 推算轨迹",
        "",
        f"- 假设车速 {args.speed:.2f} m/s（视频里没有真实车速，这个数只能估）",
        f"- 行驶距离 ≈ {summary['path_length_m']:.1f} m",
        f"- 横向跨度 ≈ {summary['lateral_span_m']:.1f} m",
        "",
        "轨迹图：`path.png`（绿起红终，网格 1 m）",
        "",
        "## 文件",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `track.csv` | 逐帧：帧号、时间、巡线状态、误差、舵角、坐标 |",
        "| `path.png` | 俯视轨迹 |",
        "| `frames/` | 每 N 帧一张原图（对照用） |",
        "| `debug/` | 标注帧：车道中心、误差箭头、检测框 |",
        "",
        "## 注意",
        "",
        "- **横向偏差是真的**（来自视觉 `lane.error_px`），**纵向里程是估的**（恒定速度假设）",
        "- 横向坐标来自视觉误差（真实），纵向是恒定速度积分（估算）",
        "- 舵角由 PD 算出并记录，但**没有参与轨迹积分**——视频里车本来就在动，",
        "  再用舵角积分一次等于把同一段运动算两遍，轨迹会发散",
        "- 视频里看不到的地方（比如车头下方 1 m）视觉也看不到，这部分误差不会体现",
    ]
    open(os.path.join(outdir, "report.md"), "w", encoding="utf-8").write("\n".join(lines))

    print()
    print("=" * 64)
    print(f" 处理 {len(rows)} 帧，耗时 {cost:.1f}s（{summary['process_fps']:.1f} fps）")
    print(f" 巡线有效 {valid_n}/{len(rows)} = {summary['lane_valid_ratio'] * 100:.1f}%")
    print(f" 误差 RMS {rms:.1f} px ≈ {summary['error_m_rms']:.3f} m，最大 {max_dev:.1f} px")
    if det_lines:
        print(" 检测：" + "，".join(f"{n}×{c}" for n, c in det_lines))
    else:
        print(" 检测：**一个都没有**")
    print(f" 推算里程 {summary['path_length_m']:.1f} m，横向跨度 {summary['lateral_span_m']:.1f} m")
    print("=" * 64)
    print(f" 输出目录: {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
