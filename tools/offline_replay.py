#!/usr/bin/env python3
"""离线回放：用录制视频跑完整视觉 + 任务链路，输出逐帧决策 CSV。

    python tools/offline_replay.py --video logs/xxx.mp4 --out replay.csv --autostart

同一段视频两次运行的输出完全一致（不依赖墙钟、不含随机）。
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mission.state_machine import MissionStateMachine, State  # noqa: E402
from vision.pipeline import VisionPipeline  # noqa: E402

import yaml  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="离线回放：视频 -> 检测 -> 任务决策")
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--out", default="replay.csv")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--autostart", action="store_true", help="跳过挡板流程，直接从 CRUISE 开始")
    ap.add_argument("--phase", type=int, default=1,
                    help="autostart 时强制进入的阶段；锥桶回放用 4，停车区用 5")
    ap.add_argument("--crop", type=float, default=None,
                    help="覆盖 config 的 vision.lane_crop_ratio。"
                         "回放**已是 320x240 车载口径**的录像时必须传 1.0，"
                         "否则会二次裁切掉底部 1/4（err std 从 10 涨到 24）。")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    # ⚠ 2026-11-14 修：原来只传了 width/height/lane_half_width_px，
    #    cfg["vision"] 整套（尤其 distance 的 y0/a）没进去 ->
    #    VisionPipeline 的 configure_distance 拿不到参数、退回默认表，
    #    回放里所有 distance_m 都是错的（sp.mp4 实测同一帧真值 2.31m、回放报 4.60m），
    #    锥桶/停车按距离做的判定全部失真。
    vcfg = dict(cfg.get("camera", {}))
    vcfg["lane_half_width_px"] = cfg["control"].get("lane_half_width_px", 96)
    vcfg.update(cfg.get("vision", {}))
    vcfg["debug"] = False              # 回放不存调试图，省磁盘和 CPU
    if args.crop is not None:
        vcfg["lane_crop_ratio"] = float(args.crop)
    pipe = VisionPipeline(vcfg)
    if not getattr(pipe, "distance_calibrated", False):
        print("[WARN] 距离标定未生效，锥桶/停车的距离判据不可信", file=sys.stderr)
    pipe.signal_cfg = cfg.get("signal", {}) or {}
    sm = MissionStateMachine(cfg)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"打不开视频: {args.video}", file=sys.stderr)
        return 2

    dt = 1.0 / max(1.0, args.fps)
    # ⚠ 2026-11-19：仿真时间不能从 0 开始。
    # _park_gate_open() 用 `_t_launch_start <= 0.0` 表示"还没发车"，
    # 仿真的 t=0 正好撞上这个哨兵 -> 全程进不了阶段 5，停车段整段消失
    # （sp.mp4 回放 3106 帧里一次 PARK_APPROACH 都没有）。真实运行时
    # time.monotonic() 不会返回 0，所以只有仿真会踩到。
    t = 1.0
    sm.reset(t)
    if args.autostart:
        sm.state = State.CRUISE
        sm.phase = int(args.phase)
        sm._t_state = t
        sm._t_phase = t
        sm._t_run = t
        # 2026-11-19：autostart 必须同时设发车时刻，否则 _park_gate_open() 里
        # `_t_launch_start <= 0` 恒真 -> 永远进不了阶段 5，回放里停车段整段消失
        # （sp.mp4 全程 3106 帧一次 PARK_APPROACH 都没有，就是这个原因）。
        sm._t_launch_start = t
        print(f"[INFO] autostart: CRUISE / phase={sm.phase}")

    rows = []
    idx = 0
    mode = "AUTO"
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        t += dt
        perce = pipe.process(frame, stamp=t)
        out = sm.step(t, mode, perce)
        dets = ";".join(
            f"{k}@{d.cx:.3f},{d.distance_m:.2f}" for k, d in sorted(perce.detections.items())
        )
        rows.append(
            [
                idx,
                f"{t:.3f}",
                out.state,
                out.mode,
                f"{out.speed_pwm:.0f}",
                f"{out.steer_bias_px:.1f}",
                "" if out.fixed_steer_deg is None else f"{out.fixed_steer_deg:.1f}",
                f"{perce.lane.error_px:.1f}",
                f"{perce.lane.confidence:.2f}",
                int(getattr(sm, "_cone_passes", 0)),
                dets,
                out.note,
            ]
        )
    cap.release()

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t", "state", "mode", "speed", "bias_px", "fixed_steer", "lane_err", "lane_conf", "cone_passes", "dets", "note"])
        w.writerows(rows)

    print(f"已处理 {idx} 帧 -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
