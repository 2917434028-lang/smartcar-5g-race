"""闭环仿真：合成车道 + 指定工程根的视觉管线 + 该工程的 PD + 一阶转向滞后模型。

用来回答"同样初始偏 60px，不同版本/不同限幅能不能把 err 收回来"。

    python tools/sim_closed_loop.py --root <工程根> --clamp 0
    python tools/sim_closed_loop.py --root <工程根> --clamp 25

模型（与 tools/offline_drive_check.virtual_car 一致，参数是假设值）：
    steer = PD(err_meas)
    psi  += (target - psi) * dt/tau ,  target = -g * (steer - center_deg)
    y    += v * sin(psi) * dt
车辆右偏 y>0 时，画面里的车道整体左移 -> lane_frame(shift=-y)。
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import cv2
import numpy as np
import yaml

CUR_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def lane_frame(shift: float = 0.0, w: int = 320, h: int = 240) -> np.ndarray:
    """合成一帧：灰度 110 地面 + 两条透视白线（±110 底，±55 顶）。

    ⚠ 两个坑都踩过：
    ① 背景不能太暗：用 32 时当前管线整帧判 OCCLUDED（暗像素判据），结论全错；
    ② **不能 import tools.offline_drive_check**：它会在模块级 import 当前
       vision.pipeline，于是后面 import 的"旧版"其实是当前版，A/B 变成自己比自己。
    """
    img = np.full((h, w, 3), (110, 110, 110), np.uint8)
    cx = w / 2.0 + shift
    for side in (-1, 1):
        cv2.line(img, (int(cx + side * 110), h - 1),
                 (int(cx + side * 55), int(h * 0.45)), (255, 255, 255), 7)
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--clamp", type=float, default=0.0, help="px，0=不限幅（模拟 10-29）")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--init", type=float, default=60.0)
    a = ap.parse_args()

    sys.path.insert(0, a.root)
    from vision.pipeline import VisionPipeline  # noqa: E402
    from control.pd import PDController  # noqa: E402

    with open(os.path.join(a.root, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    v = dict(cfg.get("camera") or {})
    v.update(cfg.get("vision") or {})
    v["lane_half_width_px"] = float((cfg.get("control") or {}).get("lane_half_width_px", 96))
    v["debug"] = False
    v["lane_crop_ratio"] = 1.0          # 合成帧是 4:3，别套 H65 的 0.75
    v["signal"] = cfg.get("signal") or {}
    v.setdefault("width", 320)
    v.setdefault("height", 240)
    pipe = VisionPipeline(v)

    c, veh = cfg["control"], cfg["vehicle"]
    pd = PDController(
        kp=float(c["kp"]), kd=float(c["kd"]), center_deg=float(c["center_deg"]),
        error_limit_px=float(c.get("error_limit_px", 260.0)),
        steer_rate_deg_s=float(c.get("steer_rate_deg_s", 240.0)),
        steer_min_deg=float(veh["steer_min_deg"]), steer_max_deg=float(veh["steer_max_deg"]),
    )
    center = float(c["center_deg"])

    y, psi, dt = a.init, 0.0, 0.02
    g, tau, speed = 0.012, 0.20, 200.0
    ys, errs, steers, invalid = [], [], [], 0
    clamp_cnt = 0
    for _ in range(a.steps):
        frame = lane_frame(-y)
        p = pipe.process(frame)
        lane = p.lane
        if lane.valid:
            e = float(lane.error_px)
            if a.clamp > 0 and abs(e) > a.clamp:
                e = math.copysign(a.clamp, e)
                clamp_cnt += 1
        else:
            invalid += 1
            e = 0.0
        steer = pd.update(e, dt)
        target = -g * (steer - center)
        psi += (target - psi) * dt / tau
        y += speed * math.sin(psi) * dt
        ys.append(y)
        errs.append(e)
        steers.append(steer)

    tail = max(abs(x) for x in ys[-200:])
    settle = None
    for i in range(len(ys)):
        if all(abs(x) < 5.0 for x in ys[i:]):
            settle = i * dt
            break
    print("\n== %s | clamp=%s" % (a.root, "off" if a.clamp <= 0 else "%.0fpx" % a.clamp))
    print("   引擎: %s   PRED/无效 %d/%d 帧" % (
        getattr(pipe, "last_engine", "ROWSCAN"), invalid, a.steps))
    print("   真偏移 y: 初始 %.0f -> 过冲 %.1f -> 末段最大 %.1f px" % (
        a.init, min(ys), tail))
    print("   收敛到 ±5px 用时: %s s   限幅生效 %d 帧" % (
        "%.2f" % settle if settle is not None else "未收敛", clamp_cnt))
    print("   err_meas: 中位 %+.1f  std %.1f  最大 %.0f" % (
        float(np.median(errs)), float(np.std(errs)), max(abs(x) for x in errs)))
    print("   轨迹(每 100 步): %s" % ", ".join("%+.0f" % ys[i] for i in range(0, a.steps, 100)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
