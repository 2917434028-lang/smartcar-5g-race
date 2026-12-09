#!/usr/bin/env python3
"""闭环误检注入仿真（2026-11-14）。

## 为什么必须做这个，而不是看视频回放

视频回放是**开环**：每一帧 err 都是录制时的真值，你算出任何舵角都不会改变
下一帧的输入。所以"录的视频里偶尔跑偏"只是曲线上的毛刺，跑完就过去了。

实车是**闭环**：err = f(车相对车道的位置)，舵角会改变车的位置，于是

    一次误检 -> 打舵 -> 车头偏转 -> 画面里车道更偏 -> err 更大 -> 再打舵

这个正反馈才是"实车一下输错就把车带跑"的机制。要验证防线，必须把
"车的运动"接进来，让错误的舵角真的改变下一帧的 err。

## 用了哪些真代码 / 哪些是模型

真代码（不是复写）：
  - vision/pipeline.py  VisionPipeline.gate_error()   阶跃门 + EMA
  - control/pd.py       PDController.update/hold      横向 PID
  - control/trust.py    LaneTrustGate.update          信任门 + 自救

模型（**全部是假设值，未实测**，见 PHYS 表）：
  - 一阶舵机响应、自行车运动学、匀速、无滑移、直线车道

对照组 C0/C1 是**按备份文件转写**的旧算法，只作对照，不作为结论依据。

## 用法
  python tools/closed_loop_fault_inject.py -v
"""

from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config  # noqa: E402
from control.pd import PDController  # noqa: E402
from control.trust import LaneTrustGate  # noqa: E402
from vision.pipeline import VisionPipeline  # noqa: E402

# --------------------------------------------------------------------------
# 物理假设值：全部未实测。每条的实车测量方法见 report() 输出的 PHYS 表。
# --------------------------------------------------------------------------
PHYS = {
    "V_mps": 0.9,        # 假设：巡航速度（config speed.cruise=12200 PWM 对应速度未标定）
    "wheelbase_m": 0.30, # 假设：轴距
    "steer_gain": 0.012, # 假设：前轮角/舵角偏离，rad per deg
    "servo_tau_s": 0.20, # 假设：舵机一阶时间常数
    "px_per_m": 192.0,   # 假设：由 vision.lane_half_width_px=96 ↔ 半车道 0.5m 反推
    "lane_width_m": 1.0, # 假设：赛道宽（细则未写进代码，按 1.0m 取）
    "fps_vision": 30.0,
    "hz_control": 50.0,
}

DT_C = 1.0 / PHYS["hz_control"]
DT_V = 1.0 / PHYS["fps_vision"]


def make_pd(cfg, legacy: bool) -> PDController:
    c = cfg["control"]
    return PDController(
        kp=c["kp"], kd=c["kd"], ki=float(c.get("ki", 0.0)),
        dead_px=float(c.get("dead_px", 0.0)),
        i_gate_px=float(c.get("i_gate_px", 45.0)),
        i_lim_deg=float(c.get("i_lim_deg", 4.0)),
        d_alpha=float(c.get("d_alpha", 1.0)),
        dt_ref=float(c.get("dt_ref", 0.02)),
        # legacy=True 表示旧版没有 D 项限幅（d_lim_deg<=0 -> 不限）
        d_lim_deg=0.0 if legacy else float(c.get("d_lim_deg", 3.0)),
        center_deg=c["center_deg"],
        error_limit_px=c["error_limit_px"],
        steer_rate_deg_s=c["steer_rate_deg_s"],
        steer_min_deg=cfg["vehicle"]["steer_min_deg"],
        steer_max_deg=cfg["vehicle"]["steer_max_deg"],
    )


def make_pipe(cfg) -> VisionPipeline:
    v = dict(cfg["camera"])
    v["lane_half_width_px"] = cfg["control"]["lane_half_width_px"]
    v.update(cfg["vision"])
    v["debug"] = False
    return VisionPipeline(v)


class LegacyGate:
    """按 pipeline.py.bak.20261114_1935fix 转写的旧版"限速追随"（仅作对照）。"""

    def __init__(self, cfg):
        v = cfg["vision"]
        self.jump = float(v.get("max_err_jump_px", 25.0))
        self.alpha = float(v.get("err_alpha", 0.25))
        self.deadband = float(v.get("deadband_px", 4.0))
        self.err = 0.0

    def gate_error(self, raw):
        d = raw - self.err
        if abs(d) > self.jump:
            raw = self.err + self.jump * (1.0 if d > 0 else -1.0)
        if abs(raw) < self.deadband:
            raw = 0.0
        self.err += self.alpha * (raw - self.err)
        return self.err, 1.0, "+LIMIT"


def run(cfg, *, use_gate: bool, use_trust: bool, legacy_pd: bool,
        inject_fn, seconds: float = 12.0):
    """跑一次闭环。inject_fn(t) -> (err_offset_px, conf, dual_line) 或 None。"""
    pd = make_pd(cfg, legacy=legacy_pd)
    trust = LaneTrustGate(cfg["control"])
    if use_gate:
        gate = make_pipe(cfg)
        gate.reset_tracker()
    else:
        gate = LegacyGate(cfg) if use_gate is False and legacy_pd else None

    y = 0.0                 # 车相对车道中心的横向位移，>0 = 在右侧
    psi = 0.0               # 航向角，>0 = 车头向左
    steer_act = float(cfg["control"]["center_deg"])  # 舵机实际角（一阶滞后）
    steer_cmd = steer_act
    err_used = 0.0
    conf_used = 1.0
    dual = True
    tag = ""
    v_scale = 1.0      # 信任门给的速度缩放（只降不升）
    v_scale_min = 1.0


    steps = int(seconds / DT_C)
    vp = int(round(PHYS["hz_control"] / PHYS["fps_vision"]))  # 每几个控制周期一帧视觉
    ys = []
    for k in range(steps):
        t = k * DT_C
        # ---- 视觉帧（零阶保持，模拟 LatestSlot）----
        if k % vp == 0:
            err_true = PHYS["px_per_m"] * y
            inj = inject_fn(t)
            off, conf, dual = (0.0, 0.95, True) if inj is None else inj
            err_obs = err_true + off
            if gate is not None:
                err_used, cs, tag = gate.gate_error(err_obs)
                conf_used = conf * cs
            else:
                err_used, conf_used, tag = err_obs, conf, ""
        # ---- 控制 ----
        if use_trust:
            dec = trust.update(err=err_used, conf=conf_used, steer_deg=steer_cmd,
                               dual_line=dual, now=t)
            if dec.force_center:
                steer_cmd = pd.hold(float(cfg["control"]["center_deg"]), DT_C)
            elif dec.kp_scale <= 1e-6:
                steer_cmd = pd.hold(steer_cmd, DT_C)
            else:
                steer_cmd = pd.update(err_used * dec.kp_scale, DT_C)
            v_scale = dec.speed_scale
            v_scale_min = min(v_scale_min, v_scale)
        else:
            steer_cmd = pd.update(err_used, DT_C)

        # ---- 舵机一阶响应 + 自行车运动学（假设值）----
        steer_act += (steer_cmd - steer_act) * DT_C / PHYS["servo_tau_s"]
        delta = PHYS["steer_gain"] * (steer_act - float(cfg["control"]["center_deg"]))
        v_eff = PHYS["V_mps"] * v_scale
        psi += (v_eff / PHYS["wheelbase_m"]) * math.tan(delta) * DT_C
        y -= v_eff * math.sin(psi) * DT_C
        ys.append(y)

    return {
        "ys": ys, "v_scale": v_scale_min,
        "max_abs": max(abs(v) for v in ys),
        "final_abs": abs(ys[-1]),
        "tail_abs": max(abs(v) for v in ys[-50:]),
        "rescues": trust.rescue_count,
        "diverged": abs(ys[-1]) > 0.30,
        "tag": tag,
    }


# --------------------------------------------------------------------- 场景
def scen_one_frame(t):
    """单帧误检 +60px（反光/阴影被当成线）。"""
    return (60.0, 0.95, True) if 2.0 <= t < 2.0 + DT_V * 1.5 else None


def scen_three_frames(t):
    """连续 3 帧误检 +60px。"""
    return (60.0, 0.95, True) if 2.0 <= t < 2.0 + DT_V * 3.5 else None


def scen_single_line(t):
    """单线补全跳变：5 帧 err +45px 且置信度 0.35、非双线。"""
    return (45.0, 0.35, False) if 2.0 <= t < 2.0 + DT_V * 5.5 else None


def scen_stuck(t):
    """持续误检 1.5s +55px（一直认错线，最恶劣）。"""
    return (55.0, 0.60, True) if 2.0 <= t < 3.5 else None


SCENARIOS = [
    ("单帧 +60px", scen_one_frame),
    ("连续 3 帧 +60px", scen_three_frames),
    ("单线补全 +45px(conf .35)", scen_single_line),
    ("持续 1.5s +55px", scen_stuck),
]

CASES = [
    ("C0 裸奔(无门+无信任门+D不限)", dict(use_gate=False, use_trust=False, legacy_pd=True)),
    ("C1 旧版(限速追随+D不限)", dict(use_gate=False, use_trust=False, legacy_pd=True)),
    ("C2 当前(阶跃门+信任门+D限幅)", dict(use_gate=True, use_trust=True, legacy_pd=False)),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    cfg = load_config(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "config.yaml"))

    print("=" * 92)
    print("闭环误检注入仿真 —— 只验证逻辑与时序，不验证物理与符号")
    print("=" * 92)
    print(f"{'场景':26s} {'方案':30s} {'最大|y|':>9s} {'末段|y|':>8s} {'降速':>5s} {'自救':>4s}  判定")
    print("-" * 92)
    rows = []
    for sname, fn in SCENARIOS:
        for cname, kw in CASES:
            # C0 与 C1 在旧 gate 上等价（C0 本意是"完全无门"），这里 C0 用无限速
            if cname.startswith("C0"):
                gate = None
                r = run_bare(cfg, fn)
            else:
                r = run(cfg, inject_fn=fn, **kw)
            verdict = "发散" if r["diverged"] else ("回正" if r["tail_abs"] < 0.05 else "有残差")
            print(f"{sname:26s} {cname:30s} {r['max_abs']*100:8.1f}cm "
                  f"{r['tail_abs']*100:7.1f}cm {r.get('v_scale',1.0):5.2f} {r['rescues']:4d}  {verdict}")
            rows.append((sname, cname, r))
        print("-" * 92)

    if a.verbose:
        print("\nPHYS 假设值（全部未实测）:")
        for k, v in PHYS.items():
            print(f"  {k:14s} = {v}")
    return 0


def run_bare(cfg, inject_fn, seconds: float = 12.0):
    """完全无门：err 直接进 PD，不做任何限速/信任处理。"""
    pd = make_pd(cfg, legacy=True)
    y = psi = 0.0
    steer_act = steer_cmd = float(cfg["control"]["center_deg"])
    err = 0.0
    steps = int(seconds / DT_C)
    vp = int(round(PHYS["hz_control"] / PHYS["fps_vision"]))
    ys = []
    for k in range(steps):
        t = k * DT_C
        if k % vp == 0:
            inj = inject_fn(t)
            off = 0.0 if inj is None else inj[0]
            err = PHYS["px_per_m"] * y + off
        steer_cmd = pd.update(err, DT_C)
        steer_act += (steer_cmd - steer_act) * DT_C / PHYS["servo_tau_s"]
        delta = PHYS["steer_gain"] * (steer_act - float(cfg["control"]["center_deg"]))
        psi += (PHYS["V_mps"] / PHYS["wheelbase_m"]) * math.tan(delta) * DT_C
        y -= PHYS["V_mps"] * math.sin(psi) * DT_C
        ys.append(y)
    return {
        "ys": ys, "max_abs": max(abs(v) for v in ys), "final_abs": abs(ys[-1]),
        "tail_abs": max(abs(v) for v in ys[-50:]),
        "rescues": 0, "diverged": abs(ys[-1]) > 0.30, "tag": "", "v_scale": 1.0,
    }


if __name__ == "__main__":
    raise SystemExit(main())
