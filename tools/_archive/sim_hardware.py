#!/usr/bin/env python3
"""硬件 + 赛道仿真：不接树莓派也能把整条链路跑一遍。

三个模式：

    python3 tools/sim_hardware.py --what hw      # IMU 串口 + 4 路 PWM
    python3 tools/sim_hardware.py --what race    # 2D 赛道运动学 + 任务状态机
    python3 tools/sim_hardware.py --what all     # 两个都跑

`hw` 干什么：
    * 用内存串口按 100 Hz 灌维特帧，混入坏校验和、粘包、半帧、断线，
      看解析器能不能重新同步、线程会不会死。
    * 用假 lgpio 记下每次 tx_pwm 的 (引脚, 频率, 占空比)，检查四路是否
      各走各的、有没有谁被写成 0（那就是失信号）。

`race` 干什么：
    * 按赛项二规则铺一条 130 m 的赛道：起点挡板 → 人行横道 → 红绿灯 →
      2 个锥桶（间距 2.5 m）→ 停车区。
    * 自行车模型 + 一阶速度响应，把状态机输出的舵角/油门真的变成位移。
    * 打印每一段的状态、用时、位置，最后给"是否完赛 / 有无罚时"的结论。
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import time
from dataclasses import dataclass

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import MODE_AUTO, Detection, LaneInfo, Perception, SignalState  # noqa: E402
from control.pd import PDController  # noqa: E402
from vision.common import (  # noqa: E402
    configure_distance, distance_from_y, distance_ready, fit_distance_points,
)
from mission.state_machine import MissionStateMachine, State  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))


# ===================================================================== 硬件
def frame(flag: int, vals, bad: bool = False) -> bytes:
    body = struct.pack("<hhh", *list(vals)[:3])
    f = bytearray(b"\x55" + bytes([flag]) + body)
    while len(f) < 10:
        f.append(0)
    s = sum(f[:10]) & 0xFF
    return bytes(f) + bytes([s ^ 0xFF if bad else s])


class MemorySerial:
    """内存串口：按调用次数吐字节，模拟"读得快/慢"和断线。"""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.in_waiting = 64
        self.closed = False

    def read(self, n=1):
        if not self.chunks:
            time.sleep(0.005)
            return b""
        return self.chunks.pop(0)

    def reset_input_buffer(self):
        pass

    def close(self):
        self.closed = True


def sim_hardware() -> int:
    import logging

    for name in ("imu",):
        logging.getLogger(name).setLevel(logging.INFO)

    from common import LatestSlot
    from sensor.imu import ImuReader

    print("=" * 62)
    print(" IMU 串口仿真（100 Hz 帧 + 坏帧 + 粘包 + 半帧）")
    print("=" * 62)

    good = []
    for i in range(200):
        yaw = int(4096 * math.sin(i / 30.0))          # 慢慢摆动
        good.append(frame(0x53, [200, -100, yaw]))
        good.append(frame(0x52, [0, 0, 200]))
        good.append(frame(0x51, [0, 0, 2048]))
    # 每 20 组插一个坏帧和一段垃圾
    chunks = []
    for i in range(0, len(good), 3):
        chunks.append(good[i] + good[i + 1] + good[i + 2])
        if i % 30 == 0:
            chunks.append(frame(0x53, [0, 0, 0], bad=True))
        if i % 60 == 0:
            chunks.append(b"\x00\x11\x55\x22")

    slot = LatestSlot()
    cfg = {"sensor": {"imu": {"enable": True, "port": "/dev/fake", "baud": 9600,
                              "retry_sec": 0.05, "log_every_sec": 0.0}}}
    th = ImuReader(cfg, slot, serial_factory=lambda p, b: MemorySerial(chunks))
    th.start()
    deadline = time.time() + 2.0
    st = None
    while time.time() < deadline:
        st, _, _ = slot.get()
        if st is not None and st.frames >= 500:
            break
        time.sleep(0.02)
    th.stop()
    th.join(timeout=1.0)
    th.close()

    ok = st is not None and st.frames >= 500
    print(f"  有效帧 : {0 if st is None else st.frames}")
    print(f"  坏帧   : {0 if st is None else st.bad_frames}（预期 >0，说明同步重试在工作）")
    print(f"  最新姿态: yaw={0 if st is None else st.yaw:.1f}° "
          f"gyro_z={0 if st is None else st.gyro[2]:.0f}°/s "
          f"acc_z={0 if st is None else st.acc[2]:.2f}g")
    print(f"  结论   : {'PASS' if ok else 'FAIL'}（解析 >=500 帧且线程正常退出）")

    print()
    print("=" * 62)
    print(" PWM 四路仿真（假 lgpio，检查频率/占空比/互不干扰）")
    print("=" * 62)
    import sys as _sys
    import types

    calls = []

    fake = types.ModuleType("lgpio")
    fake.gpiochip_open = lambda chip: 100 + chip
    fake.gpiochip_close = lambda h: 0
    fake.gpio_claim_output = lambda h, pin, lvl=0: 0
    fake.gpio_free = lambda h, pin: 0

    def tx_pwm(h, pin, freq, duty):
        calls.append((pin, freq, duty))
        return 0

    fake.tx_pwm = tx_pwm
    _sys.modules["lgpio"] = fake

    import control.pwm as pwm
    pwm._LGPIO_CHIPS.clear()
    cfg2 = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
    backend = str(cfg2["vehicle"].get("pwm_backend", "lgpio")).lower()

    if backend == "sysfs":
        print("  该 config 用的是 sysfs 硬件 PWM（RK3588 默认），跳过 lgpio 引脚检查")
        ch = pwm.SysfsPwm(0, 0, 50, 1000, dry_run=True)
        ok_us = abs(ch._units_to_ns(73.5) - 1_470_000) < 20_000   # 73.5 unit = 1470 us
        motor = pwm.SysfsPwm(0, 1, 50, 40000, dry_run=True)
        ok_motor = abs(motor._units_to_ns(3180) - 1_590_000) < 1_000
        print(f"  舵机换算 73.5unit -> {ch._units_to_ns(73.5)/1000:.0f}us  {'OK' if ok_us else 'FAIL'}")
        print(f"  电调换算 3180unit -> {motor._units_to_ns(3180)/1000:.0f}us  {'OK' if ok_motor else 'FAIL'}")
        print(f"  结论   : {'PASS' if ok_us and ok_motor else 'FAIL'}（sysfs 占空比换算）")
        return 0 if (ok and ok_us and ok_motor) else 1

    cfg2["vehicle"]["gimbal"]["enable"] = True
    act = pwm.PwmActuator(cfg2, dry_run=False)
    gim = pwm.Gimbal(cfg2, dry_run=False)

    act.set_steer(120.0)                     # 先打到一边（验证范围）
    act.set_steer(float(CFG["control"]["center_deg"]))   # 再回中，最后一条才是稳态值
    act.set_throttle(float(CFG["speed"]["cruise"]))      # 巡航
    act.brake()
    gim.set(1200, 1600)

    def last(pin):
        for p, f, d in reversed(calls):
            if p == pin:
                return f, d
        return None, None

    _mf = float(CFG["vehicle"]["motor_freq"])
    _brake_us = float(CFG["vehicle"]["brake_pwm"]) * 1e6 / _mf / float(CFG["vehicle"]["motor_range"])
    _c = last(12)
    _c_us = (_c[1] / 100.0 * (1e6 / _c[0])) if _c[0] else 0.0
    print(f"  舵机 GPIO12: {_c}   <- ({_c[0]}, {_c[1]:.4f}) = {_c_us:.0f} us 中位")
    print(f"  电调 GPIO13: {last(13)}   <- ({_mf:.0f}, {_brake_us / (1e6 / _mf) * 100:.1f})"
          f" = {_brake_us:.0f} us 刹车")
    print(f"  云台 X 23  : {last(23)}")
    print(f"  云台 Y 22  : {last(22)}")
    pins = {p for p, _, _ in calls}
    print(f"  写过的引脚 : {sorted(pins)}")
    # 频率和刹车脉宽都从 config 推：改 motor_freq / brake_pwm 时这里要跟着对
    _freq_ok = abs(last(13)[0] - _mf) <= 2
    _us_ok = abs(last(13)[1] / 100.0 * (1e6 / _mf) - _brake_us) < 5.0
    ok2 = pins == {12, 13, 22, 23} and _freq_ok and _us_ok
    print(f"  结论   : {'PASS' if ok2 else 'FAIL'}（四路各自独立，没有写到别的脚）")
    act.close(touch_motor=False)
    gim.close()
    return 0 if (ok and ok2) else 1


# ===================================================================== 赛道
@dataclass
class Element:
    kind: str          # barrier / crosswalk / signal / cone / park
    s: float           # 沿赛道的位置（米）
    side: float = 0.0  # 横向偏移（米），锥桶用
    extra: str = ""    # 红灯/绿灯、左/右


TRACK_LEN = 115.0

# ---- 以下全部可由 config.yaml 的 `sim:` 段覆盖 ----
# 真实赛道的元素位置、赛道长度、相机能看多远，每次场地都不一样，
# 所以这些**不允许写死在代码里**，要现场按卷尺量出来的值填。
DEFAULT_ELEMENTS = [
    Element("barrier", 0.8),
    Element("crosswalk", 36.0),
    Element("signal", 62.0, extra="red"),
    Element("cone", 74.0, side=-0.7),
    Element("cone", 76.5, side=+0.7),
    Element("park", 110.0, extra="left"),
]

# 各元素"多远能看见"（米）。取决于标志大小 + 相机分辨率 + 俯仰角，
# 只能现场量：把车摆在离元素 X 米处，看视觉能不能认出来。
DEFAULT_VISIBLE = {
    "barrier": 2.0,
    "crosswalk": 6.0,
    "signal": 3.0,
    "cone": 5.0,
    "park": 12.0,
}


def _sim_cfg() -> dict:
    return (CFG.get("sim", {}) or {})


def load_track(src=None):
    """从 config.yaml 的 sim 段读赛道，读不到才用默认值。
    `src` 传 dict 时直接用它（`--track 文件.yaml` 走这条路）。"""
    global TRACK_LEN, ELEMENTS, VISIBLE, BARRIER_REMOVE_SEC, RED_SEC
    sim = dict(src) if src else _sim_cfg()
    BARRIER_REMOVE_SEC = float(sim.get("barrier_remove_sec", BARRIER_REMOVE_SEC))
    RED_SEC = float(sim.get("red_sec", RED_SEC))
    TRACK_LEN = float(sim.get("track_len", TRACK_LEN))
    raw = sim.get("elements") or []
    els = []
    for e in raw:
        if not e or "kind" not in e or "s" not in e:
            continue
        els.append(Element(
            kind=str(e["kind"]),
            s=float(e["s"]),
            side=float(e.get("side", 0.0)),
            extra=str(e.get("extra", "")),
        ))
    if els:
        ELEMENTS = els
    vis = dict(DEFAULT_VISIBLE)
    for k, v in (sim.get("visible_m", {}) or {}).items():
        vis[str(k)] = float(v)
    VISIBLE = vis
    # 环境变量仍然可以单独压过停车区可见距离（快速试算用）
    if os.environ.get("PARK_VISIBLE_M"):
        VISIBLE["park"] = float(os.environ["PARK_VISIBLE_M"])


ELEMENTS = list(DEFAULT_ELEMENTS)
VISIBLE = dict(DEFAULT_VISIBLE)
BARRIER_REMOVE_SEC = 3.0     # 裁判第几秒把挡板拿走
RED_SEC = 6.0                # 红灯倒计时（规则 3~10 s）



def report_calibration() -> None:
    """把距离标定的三件事分开报清楚：

    1. `distance_points.json` 里攒的实测点（还没写回 config 的）
    2. `config.yaml: vision.distance` 里**当前生效**的模型
    3. 两边是否一致 —— 不一致说明该重新 `--fit --write` 了
    """
    print("-" * 62)
    pts = []
    path = os.path.join(ROOT, "distance_points.json")
    if os.path.exists(path):
        import json as _json

        try:
            pts = _json.load(open(path, encoding="utf-8"))
        except Exception:
            pts = []

    if not pts:
        print(" 距离标定: 没有 distance_points.json（说明还没现场量过）")
    else:
        fit = fit_distance_points(pts)
        if fit is None:
            print(f" 距离标定: json 里有 {len(pts)} 个点，但拟合不出来（y 太接近）")
        else:
            a, y0 = fit
            worst = 0.0
            for y, d in pts:
                pred = a / (y - y0) if y > y0 else float("inf")
                err = (pred - d) / d * 100.0
                worst = max(worst, abs(err))
            print(f" 距离标定(json 实测点 {len(pts)} 个): d = {a:.4f} / (y_norm - {y0:.4f})，"
                  f"最大误差 {worst:.1f}%")
            for y, d in pts:
                pred = a / (y - y0) if y > y0 else float("inf")
                print(f"   y={float(y):.4f}  实测 {float(d):.2f} m  预测 {pred:.2f} m  "
                      f"误差 {(pred - d) / d * 100.0:+.1f}%")

    ok = configure_distance(CFG.get("vision", {}) or {})
    print(" 生效模型(config.yaml: vision.distance):")
    if not ok:
        print("   ! 没有配置 distance 段，用的是内置默认表（多半和这车对不上）")
    else:
        dcfg = (CFG.get("vision", {}) or {}).get("distance", {}) or {}
        print(f"   y0={dcfg.get('y0')}  a={dcfg.get('a')}  max_m={dcfg.get('max_m')}")
        for y in (0.55, 0.50, 0.45, 0.42, 0.40, 0.37, 0.35):
            print(f"   反查 y_norm={y:.2f} -> {distance_from_y(y):.2f} m")
        if pts:
            fit = fit_distance_points(pts)
            if fit:
                a, y0 = fit
                ca = float(dcfg.get("a", 0) or 0)
                cy = float(dcfg.get("y0", 0) or 0)
                if abs(ca - a) > 1e-3 or abs(cy - y0) > 1e-3:
                    print(f"   ! json 实测点拟合出来是 y0={y0:.4f} a={a:.4f}，"
                          f"和 config 里的 y0={cy:.4f} a={ca:.4f} 不一致")
                    print("     要么把 json 的点重新 --fit --write 写回，要么先把 json 删掉。")
    print("-" * 62)


TRACK_FILE = ""


def sim_race(verbose: bool = True) -> int:
    if TRACK_FILE:
        _t = yaml.safe_load(open(TRACK_FILE, encoding="utf-8")) or {}
        load_track(_t)
        print(f" 赛道文件: {TRACK_FILE}")
    else:
        load_track()             # 赛道布局从 config.yaml 的 sim 段读
    report_calibration()
    sm = MissionStateMachine(CFG, audio=None)
    c = CFG["control"]
    v = CFG["vehicle"]
    pd = PDController(
        kp=c["kp"], kd=c["kd"], center_deg=c["center_deg"],
        error_limit_px=c["error_limit_px"], steer_rate_deg_s=c["steer_rate_deg_s"],
        steer_min_deg=v["steer_min_deg"], steer_max_deg=v["steer_max_deg"],
    )

    s, e, theta, v = 0.0, 0.0, 0.0, 0.0
    dt = 0.02
    t = 0.0
    wheelbase = 0.30            # 车模轴距 m
    v_max = 1.05                # 巡航脉宽对应的实测车速（还没量过，先按 1 m/s 估）
    # config 的 motor_range 在 50 Hz 下 1 unit = 0.5 us
    unit_us = 1e6 / float(CFG["vehicle"]["motor_freq"]) / float(CFG["vehicle"]["motor_range"])
    neutral_us = CFG["vehicle"]["neutral_pwm"] * unit_us
    brake_us = CFG["vehicle"]["brake_pwm"] * unit_us
    cruise_us = CFG["speed"]["cruise"] * unit_us
    v_per_us = v_max / max(1.0, cruise_us - neutral_us)

    log = []
    last_state = None
    t_state = 0.0
    penalties = []
    red_until = None
    passed = set()
    finished = False

    print("=" * 62)
    print(f" 赛道仿真：{TRACK_LEN:.0f} m，元素 {len(ELEMENTS)} 个，dt={dt*1000:.0f} ms")
    for _el in ELEMENTS:
        print(f"   {_el.s:6.1f} m  {_el.kind:<10} 可见 {VISIBLE.get(_el.kind, 3.0):4.1f} m  {_el.extra}")
    _ss = [x.s for x in ELEMENTS]
    if _ss != sorted(_ss):
        print("   ! 元素没按距离升序排列，这条仿真结果不可信，先改 config 的 sim.elements")
    if _ss and max(_ss) > TRACK_LEN:
        print(f"   ! 有元素在 {max(_ss):.0f} m，超过 track_len {TRACK_LEN:.0f} m（不影响跑，但距离刻度不对）")
    print("=" * 62)
    print(f"{'t(s)':>7} {'状态':<18} {'s(m)':>7} {'e(m)':>6} {'v(m/s)':>7}  备注")
    print("-" * 62)

    while t < 300.0:
        # ---- 感知：由真实位置生成
        dets = {}
        # 偏右（e>0）=> error_px 为正（任务书语义：正值=车偏右，需要左打舵）
        lane = LaneInfo(valid=True, error_px=e * 320.0, confidence=0.9, center_px=160.0)
        for el in ELEMENTS:
            d = el.s - s
            vis = VISIBLE.get(el.kind, 3.0)
            if el.kind == "crosswalk" and -1.0 < d < vis:
                dets["crosswalk"] = Detection("crosswalk", 0.5, 0.8, 0.7, 0.1, 0.06,
                                              max(0.05, d), 0.9)
            elif el.kind == "signal" and 0.0 < d < vis:
                col = "red" if el.extra == "red" else "green"
                dets[f"signal_{col}"] = Detection(f"signal_{col}", 0.5, 0.35, 0.09, 0.03,
                                                  0.003, max(0.05, d), 0.9)
            elif el.kind == "cone" and 0.2 < d < vis:
                dets[f"cone_blue_{el.side:+.1f}"] = Detection(
                    "cone_blue", 0.5 + el.side / 2.0, 0.8, 0.03, 0.05, 0.001, d, 0.9)
            elif el.kind == "barrier" and 0.0 < d < vis and t < BARRIER_REMOVE_SEC:
                dets["barrier"] = Detection("barrier", 0.5, 0.7, 0.6, 0.5, 0.15, d, 0.9)
            elif el.kind == "park" and 0.0 < d < vis:
                # 停车区入口的**蓝色挡板**（规则 2.2.1）。
                # 车必须停在没有挡板的那一侧：挡板在画面左(cx=0.32) -> 停右边。
                dets["barrier"] = Detection("barrier", 0.32, 0.62, 0.22, 0.20, 0.08, d, 0.9)

        sig_el = next((e for e in ELEMENTS if e.kind == "signal"), None)
        sig = SignalState(state="red" if (sig_el and sig_el.extra == "red") else "green")
        perce = Perception(stamp=t, lane=lane, detections=dets, signal=sig, healthy=True)
        cmd = sm.step(t, MODE_AUTO, perce)

        # ---- 运动学
        throttle_us = neutral_us
        if cmd.mode == 1:
            throttle_us = cmd.speed_pwm * unit_us
        elif cmd.mode == 2:
            throttle_us = brake_us

        if cmd.mode == 2 or throttle_us <= brake_us + 2:
            v_target = 0.0
        else:
            v_target = max(0.0, (throttle_us - neutral_us) * v_per_us)
        v += (v_target - v) * min(1.0, dt / 0.25)

        # 与 ControlThread 一致：PD 吃 lane.error_px + 任务偏置；固定舵角优先
        if cmd.fixed_steer_deg is not None:
            steer_deg = cmd.fixed_steer_deg
        else:
            steer_deg = pd.update(lane.error_px + cmd.steer_bias_px, dt)
        # 舵角 -> 前轮角：舵机 us_per_deg 转成度，再乘机械比（车模约 0.5）
        servo_us_per_deg = float(CFG["vehicle"]["servo_us_per_deg"])
        steer = math.radians((steer_deg - CFG["control"]["center_deg"]) * servo_us_per_deg / 11.1)
        # 舵角 -> 前轮角（11.1 us/deg，满舵 44° 对应约 22° 前轮）
        delta = steer * 0.5
        omega = v * math.tan(delta) / wheelbase
        theta += omega * dt
        s += v * math.cos(theta) * dt
        e += v * math.sin(theta) * dt
        # 车道保持：偏了就往回打（模拟视觉闭环）
        if v > 0.05:
            theta -= e * 1.6 * dt

        # ---- 红灯计时
        # 规则：驶过光电传感器后 3~10 s 随机倒计时，这里用 RED_SEC
        if red_until is None and sm.state == State.SIGNAL_STOP:
            red_until = t + RED_SEC
        if red_until is not None and t > red_until and sig_el and sig_el.extra == "red":
            sig_el.extra = "green"
            print(f"{t:7.2f} {'':<18} {'':>7} {'':>6} {'':>7}  红灯结束 -> 绿灯")

        # ---- 记录
        if sm.state != last_state:
            if last_state is not None:
                el = t - t_state
                if sm.state in (State.CROSSWALK_STOP, State.SIGNAL_STOP):
                    log.append((last_state, el))
            print(f"{t:7.2f} {sm.state.value:<18} {s:7.2f} {e:6.2f} {v:7.2f}  {cmd.note}")
            last_state = sm.state
            t_state = t

        # ---- 结束条件
        if sm.state == State.PARKED or s >= TRACK_LEN:
            finished = True
            print(f"{t:7.2f} {'PARKED/END':<18} {s:7.2f} {e:6.2f} {v:7.2f}  完赛")
            break
        if sm.state == State.ESTOP:
            print(f"{t:7.2f} FAULT  {s:.2f}  异常终止")
            break

        t += dt

    print("-" * 62)
    print(" 汇总")
    print(f"   总用时      : {t:.1f} s")
    print(f"   行驶距离    : {s:.1f} / {TRACK_LEN:.0f} m")
    print(f"   终点横向偏差: {e:+.2f} m")
    for st, dur in log:
        print(f"   {st.value:<18}: {dur:.1f} s")
    cw = [d for st, d in log if st == State.CROSSWALK_STOP]
    if cw:
        verdict = "PASS" if cw[0] >= 10.0 else f"FAIL（只停了 {cw[0]:.1f}s，罚 20s）"
        print(f"   横道停车    : {verdict}")
    print(f"   结论        : {'完赛' if finished else '未完赛'}")

    # 关键规则检查
    problems = []
    if not finished:
        problems.append("没跑到终点")
    if cw and cw[0] < 10.0:
        problems.append("横道不足 10 s")
    if abs(e) > 1.2:
        problems.append(f"终点横向偏差 {e:+.2f} m 偏大")
    if problems:
        print("   需要处理    : " + "；".join(problems))
        return 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="硬件与赛道仿真")
    ap.add_argument("--what", default="all", choices=["hw", "race", "all"])
    ap.add_argument("--track", default="", help="赛道 yaml 文件（覆盖 config.yaml 的 sim 段）")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    global TRACK_FILE
    TRACK_FILE = args.track
    rc = 0
    if args.what in ("hw", "all"):
        rc |= sim_hardware()
        print()
    if args.what in ("race", "all"):
        rc |= sim_race(verbose=not args.quiet)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
