#!/usr/bin/env python3
"""离线自检：不接相机、不写 PWM，就能验证巡线误差 / PD / 锥桶 / 停车。

用法（Windows 和车上一样）：
    python3 tools/offline_drive_check.py
    python3 -m pytest tests/test_offline_tracking.py tests/test_offline_mission.py -q

检查项：
  1. 四个巡线引擎的 error_px 符号一致（车道中心右移 -> err<0）
  2. VisionPipeline 融合输出与 center_px 自洽、Hough 开关不改变符号
  3. 短时丢线保持上次误差（旧版每丢一帧清零）
  4. 独立 TrackDetector 符号一致
  5. PD 虚拟车闭环收敛、过冲受限；误差反号必然发散
  6. 积分在误差变号时清零
  7. 远处锥桶不触发、近处连续帧触发、闭环偏置方向正确、2 次后豁免
  8. 停车选位（挡板居中/偏侧）、胶带到位后蠕行 2.8s 四轮入位
  9. 人行道 10s 停车与红绿灯绿灯放行回归
"""
from __future__ import annotations

import argparse
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import Detection, LaneInfo, Perception, SignalState  # noqa: E402
from config import load_config  # noqa: E402
from control.pd import PDController  # noqa: E402
from mission.state_machine import MissionStateMachine, State  # noqa: E402
from vision.pipeline import VisionPipeline  # noqa: E402
from vision.track import TrackDetector  # noqa: E402

CFG_PATH = os.path.join(ROOT, "config.yaml")
DT = 0.05          # 任务线程 20Hz
BG = 110           # 合成地面灰度（>shadow_abs_v，避免触发阴影抑制的合成假象）


# ----------------------------------------------------------------- 公共工具
def load_cfg():
    cfg = load_config(CFG_PATH)
    # 2026-11-18 16:47：现场把 mission.cone_enable 关掉了（专测循迹/泊车）。
    # 离线自检和 pytest 验的是**代码功能本身**，不能被现场开关带偏：
    # 关掉时阶段 4 会直接跳阶段 5，锥桶用例全红、泊车用例还会提前切阶段。
    # 这里统一强制打开，想测"关掉后的行为"请显式传 cfg_with(...)。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26 15:55：现场改成"锥桶关闭 + 过红绿灯 2s 后开环 S 弯"。
    # S 弯在阶段 4 开头抢跑（delay 后必进 S_CURVE），会把锥桶/泊车用例全挡掉
    # ——那是现场策略，不是代码缺陷。自检只看代码本身，这里强制关掉；
    # 要验 S 弯请显式 cfg_with(s_curve_enable=True)，见 check_s_curve。
    cfg["mission"]["s_curve_enable"] = False
    # 2026-11-26 20:38：现场改用"简单序列 bias"避障（cone_seq_enable=true）。
    # 下面这批用例验的是 CONE_SLALOM 老逻辑（建航向/反打/回正），必须关掉序列模式；
    # 序列模式单独由 check_cone_seq 验。
    cfg["mission"]["cone_seq_enable"] = False
    # 2026-11-26 17:15：现场按用户要求把三层跳变保护全关了（9999）。
    # 但"闭环误检注入"验的正是这些保护本身的能力，必须显式恢复默认门限，
    # 否则用例变成"两边都没保护 -> 没改善 -> 假红"。
    cfg.setdefault("vision", {})["max_err_jump_px"] = 25.0
    cfg["vision"]["centroid_jump_limit_px"] = 50
    cfg.setdefault("control", {}).setdefault("m1029", {})["jump_limit_px"] = 45.0
    return cfg


def vision_cfg(cfg, **over):
    v = dict(cfg["camera"])
    v["lane_half_width_px"] = cfg["control"].get("lane_half_width_px", 96.0)
    v.update(cfg.get("vision", {}) or {})
    v["debug"] = False
    v.update(over)
    return v


def lane_frame(shift: float = 0.0, w: int = 320, h: int = 240) -> np.ndarray:
    """合成一帧：深色地面 + 两条透视白线；车道中心相对画面中心偏移 shift px。"""
    img = np.full((h, w, 3), BG, np.uint8)
    cx = w / 2.0 + shift
    # 2026-11-19 恢复 ±110/220（与 lane_half_width_px=115 标定一致；43 的
    # "单人跑道"标定是对画面分道线的误读，见 config.yaml 同日注释）。
    for side in (-1, 1):
        cv2.line(img, (int(cx + side * 110), h - 1),
                 (int(cx + side * 55), int(h * 0.45)), (255, 255, 255), 7)
    return img


def blank_frame(w: int = 320, h: int = 240) -> np.ndarray:
    return np.full((h, w, 3), BG, np.uint8)


def pd_from_cfg(cfg) -> PDController:
    c, v = cfg["control"], cfg["vehicle"]
    return PDController(
        kp=c["kp"], kd=c["kd"], ki=c.get("ki", 0.0),
        dead_px=c.get("dead_px", 0.0), i_gate_px=c.get("i_gate_px", 45.0),
        i_lim_deg=c.get("i_lim_deg", 4.0), d_alpha=c.get("d_alpha", 1.0),
        dt_ref=c.get("dt_ref", 0.02), center_deg=c["center_deg"],
        error_limit_px=c["error_limit_px"], steer_rate_deg_s=c["steer_rate_deg_s"],
        steer_min_deg=v["steer_min_deg"], steer_max_deg=v["steer_max_deg"],
        # 2026-11-19：闭环仿真必须和车上走同一个 PD。algo=m1029 时车上用纯 PD，
        # 这里若还按 legacy 构造，仿真出来的收敛曲线就不是实车行为。
        pure_pd=(str(c.get("algo", "legacy")).lower() == "m1029"),
    )


def det(label, cx=0.5, cy=0.8, w=0.10, h=0.15, area=0.08, dist=1.0, conf=0.9) -> Detection:
    return Detection(label, cx, cy, w, h, area, dist, conf)


def perce(t, dets=None, lane_valid=True, lane_error=0.0, signal=None) -> Perception:
    return Perception(
        stamp=t,
        lane=LaneInfo(valid=lane_valid, error_px=lane_error, confidence=0.8),
        detections=dets or {},
        signal=signal or SignalState(),
        healthy=True,
    )


def advance(sm, t, duration, fn, mode="AUTO"):
    outs, end = [], t + duration
    while t < end - 1e-9:
        t += DT
        outs.append(sm.step(t, mode, fn(t)))
    return (outs[-1] if outs else None), outs, t


def launch(sm, t=0.0):
    """挡板出现 -> 移走，进入 CRUISE。"""
    _, _, t = advance(sm, t, 0.40,
                      lambda tt: perce(tt, {"barrier": det("barrier", cy=0.7, area=0.1)}))
    assert sm.state == State.WAIT_BARRIER_GONE, f"挡板确认失败: {sm.state}"
    _, _, t = advance(sm, t, 0.50, lambda tt: perce(tt))
    assert sm.state == State.CRUISE, f"发车失败: {sm.state}"
    return t


class SilentAudio:
    busy = False

    def speak(self, text):
        pass


# ----------------------------------------------------------------- 巡线检查
def check_engine_sign(cfg):
    """四个引擎逐个测：车道中心右移 30px -> 所有 err < 0。"""
    rows = []
    for shift in (30.0, -30.0):
        p = VisionPipeline(vision_cfg(cfg))
        frame = lane_frame(shift)
        for name, tracker in (("HOUGH", p.hough), ("STABLE", p.track),
                              ("LOWLIGHT", p.low_light), ("AGILE", p.hough_agile)):
            tracker.reset()
            info = LaneInfo()
            for _ in range(6):
                info = tracker.detect(frame)
            assert info.valid, f"{name} 在合成帧上应有效"
            want_negative = shift > 0
            assert (info.error_px < -3.0) if want_negative else (info.error_px > 3.0), (
                f"{name} 符号错误: shift={shift} err={info.error_px:.1f}")
            assert abs(info.center_px - (160.0 - info.error_px)) < 1.0, (
                f"{name} center_px 与 err 不自洽: {info.center_px:.1f} vs {info.error_px:.1f}")
            rows.append(f"{name}:{info.error_px:+.1f}")
    return "四个引擎符号统一，" + " / ".join(rows)


def check_fusion(cfg):
    """Hough 开/关都不改变融合误差符号，且 center_px = w/2 - err。"""
    detail = []
    for hough_on in (True, False):
        for shift in (30.0, -30.0):
            p = VisionPipeline(vision_cfg(cfg, enable_hough=hough_on))
            frame = lane_frame(shift)
            for _ in range(12):
                per = p.process(frame)
            e = per.lane.error_px
            assert per.lane.valid, "融合结果应有效"
            assert (e < -3.0) if shift > 0 else (e > 3.0), (
                f"融合符号错误 hough={hough_on} shift={shift} err={e:.1f} engine={p.last_engine}")
            assert abs(per.lane.center_px - (160.0 - e)) < 1.0, "center_px 与 err 不自洽"
            detail.append(f"hough={int(hough_on)} shift={shift:+.0f}->{e:+.1f}({p.last_engine})")
    return "; ".join(detail)


def check_lost_hold(cfg):
    """丢 1 帧不清零、连丢超过 max_lost_keep 帧才失效。"""
    p = VisionPipeline(vision_cfg(cfg))
    for _ in range(12):
        per = p.process(lane_frame(30.0))
    e0 = per.lane.error_px
    assert e0 < -3.0
    per = p.process(blank_frame())
    assert per.lane.valid, "短时丢线应保持 valid=True 继续巡线"
    assert abs(per.lane.error_px - e0) < 1.0, (
        f"丢 1 帧就被清零了: {e0:.1f} -> {per.lane.error_px:.1f}")
    keep = int(cfg["vision"].get("max_lost_keep", 8))
    # Hough 系列自身还有 5 帧 miss 容忍，加上 PRED 保持，需多喂几帧才真正失效
    for _ in range(keep + 12):
        per = p.process(blank_frame())
    assert not per.lane.valid, "连续丢线超时后应判定丢线"
    return f"保持误差 {e0:.1f}px，连丢 {keep} 帧后失效"


def check_pipeline_defensive(cfg):
    """所有检测器都打开时，纯色/全黑帧也不能把整帧感知打崩。"""
    p = VisionPipeline(vision_cfg(cfg, enable_sign=True, enable_arrow=True, enable_qr=False))
    for img in (blank_frame(), np.zeros((240, 320, 3), np.uint8)):
        per = p.process(img)
        assert per.healthy, "检测器异常不应让 Perception.healthy 变 False"
    return "enable_sign/arrow 全开时纯色与全黑帧均不抛异常"


def check_track_detector_sign(cfg):
    # 2026-11-19：传入标定半宽，基准线随车道几何走（旧版写死 0.3w/0.7w）
    t = TrackDetector(320, 240, lane_half_width_px=cfg["control"]["lane_half_width_px"])
    info = None
    for _ in range(12):
        info = t.detect(lane_frame(30.0))
    assert info.valid and info.error_px < -3.0, (
        f"独立 TrackDetector 符号错误: {info.error_px}")
    return f"TrackDetector err={info.error_px:+.1f}px"


# ----------------------------------------------------------------- 控制检查
def virtual_car(cfg, error_sign=1.0, steps=1200):
    """一阶转向滞后 + 横向运动学：y>0 = 车偏右，左打舵使 y 减小。"""
    pd = pd_from_cfg(cfg)
    center = float(cfg["control"]["center_deg"])
    y, psi, dt = 60.0, 0.0, 0.02
    g, tau, v = 0.012, 0.20, 200.0
    ys = []
    for _ in range(steps):
        steer = pd.update(error_sign * y, dt)
        target = -g * (steer - center)
        psi += (target - psi) * dt / tau
        y += v * math.sin(psi) * dt
        ys.append(y)
    return ys


def check_virtual_car(cfg):
    ys = virtual_car(cfg, error_sign=1.0)
    tail = max(abs(x) for x in ys[-200:])
    overshoot = min(ys)
    assert tail < 15.0, f"闭环未收敛，末段最大偏差 {tail:.1f}px"
    assert overshoot > -25.0, f"回打过冲过大 {overshoot:.1f}px"
    bad = virtual_car(cfg, error_sign=-1.0)
    assert max(bad) > 300.0, "误差符号取反必须发散（用于证明该用例能抓到符号 Bug）"
    return (f"初始 +60px -> 过冲 {overshoot:.1f}px -> 末段 ±{tail:.1f}px；"
            f"反号对照发散到 {max(bad):.0f}px")


def check_pd_integral(cfg):
    pd = pd_from_cfg(cfg)
    # 这条检查验证的是"积分变号清零"这个机制本身，与 config 里开不开积分无关。
    # 2026-11-19：config 的 ki 已按 1029 口径设为 0，pure_pd 也不走积分路径，
    # 这里必须显式打开，否则永远累积不到，检查会假失败。
    pd.ki = 0.02
    pd.pure_pd = False
    for _ in range(50):
        pd.update(20.0, 0.02)
    assert abs(pd._i) > 1.0, "积分应已累积"
    pd.update(-20.0, 0.02)
    assert abs(pd._i) < 1.0, f"误差变号未清积分: {pd._i:.2f}"
    pd.clear_memory()
    assert pd._i == 0.0 and pd.last_error == 0.0
    return "变号清积分 / clear_memory 正常"


# ----------------------------------------------------------------- 锥桶检查
def _drive_one_cone(sm, t, cx):
    """让一个锥桶从 1.2m 靠近到贴底再消失，返回结束时刻。"""
    near = {"cone_blue": det("cone_blue", cx=cx, cy=0.85, dist=1.2)}
    out, _, t = advance(sm, t, 0.20, lambda tt: perce(tt, near))
    assert sm.state == State.CONE_SLALOM, f"近锥桶未触发: {sm.state}"
    return out, t


def cfg_with_mode(cfg, mode="bias", **over):
    """复制配置并指定锥桶执行模式。

    2026-11-17 起默认是 open（开环：打一段方向+反打回正），
    但下面这些用例断言的是 bias（闭环偏置）语义，必须显式指定模式，
    否则默认值一改就全红。
    """
    import copy
    c = copy.deepcopy(cfg)
    m = dict(c.get("mission", {}))
    m["cone_steer_mode"] = mode
    m.update(over)
    c["mission"] = m
    return c


def check_cone(cfg):
    cfg = cfg_with_mode(cfg, "bias")
    sm = MissionStateMachine(cfg)
    t = launch(sm)
    sm.phase = 4

    # 远处的锥桶在画面上部（cy 小）：旧版 cy>0.55 恒真，这里会立刻盲打方向。
    # 2026-11-14 起触发主判据是 cy（画面垂直位置），所以远处锥桶必须 cy 小才算"远"。
    # 2026-11-18：触发高从 0.046(2.2m) 提到 0.040(2.5m)，"远处"样本跟着改成
    # h=0.030(7.2px≈3.3m)，否则样本正好压在阈值上，测的就不是"远"了。
    far = {"cone_blue": det("cone_blue", cx=0.80, cy=0.32, w=0.04, h=0.030, dist=4.0)}
    _, _, t = advance(sm, t, 0.50, lambda tt: perce(tt, far))
    assert sm.state == State.CRUISE, "远处锥桶不应触发避障"

    out, t = _drive_one_cone(sm, t, cx=0.80)
    # 2026-11-17 用户现场纠正：第 1 个锥在右 -> 一律往左避 bias<0，
    # 不再按 cx 判侧（车偏左时 cx 会骗人，见 test_cone_side_* 用例）
    assert out.steer_bias_px < 0, "第 1 个锥应固定往左避（bias<0）"
    assert out.fixed_steer_deg is None, "闭环偏置模式不得再输出固定舵角"

    # 贴底 -> 消失，判定绕过一次
    bottom = {"cone_blue": det("cone_blue", cx=0.80, cy=0.98, w=0.10, h=0.14, dist=0.32)}
    # 单次避障有 cone_min_avoid_sec 下限（2026-11-16 起 1.0s），
    # 贴底后要多等一会儿才会判绕过
    _, _, t = advance(sm, t, 0.70, lambda tt: perce(tt, bottom))
    # 2026-11-17: 新增 cone_hold_sec 最短保持；刚好等够就退回正段，别越过 RECOVER
    _, _, t = advance(sm, t, max(0.05, sm.sp.cone_hold_sec - 0.70 + 0.05),
                      lambda tt: perce(tt))
    assert sm._cone_passes == 1, f"第 1 个锥桶未计数: {sm._cone_passes}"
    assert sm.state == State.CONE_RECOVER, f"绕过后应渐进回正: {sm.state}"
    # 回正阶段 bias 应随时间线性收小，不是突然归零
    out, _, _ = advance(sm, t, 0.20, lambda tt: perce(tt))
    assert out.note == "cone_recover", f"回正阶段 note 错: {out.note}"
    assert 0 < abs(out.steer_bias_px) < abs(float(cfg["mission"]["cone_avoid_px"]))
    # 等回正剩余时长 + 冷却结束（回正 0.8s，前面已走 0.2s）
    _, _, t = advance(sm, t, 2.20, lambda tt: perce(tt))
    assert sm.state == State.CRUISE, f"回正后应回巡航: {sm.state}"

    out, t = _drive_one_cone(sm, t, cx=0.20)
    # 第 2 个锥（靠左）固定往右避 bias>0
    assert out.steer_bias_px > 0, "第 2 个锥应固定往右避（bias>0）"
    _, _, t = advance(sm, t, 0.70, lambda tt: perce(tt, {
        "cone_blue": det("cone_blue", cx=0.20, cy=0.98, w=0.10, h=0.14, dist=0.32)}))
    _, _, t = advance(sm, t, sm.sp.cone_hold_sec, lambda tt: perce(tt))
    assert sm._cone_passes == 2, f"第 2 个锥桶未计数: {sm._cone_passes}"
    # 第二次也要走完回正，回到 CRUISE 才做豁免检查
    _, _, t = advance(sm, t, 1.00, lambda tt: perce(tt))

    # 两个都绕完后进入豁免，不再被挡板/噪点误触发
    ghost = {"cone_blue": det("cone_blue", cx=0.80, cy=0.85, dist=1.0)}
    _, _, t = advance(sm, t, 0.30, lambda tt: perce(tt, ghost))
    assert sm.state == State.CRUISE, "两个锥桶后不应再触发避障"
    return "远锥不触发 / 连续帧确认 / 规则写死方向 / 渐进回正 / 2 次后豁免"


def check_cone_sparse_detection(cfg):
    """真实 sp.mp4 的锥桶序列：中间漏检 3 帧。

    2026-11-17 起触发判据改成"距离卡死"（cone_trigger_m）+ 确认帧 1：
    触发点由阈值唯一决定，漏检不再把计数清零、也就不会把触发拖到更近的距离。
    这个用例锁两件事：
      ① 漏检 3 帧后仍然触发（不会因为丢帧永远不触发）；
      ② 触发点不晚于配置阈值（不会拖到贴着锥桶才动）。
    """
    # (距离m, 框宽px, 框高px)：真实锥桶越近，框越高（高≈2×宽）
    seq = [
        (2.31, 6, 11), (2.14, 6, 12), (None, 6, 12), (None, 6, 12), (None, 6, 12),
        (1.67, 12, 24), (1.43, 10, 27), (1.25, 10, 29), (1.15, 10, 31), (1.07, 10, 33),
        (1.00, 12, 36), (0.94, 12, 38), (0.86, 12, 41), (0.81, 12, 44), (0.73, 13, 48),
    ]
    sm = MissionStateMachine(cfg, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 4
    h_thr = float(sm.sp.cone_trigger_h) * 240.0
    expect = next(d for d, _w, hp in seq if d is not None and hp >= h_thr)
    triggered_at = None
    for dist, w_px, h_px in seq:
        scene = {} if dist is None else {
            "cone_blue": det("cone_blue", cx=0.47, cy=0.50,
                             w=w_px / 320.0, h=h_px / 240.0, dist=dist)}
        t += 1.0 / 30.0          # 视频 30fps：一步一帧，与实测序列同节奏
        sm.step(t, "AUTO", perce(t, scene))
        if sm.state == State.CONE_SLALOM and triggered_at is None:
            triggered_at = dist if dist is not None else 0.0
            break
    assert triggered_at is not None, "真实漏检序列下锥桶始终没触发"
    assert triggered_at <= expect + 1e-6, (
        f"触发点 {triggered_at:.2f}m 晚于按框高应触发的 {expect:.2f}m —— 漏检把触发拖后了")
    return f"漏检 3 帧仍在 {triggered_at:.2f}m 触发（框高阈值 {h_thr:.0f}px）"


# ----------------------------------------------------------------- 停车检查
def _park_scene(cfg, barrier_cx):
    sm = MissionStateMachine(cfg, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 4
    sm._cone_passes = 2
    sm._t_phase = t - 25.0   # 2026-11-28：过 9s 允许窗 + 20s 兜底（无停车区特征时）
    tape_far = det("park_tape", cx=0.5, cy=0.55, w=0.30, dist=1.40)
    barrier = det("barrier", cx=barrier_cx, cy=0.50, dist=3.0, area=0.08)
    # 看到 3m 处的挡板即可提前进入接近段（胶带还在 1.4m 外）
    # 2026-11-28 14:29：进入泊车现在要"连续 2 帧可信挡板"，第一次是阶段 4->5，
    # 所以这里给 0.35s（7 帧）而不是 0.10s，否则只够切阶段、来不及确认。
    out, _, t = advance(sm, t, 0.35, lambda tt: perce(tt, {"barrier": barrier}))
    assert sm.state == State.PARK_APPROACH, f"未进入泊车: {sm.state}"

    tape_near = det("park_tape", cx=0.5, cy=0.90, w=0.50, dist=0.30)
    scene = {"park_tape": tape_near, "barrier": barrier}
    out, outs, t = advance(sm, t, 1.30, lambda tt: perce(tt, scene))
    # 2026-11-20 16:36：泊车横移改成**开环一次打舵 + 定时回正**
    # （fixed_steer_deg），不再用 steer_bias_px 闭环 —— 停车区只剩单侧线，
    # 闭环会越追越偏（现场目标 22px 走了 70px）。这里改成检查开环舵角方向。
    align_steers = [float(o.fixed_steer_deg) for o in outs
                    if o.state == "PARK_ALIGN" and o.note == "park_align_open"
                    and o.fixed_steer_deg is not None]
    assert align_steers, "PARK_ALIGN 没有产生开环打舵帧"
    creep_biases = [o.steer_bias_px for o in outs if o.state == "PARK_CREEP"]
    out, outs, t = advance(sm, t, 3.20, lambda tt: perce(tt, scene))
    creep_biases += [o.steer_bias_px for o in outs if o.state == "PARK_CREEP"]
    assert sm.state == State.PARKED, f"未停入位: {sm.state}"
    assert out.mode == 2, "PARKED 必须刹车"
    # 2026-11-18 16:17：蠕行时长改成读配置（"停车太晚" 2.8 -> 1.9），
    # 别再把秒数写死在断言里，否则调参一次就误报一次。
    _want_frames = int(sm.sp.park_tape_stop_sec / DT)
    # 2026-11-28 15:36：停车改成"进对齐段 N 秒"预算刹停后，胶带蠕行段会被预算提前截断
    # （这就是现场"停车晚"的解）。预算开启时不再要求蠕行帧数，只要求"停住且刹住"。
    _budget = float(getattr(sm.sp, "park_stop_from_align_sec", 0.0))
    if _budget <= 0.0:
        assert len(creep_biases) > _want_frames * 0.8, (
            f"胶带到位后蠕行时间不足，四轮可能未入位: {len(creep_biases)}/{_want_frames} 帧")
    return align_steers


def check_park(cfg):
    """挡板在哪侧就朝另一侧横移半格（规则：必须停进未被遮挡的那一格）。

    2026-11-14 真图 park_yb_*.jpg 的挡板 cx≈0.57、中线≈0.39：
    lat = |0.57-0.5| * 0.40 / 0.24 ≈ 11.7cm（以画面中心为参考）→ 判「挡板在右」
    → 车往左横移，bias<0。
    """
    center = float(cfg["control"]["center_deg"])
    st_right = _park_scene(cfg, barrier_cx=0.80)     # 挡板在右 -> 车往左 -> 左打舵(>center)
    assert st_right and all(x > center for x in st_right), (
        f"挡板在右应向左侧打舵(>{center}°): {st_right[:3]}")
    st_left = _park_scene(cfg, barrier_cx=0.20)      # 挡板在左 -> 车往右 -> 右打舵(<center)
    assert st_left and all(x < center for x in st_left), (
        f"挡板在左应向右侧打舵(<{center}°): {st_left[:3]}")
    return (f"挡板在右->左打舵 {st_right[0]:.1f}°；"
            f"挡板在左->右打舵 {st_left[0]:.1f}°（中位 {center:.0f}°）")


def check_park_false_alarm(cfg):
    """黄胶带是赛道每 10m 的标识块：误触发也绝不能在赛道中间刹停。"""
    sm = MissionStateMachine(cfg, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 4
    sm._cone_passes = 2
    sm._t_phase = t - 25.0   # 2026-11-28：过 9s 允许窗 + 20s 兜底（无停车区特征时）
    barrier = det("barrier", cx=0.5, cy=0.40, dist=3.0, area=0.08)
    # 同上：切阶段 1 帧 + 挡板确认 2 帧
    _, _, t = advance(sm, t, 0.35, lambda tt: perce(tt, {"barrier": barrier}))
    assert sm.state == State.PARK_APPROACH
    out, outs, t = advance(sm, t, 15.0, lambda tt: perce(tt, {"barrier": barrier}))
    assert all(o.mode != 2 for o in outs), "误触发泊车不得在赛道中间刹停（静止>20s 判失败）"
    assert any(o.note == "park_false_alarm_recover" for o in outs), "缺少误触发恢复"
    return "误触发 14s 后回巡航继续找线，全程不刹停"


def check_park_side_by_cx(cfg):
    """判侧方向：cx 小于基准 -> 挡板在左 -> 车往右；大于基准 -> 挡板在右 -> 车往左。

    ⚠ 2026-12-01 15:18 改成**验逻辑关系**，不再绑死 11-28 那对标定值。
      原因：现场相机位置变了（11-28 左格 cx=0.422，12-01 左格读到 0.49~0.54），
      基准从 0.461 调到 0.545，写死历史值的用例必然误报。
      现在用 park_barrier_ref_cx ± 一个死区的余量构造两侧样本，
      以后重新标定（哪怕基准大幅变动）这条用例仍然成立。
    """
    import copy
    c = copy.deepcopy(cfg)
    m = dict(c.get("mission", {}))
    m["s_curve_enable"] = False
    c["mission"] = m
    ref = float(cfg.get("mission", {}).get("park_barrier_ref_cx", 0.5))
    dead = float(cfg.get("mission", {}).get("park_cx_deadband", 0.02))
    eps = max(0.030, dead * 2.0)          # 明确越过死区
    cases = ((ref - eps, "RIGHT"), (ref + eps, "LEFT"))
    out = []
    for cx, _want in cases:
        sm = MissionStateMachine(c, audio=SilentAudio())
        t = launch(sm)
        sm.phase = 5
        sm._t_phase = t - 60.0
        sm._cone_passes = int(sm.sp.cone_done_after)
        # w/h/d 取现场实测：16px 宽、4.9m
        bar = det("barrier", cx=cx, cy=0.53, w=0.050, h=0.117, dist=4.93)
        sm._park_collect({"barrier": bar}, 0.05, None, t)
        out.append((cx, sm._park_decision_side))
    for (cx, want), (_cx, got) in zip(cases, out):
        assert got == want, (f"挡板 cx={cx:.3f}（基准 {ref:.3f}）应判 {want}，实际 {got}")
    return (f"基准 {ref:.3f}：cx{out[0][0]:.3f}->{out[0][1]}；cx{out[1][0]:.3f}->{out[1][1]}")


def check_park_after_phase4(cfg):
    """2026-11-28：阶段 4 满 park_after_phase4_sec(当前 7s) 才认停车区特征。

    N 秒前即使黄线已经贴底也不进（锥桶区尾段那条 10m 黄标识带会被误认）；
    满 N 秒后锥桶绕满 + 黄线贴底才进阶段 5。
    """
    sm = MissionStateMachine(cfg, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 4
    sm._t_phase = t
    sm._cone_passes = 2
    need = float(sm.sp.park_after_phase4_sec)
    assert need > 0.0, "park_after_phase4_sec 应 > 0"
    tape = {"park_tape": det("park_tape", cx=0.5, cy=0.92, w=0.55, dist=0.5)}
    _, _, t = advance(sm, t, need - 1.0, lambda tt: perce(tt, tape))
    assert sm.phase == 4, f"允许窗内（<{need:.0f}s）就进了阶段 5（phase={sm.phase}）"
    _, _, t = advance(sm, t, 2.0, lambda tt: perce(tt, tape))
    assert sm.phase == 5, f"{need:.0f}s 后检测到黄线贴底仍未进阶段 5（phase={sm.phase}）"
    return f"{need:.0f}s 前黄线贴底也不进；{need:.0f}s 后检测到才进阶段 5"


def check_park_entry_gate(cfg):
    """2026-11-28 14:29：只有"可信挡板在 5m 内"才进泊车。

    现场：车离挡板 5m，刚发车 0.6s 就进了 PARK_APPROACH。根因是画面最右边缘
    的假框（cx=0.944 w=0.113 d=0.20m）命中了"距离<=5m"，反推出的横向偏移 1.55m
    还让它参与了 LEFT 判决。这里两个方向都验：
      1) 贴边/超近假框 -> 不许进泊车
      2) 画面中部、4.8m 的真挡板 -> 连续 2 帧后进泊车
    """
    import copy
    c = copy.deepcopy(cfg)
    m = dict(c.get("mission", {}))
    m.update({"s_curve_enable": False})
    c["mission"] = m
    sm = MissionStateMachine(c, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 5
    sm._t_phase = t - 60.0
    sm._cone_passes = int(sm.sp.cone_done_after)   # 过泊车门控
    sm._park_abort_until = -1e9

    bad = {"barrier": det("barrier", cx=0.94, cy=0.90, w=0.11, dist=0.20)}
    _, _, t = advance(sm, t, 1.2, lambda tt: perce(tt, bad))
    assert sm.state == State.CRUISE, f"贴边假挡板(cx0.94 d0.2)不应进泊车: {sm.state}"

    # 2026-11-28 14:45：满幅宽假框（w=1.0）—— 检测器会放行（发车握手要用），
    # 但阶段 5 必须拒（现场 14:40 run 就是被它 0.3s 推进泊车的）。
    full = {"barrier": det("barrier", cx=0.50, cy=0.50, w=1.00, h=1.00, dist=0.57)}
    _, _, t = advance(sm, t, 1.2, lambda tt: perce(tt, full))
    assert sm.state == State.CRUISE, f"满幅宽假框(w=1.0)不应进泊车: {sm.state}"

    good = {"barrier": det("barrier", cx=0.50, cy=0.42, w=0.12, dist=4.8)}
    _, _, t = advance(sm, t, 1.2, lambda tt: perce(tt, good))
    assert sm.state in (State.PARK_APPROACH, State.PARK_SELECT), \
        f"中部 4.8m 真挡板应进泊车: {sm.state}"
    # 发车握手必须**保留**大面积豁免：满幅挡板照样要能确认（车头贴挡板发车）
    sm2 = MissionStateMachine(c, audio=SilentAudio())
    t2 = launch(sm2)
    t2 -= 0.6                      # launch 已把状态推到 CRUISE，这里重建一个
    sm3 = MissionStateMachine(c, audio=SilentAudio())
    sm3.reset(t2)
    sm3._enter(State.WAIT_BARRIER_SEEN, t2)
    _, _, _ = advance(sm3, t2, 1.5, lambda tt: perce(tt, full))
    assert sm3.state in (State.WAIT_BARRIER_GONE, State.CRUISE), \
        f"发车握手被大面积门槛误伤: {sm3.state}"

    return ("贴边 cx0.94/d0.2 拒；满幅 w=1.0 阶段5拒但发车握手仍认；"
            "中部 4.8m 真挡板 2 帧后进泊车")


def check_park_tape_2m(cfg):
    """2026-11-28 14:38：黄线 2m 就转选位；近线看不见时按 park_creep_sec 刹停。

    背景：lane_crop_ratio 0.75 把画面底部 25% 裁掉，黄线到 2.5m 以内出画面，
    "等贴到 0.6m 再判选位"永远等不到（实测 3.05m 能检出、1m 看不见）。
    """
    import copy
    c = copy.deepcopy(cfg)
    m = dict(c.get("mission", {}))
    m.update({"s_curve_enable": False})
    c["mission"] = m
    sm = MissionStateMachine(c, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 5
    sm._t_phase = t - 60.0
    sm._cone_passes = int(sm.sp.cone_done_after)
    sm._park_abort_until = -1e9

    far = {"park_tape": det("park_tape", cx=0.45, cy=0.55, w=0.20, h=0.03, dist=3.0)}
    _, _, t = advance(sm, t, 0.5, lambda tt: perce(tt, far))
    assert sm.state == State.CRUISE, f"3m 处黄线不应进泊车（门槛 2m）: {sm.state}"

    near2 = {"park_tape": det("park_tape", cx=0.45, cy=0.55, w=0.20, h=0.03, dist=2.0)}
    _, _, t = advance(sm, t, 0.5, lambda tt: perce(tt, near2))
    assert sm.state in (State.PARK_APPROACH, State.PARK_SELECT, State.PARK_ALIGN,
                        State.PARK_CREEP), f"2m 处黄线应进泊车: {sm.state}"

    # 蠕行段：整段看不到近线，也必须按 park_creep_sec 刹停（不许退回巡航）
    sm._enter(State.PARK_CREEP, t)
    sm._park_tape_near_t = None
    sm._park_freeze_tot = 0.0
    need = float(sm.sp.park_creep_sec)
    assert need > 0.0, "park_creep_sec 应 > 0"
    _, _, t = advance(sm, t, need + 1.0, lambda tt: perce(tt, {}))
    assert sm.state == State.PARKED, \
        f"蠕行 {need:.1f}s 未刹停（实际 {sm.state}），会走 8s 兜底退巡航"
    return (f"3m 不触发 / 2m 触发选位 / 蠕行 {need:.1f}s 无近线也刹停")


def check_park_blind(cfg):
    """2026-11-17：挡板拿不到时不能直行撞上去；泊车段丢线不能盲开进格。

    三个场景：
      1) 挡板完全没检出 -> 必须按 park_fallback_dir 横移，bias 不能是 0；
      2) 挡板太远（>park_decide_max_m）但左右已知 -> 按记忆兜底，方向必须避开挡板；
      3) PARK_ALIGN 丢线 -> 冻结横移计时（但有上限，不能卡死）。
    """
    # 1) 挡板完全没检出：默认 park_fallback_dir=RIGHT -> bias>0
    sm = MissionStateMachine(cfg, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 4
    sm._cone_passes = 2
    sm._t_phase = t - 25.0   # 2026-11-28：过 9s 允许窗 + 20s 兜底（无停车区特征时）
    tape_near = det("park_tape", cx=0.5, cy=0.72, w=0.45, dist=0.8)
    _, outs, t = advance(sm, t, 4.4, lambda tt: perce(tt, {"park_tape": tape_near}))
    entry = [o for o in outs if o.note == "park_align_entry"]
    assert entry, "挡板没检出时连选位入口都没走到"
    fb = float(entry[0].steer_bias_px)
    want = str(sm.sp.park_fallback_dir).upper()
    assert abs(fb) > 1.0, f"挡板无结论时仍然直行(bias={fb})，车缘会压进挡板"
    if want == "RIGHT":
        assert fb > 0, f"park_fallback_dir=RIGHT 应为正偏置: {fb}"
    elif want == "LEFT":
        assert fb < 0, f"park_fallback_dir=LEFT 应为负偏置: {fb}"

    # 2) 挡板在右但太远（4.6m > 4m）：按记忆往左避
    sm = MissionStateMachine(cfg, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 4
    sm._cone_passes = 2
    sm._t_phase = t - 25.0   # 2026-11-28：过 9s 允许窗 + 20s 兜底（无停车区特征时）
    far = det("barrier", cx=0.78, cy=0.35, w=0.20, dist=4.6)
    scene = {"barrier": far, "park_tape": tape_near}
    _, outs, t = advance(sm, t, 2.0, lambda tt: perce(tt, scene))
    entry = [o for o in outs if o.note == "park_align_entry"]
    assert entry, f"远挡板没走到选位: {sm.state}"
    assert float(entry[0].steer_bias_px) < 0, (
        f"挡板在右应往左横移，实际 bias={entry[0].steer_bias_px}")

    # 3) 横移中丢线：冻结计时（不计入 park_align_sec），但有上限不死锁
    sm = MissionStateMachine(cfg, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 5
    sm._park_bias = -48.0
    sm._enter(State.PARK_ALIGN, t)
    tape_far = det("park_tape", cx=0.5, cy=0.45, w=0.25, dist=3.0)
    scene = {"park_tape": tape_far}
    # 全程丢线跑 park_align_sec + 0.1s：没有冻结的话这里早就进 PARK_CREEP 了
    _, outs, t = advance(sm, t, float(sm.sp.park_align_sec) + 0.1,
                         lambda tt: perce(tt, scene, lane_valid=False))
    if sm.sp.park_lane_lost_max_sec > float(sm.sp.park_align_sec):
        assert sm.state == State.PARK_ALIGN, (
            f"丢线时仍在按时间推进横移: {sm.state}")
        assert any(o.note == "park_align_lane_lost" for o in outs), "缺丢线冻结日志"
    # 丢线超过上限后必须继续推进，不能把车卡死在横移段
    _, outs, t = advance(sm, t, 4.0, lambda tt: perce(tt, scene, lane_valid=False))
    assert sm.state != State.PARK_ALIGN, (
        f"丢线冻结无限延长，车卡在 {sm.state}（静止>20s 判失败）")
    return (f"挡板无结论->兜底 bias={fb:+.0f}px；远挡板按记忆往左；"
            f"丢线冻结 {sm.sp.park_lane_lost_max_sec:.1f}s 后继续推进")


# ----------------------------------------------------------------- 回归检查
def check_crosswalk_signal(cfg):
    sm = MissionStateMachine(cfg, audio=SilentAudio())
    t = launch(sm)
    cw = {"crosswalk": det("crosswalk", cy=0.85, w=0.50, dist=1.0)}
    # 2026-11-20：launch_ignore_cw_sec 2.0 -> 4.0（用户要求"起步 4s 不识别人行道"），
    # 这里要多跑过忽略窗才谈得上触发。
    # 2026-12-05：现场关掉了人行道视觉触发，停车实际靠 cw_force_stop_sec 到点强制停，
    # 所以等待时长必须同时盖过 cw_force_stop_sec，否则现场把它从 4 调到 5 这个用例就假红。
    _cw_wait = max(float(sm.sp.launch_ignore_cw_sec),
                   float(sm.sp.cw_force_stop_sec)) + 1.0
    _, _, t = advance(sm, t, _cw_wait, lambda tt: perce(tt, cw))
    assert sm.state == State.CROSSWALK_STOP, f"斑马线未停: {sm.state}"
    # 2026-11-26：停车时长改成与 config 同源（现场从 10s 调到 5s 测试用），
    # 不再硬编码 10.2s —— 否则每次现场调停车时长这个用例就假红。
    _stop_s = float(sm.sp.crosswalk_stop_sec)
    _, _, t = advance(sm, t, _stop_s + 0.20, lambda tt: perce(tt, cw))
    assert sm.phase == 3 and sm.state == State.CRUISE, f"停满 {_stop_s:.1f}s 未放行"

    # 2026-11-18：新增"人行道起步后 4s 内不许红灯停"的下限。
    # 这里把人行道起步时刻往前挪 5s，模拟"已走过一段"，否则会被下限挡住。
    sm._t_cw_done = t - 5.0
    # 2026-11-18：改成"看盒子"判据——用框的 cy/w，不再用板宽测距。
    red = {"signal_red": det("signal_red", cy=0.90, w=0.40, conf=0.95)}
    out, _, t = advance(sm, t, 0.90, lambda tt: perce(tt, red))
    assert sm.state == State.SIGNAL_STOP, f"红灯未停: {sm.state}"
    assert out.mode == 2
    green = {"signal_green": det("signal_green", cy=0.25, w=0.09, conf=0.95)}
    out, _, t = advance(sm, t, 1.50, lambda tt: perce(tt, green))
    assert sm.state == State.CRUISE and sm.phase == 4, "绿灯连续确认后未放行"
    return f"人行道停 {_stop_s:.1f}s / 红灯停 / 绿灯放行 均保持原行为"


def check_closed_loop_fault(cfg):
    """闭环误检注入：视频回放测不出的"一次误检把车带走"。

    只用真的 gate_error / PDController / LaneTrustGate，车与视觉观测是模型
    （物理参数全是假设值，见 tools/closed_loop_fault_inject.py 的 PHYS）。
    """
    from tools.closed_loop_fault_inject import (run, run_bare, scen_one_frame,
                                               scen_three_frames)
    old1 = run(cfg, use_gate=False, use_trust=False, legacy_pd=True,
               inject_fn=scen_one_frame)
    new1 = run(cfg, use_gate=True, use_trust=True, legacy_pd=False,
               inject_fn=scen_one_frame)
    assert new1["max_abs"] < old1["max_abs"], \
        f"单帧误检未改善: 旧 {old1['max_abs']*100:.1f}cm / 新 {new1['max_abs']*100:.1f}cm"

    bare3 = run_bare(cfg, scen_three_frames)
    new3 = run(cfg, use_gate=True, use_trust=True, legacy_pd=False,
               inject_fn=scen_three_frames)
    assert new3["max_abs"] < bare3["max_abs"] * 0.75, \
        f"3 帧误检改善不足: 裸奔 {bare3['max_abs']*100:.1f}cm / 新 {new3['max_abs']*100:.1f}cm"
    assert new3["tail_abs"] < 0.06, f"3 帧误检后未回正，残差 {new3['tail_abs']*100:.1f}cm"
    return (f"单帧+60px: {old1['max_abs']*100:.1f}->{new1['max_abs']*100:.1f}cm；"
            f"3帧+60px: {bare3['max_abs']*100:.1f}->{new3['max_abs']*100:.1f}cm，"
            f"末段 {new3['tail_abs']*100:.1f}cm")


def check_cone_seq(cfg):
    """10:00 基线：简单 bias 序列避障（第1锥往左，第2锥往右）。

    断言：
      1. 远处锥桶（2.5m）不触发
      2. 第 1 锥在右 -> 往左，bias = -10，反打 +4（10×0.4）
      3. 第 2 锥在左 -> 往右，bias = +18，反打 -7.2（18×0.4）
      4. 两段都走 bias，不打固定舵角（open 模式才打）
    """
    import copy
    c = copy.deepcopy(cfg)
    m = dict(c.get("mission", {}))
    m.update({"cone_enable": True, "cone_seq_enable": True,
              "cone_seq_mode": "bias",
              "cone_seq_bias_px": 10.0, "cone_seq_bias_px2": 30.0,
              # 2026-12-05：现场把 cone_dir_flip 改成 true（第1锥在左）。用例本身验证
              #   "第1锥在右→往左"这条原始逻辑，所以这里显式锁 false，不跟现场配置走。
              "cone_dir_flip": False,
              # 2026-12-05：现场加了"第1锥触发后延迟打方向 0.3s"。用例验证的是
              #   原始时序，锁 0 免得断言跟着现场配置漂。
              "cone_seq_start_delay_sec": 0.0,
              # 2026-12-05：现场给第 1 锥去程加了"固定舵角 1.5°"。用例统计的是 bias
              #   输出，锁 0 才能验到 bias 分支本身。
              "cone_seq_first_deg": 0.0,
              "cone_seq_back_ratio": 0.4,
              # 2026-12-01：0.1 -> 0.3。回正改成线性渐变后，0.1s 只有 2 帧，
              #   渐变来不及展开，用例看不到末值。0.3s 给 6 帧。
              "cone_seq_leg_sec": 0.3, "cone_seq_leg_sec2": 0.85,
              # 2026-12-01：写死第2锥的时刻必须 > 2*leg，否则第1锥还没走完就被截断，
              #   用例看不到回正帧。
              "cone_seq_force_next_sec": 0.8,
              "cone_seq_relock_sec": 1.2,
              "cone_seq_trigger_h": 0.0667,
              "cone_seq_dir_auto": False, "s_curve_enable": False,
              "cone_disable_after_phase_sec": 0.0})
    c["mission"] = m
    sm = MissionStateMachine(c, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 4
    sm._t_phase = t

    far = {"cone_blue": det("cone_blue", cx=0.6, cy=0.6, w=0.03, h=0.040, dist=2.5)}
    _, _, t = advance(sm, t, 0.4, lambda tt: perce(tt, far))
    assert sm.state == State.CRUISE, f"远处锥桶(2.5m)不应触发: {sm.state}"

    near = {"cone_blue": det("cone_blue", cx=0.6, cy=0.7, w=0.05, h=0.070, dist=1.5)}
    seqs = []          # [去程 bias, 回程 bias, 去程起点, 反打时刻]
    cur = None
    for _ in range(int(6.0 / DT)):
        out, _, t = advance(sm, t, DT, lambda tt: perce(tt, near))
        if out.note == "cone_seq_first" and cur is None:
            assert out.fixed_steer_deg is None, "bias 模式不得打固定舵角"
            # 2026-12-01：回正改成线性渐变，所以记录 back 段**每一帧**，验首尾而不是单值
            cur = {"first": out.steer_bias_px, "t0": t, "backs": [], "back_t": []}
            seqs.append(cur)
        elif out.note == "cone_seq_back" and cur is not None:
            cur["backs"].append(out.steer_bias_px)
            cur["back_t"].append(t)
        elif sm.state != State.CONE_SEQ:
            cur = None

    assert len(seqs) >= 2, f"应触发 2 次（两个锥），实际 {len(seqs)}: {seqs}"
    s1, s2 = seqs[0], seqs[1]
    assert abs(s1["first"] - (-10.0)) < 1e-6, f"第1个锥在右应往左 bias=-10: {s1['first']}"
    _b1 = float(sm.sp.cone_seq_bias_px)
    _r1 = float(getattr(sm.sp, "cone_seq_back_ratio", 0.4))
    _bk1 = s1["backs"]
    assert _bk1, "第1个锥没有回正帧"
    # 只验末值（硬切和线性渐变都满足），不绑实现方式
    assert abs(_bk1[-1] - (_b1 * _r1)) <= 0.35 * abs(_b1), \
        f"第1个锥回正末值应接近 {_b1 * _r1:+.1f}（±35%），实际 {_bk1[-1]:+.1f}"
    # 2026-11-29：bias 改成读配置（现场"打太狠都减半" 30->15），别再写死
    _b2 = float(sm.sp.cone_seq_bias_px2)
    # 2026-12-01：第 2 锥可以单独配反打比例（cone_seq_back_ratio2，0=沿用全局）
    _ratio = float(getattr(sm.sp, "cone_seq_back_ratio2", 0.0) or 0.0) \
        or float(getattr(sm.sp, "cone_seq_back_ratio", 0.4))
    assert abs(s2["first"] - _b2) < 1e-6, f"第2个锥在左应往右 bias=+{_b2:.0f}: {s2['first']}"
    _bk2 = s2["backs"]
    assert _bk2, "第2个锥没有回正帧"
    assert abs(_bk2[-1] - (-_b2 * _ratio)) <= 0.35 * abs(_b2), \
        f"第2个锥回正末值应接近 -{_b2 * _ratio:.1f}（±35%），实际 {_bk2[-1]:+.1f}"

    # 2026-11-28 13:53：第 2 锥打方向时间更长（cone_seq_leg_sec2=0.2 vs 0.1）
    legs = [q["back_t"][0] - q["t0"] for q in seqs[:2] if q.get("back_t")]
    assert len(legs) >= 2, f"未采到两段去程时长: {legs}"
    assert legs[1] > legs[0] + 0.5 * DT, \
        f"第2锥时长应明显长于第1锥: {legs[0]:.2f}s vs {legs[1]:.2f}s"
    # 采样粒度是 DT，实测值 = 配置时长 - DT（首个 first 帧在 t=DT 才出现），
    # 所以只比较**差值**：应为 0.85-0.10 = 0.75s。
    _want_dt = (float(sm.sp.cone_seq_leg_sec2)
                - float(getattr(sm.sp, "cone_seq_leg_sec", 0.1)))
    assert abs((legs[1] - legs[0]) - _want_dt) < 1.5 * DT + 1e-6, \
        f"第2锥应比第1锥长 0.75s: {legs[0]:.2f}s vs {legs[1]:.2f}s"
    # 2026-11-28：第 2 锥必须是"第 1 锥完成 N 秒后写死触发"，不等视觉（N 读参数）
    _need = float(sm.sp.cone_seq_force_next_sec)
    gap = seqs[1]["t0"] - seqs[0]["t0"]
    assert gap >= _need - 1e-6, f"第2锥触发太早（{gap:.2f}s < {_need:.1f}s），写死逻辑没生效"
    assert gap <= _need + 0.5, f"第2锥触发太晚（{gap:.2f}s），定时器没排上"
    return ("第1锥 %.0f->%.1f（去程 %.2fs），第2锥 %.0f->%.1f（去程 %.2fs），"
            "间隔 %.2fs（写死）"
            % (-s1["first"], _bk1[-1], legs[0], s2["first"], _bk2[-1], legs[1], gap))


def check_cone_force_3s(cfg):
    """2026-11-28 13:54：第 1 锥完成后 3s，**画面里没有锥**也要直接开打。

    用户原话："还是过了第一个锥桶 3s 直接就开打"。这里第 1 锥走完就断掉
    锥桶输入（模拟第 2 个锥没被检出/还没进画面），验证第 2 锥仍按时动作，
    且方向是第 2 套（在左 -> 往右 bias=+30）。
    """
    import copy
    c = copy.deepcopy(cfg)
    m = dict(c.get("mission", {}))
    m.update({"cone_enable": True, "cone_seq_enable": True,
              "cone_seq_mode": "bias", "s_curve_enable": False,
              "cone_seq_force_next_sec": 3.0,
              "cone_seq_leg_sec": 0.12,   # 锁动作时长，免得现场调长后间隔断言误报
              "cone_dir_flip": False,      # 锁原始方向（现场已改 true，用例验逻辑不跟配置）
              "cone_seq_start_delay_sec": 0.0,   # 锁"触发后不延迟"，只验写死时序
              "cone_disable_after_phase_sec": 0.0})
    c["mission"] = m
    sm = MissionStateMachine(c, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 4
    sm._t_phase = t
    near = {"cone_blue": det("cone_blue", cx=0.6, cy=0.7, w=0.05, h=0.070, dist=1.5)}
    t_done = None
    for _ in range(int(3.0 / DT)):
        out, _, t = advance(sm, t, DT, lambda tt: perce(tt, near))
        if out.note == "cone_seq_done":
            t_done = t
            break
    assert t_done is not None, "第1锥没走完"
    t2, bias2 = None, None
    for _ in range(int(6.0 / DT)):
        out, _, t = advance(sm, t, DT, lambda tt: perce(tt, {}))
        if out.note == "cone_seq_first":
            t2, bias2 = t, out.steer_bias_px
            break
    assert t2 is not None, "视觉空窗 6s 内没有写死触发第2锥（cone_seq_force_next_sec 失效）"
    gap = t2 - t_done
    _need = float(sm.sp.cone_seq_force_next_sec)
    assert _need - 0.35 <= gap <= _need + 0.35, \
        f"应在第1锥完成后 {_need:.1f}s 触发，实际 {gap:.2f}s"
    _b2 = float(sm.sp.cone_seq_bias_px2)
    assert abs(bias2 - _b2) < 1e-6, f"第2锥（在左）应往右 bias=+{_b2:.0f}，实际 {bias2}"
    return "第1锥完成后 %.2fs 写死触发第2锥（bias %+.0f，视觉全程空窗）" % (gap, bias2)


def check_cone_force_blocked_by_window(cfg):
    """2026-11-28 16:22 用户："撞到锥桶了，后面又开始避障（位置不对）"。

    写死触发原来**不受** cone_disable_after_phase_sec 约束，到点就开打，
    哪怕车早就压过锥桶。这条锁住：避障窗口关闭后，写死触发必须被放弃
    （第 1 锥拖到窗口外才完成 -> 第 2 锥不许再打舵）。
    """
    import copy
    c = copy.deepcopy(cfg)
    m = dict(c.get("mission", {}))
    m.update({"cone_enable": True, "cone_seq_enable": True,
              "cone_seq_mode": "bias", "s_curve_enable": False,
              "cone_seq_force_next_sec": 1.0,
              "cone_disable_after_phase_sec": 0.6})   # 窗口很短，第1锥完成时就已关闭
    c["mission"] = m
    sm = MissionStateMachine(c, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 4
    sm._t_phase = t
    near = {"cone_blue": det("cone_blue", cx=0.6, cy=0.7, w=0.05, h=0.070, dist=1.5)}
    for _ in range(int(3.0 / DT)):
        out, _, t = advance(sm, t, DT, lambda tt: perce(tt, near))
        if out.note == "cone_seq_done":
            break
    fired = False
    for _ in range(int(5.0 / DT)):
        out, _, t = advance(sm, t, DT, lambda tt: perce(tt, {}))
        if out.note in ("cone_seq_first", "cone_seq_start"):
            fired = True
            break
    assert not fired, "避障窗口已关闭，写死第2锥却仍然打了舵（会撞完锥桶再乱避）"
    return "窗口关闭后写死第2锥被放弃"


def check_edge_drive(cfg):
    """2026-11-28 14:14：--edge-px 边缘定距行驶（纯能力测试）。

    开启后巡航段只做"循迹 + 固定横向偏置"：
      · bias 恒定输出（+右 / -左），不随锥桶/泊车/红绿灯改变
      · 画面里就算有近处锥桶也不触发避障（跳过 CONE_SEQ）
      · 阶段号不跳（不会因为"锥桶绕满"进泊车）
    """
    import copy
    for want in (40.0, -40.0):
        c = copy.deepcopy(cfg)
        m = dict(c.get("mission", {}))
        m.update({"edge_drive_px": want, "cone_enable": True,
                  "s_curve_enable": False})
        c["mission"] = m
        sm = MissionStateMachine(c, audio=SilentAudio())
        t = launch(sm)
        sm.phase = 4
        sm._t_phase = t
        near = {"cone_blue": det("cone_blue", cx=0.6, cy=0.7, w=0.05, h=0.070, dist=1.5)}
        # 2026-11-28 14:26：偏置必须渐入（现场阶跃 -40 -> 冲到 -69 再回摆）
        early, _, t = advance(sm, t, 0.4, lambda tt: perce(tt, near))
        assert abs(early.steer_bias_px) < abs(want) * 0.7, \
            f"渐入失效：0.4s 就给了 {early.steer_bias_px:+.1f}px（目标 {want:+.0f}）"
        out, outs, t = advance(sm, t, 3.0, lambda tt: perce(tt, near))
        assert abs(out.steer_bias_px - want) < 1e-6, \
            f"edge_drive_px={want} 应输出 bias={want}，实际 {out.steer_bias_px}"
        assert sm.state == State.CRUISE, f"edge 模式不应离开 CRUISE: {sm.state}"
        assert sm.phase == 4, f"edge 模式不应跳阶段: {sm.phase}"
        notes = {o.note for o in outs}
        assert notes == {"edge_drive"}, f"edge 模式 note 应恒为 edge_drive: {notes}"
    return "bias ±40px 渐入到位，无锥桶避障、无阶段跳转"


def check_cone_timeout_off(cfg):
    """2026-11-26 16:47：进阶段 4 满 cone_disable_after_phase_sec 后，锥桶不再触发避障。

    两个方向都验：
      1) 超时后喂近距锥桶 -> 必须不起避障
      2) 参数设 0 -> 不按时间关闭（保持整段都认锥桶）
    """
    import copy
    def build(win):
        c = copy.deepcopy(cfg)
        m = dict(c.get("mission", {}))
        m.update({"cone_enable": True, "cone_steer_mode": "bias",
                  "cone_disable_after_phase_sec": win, "s_curve_enable": False})
        c["mission"] = m
        sm = MissionStateMachine(c)
        t = launch(sm)
        sm.phase = 4
        sm._t_phase = t
        return sm, t

    near = {"cone_blue": det("cone_blue", cx=0.80, cy=0.80, w=0.06, h=0.12, dist=1.2)}

    # 1) 窗口 2s：超时后不应触发
    sm, t = build(2.0)
    _, _, t = advance(sm, t, 2.3, lambda tt: perce(tt))
    assert sm._cone_win_closed_logged is True, "超时未打关闭标记"
    _, _, t = advance(sm, t, 1.0, lambda tt: perce(tt, near))
    assert sm.state == State.CRUISE, f"窗口关闭后仍触发避障: {sm.state}"

    # 2) 窗口 0 = 不关：同样位置必须触发
    sm2, t2 = build(0.0)
    _, _, t2 = advance(sm2, t2, 2.3, lambda tt: perce(tt))
    _, _, t2 = advance(sm2, t2, 1.0, lambda tt: perce(tt, near))
    assert sm2.state != State.CRUISE, f"窗口=0 时应仍可触发: {sm2.state}"
    return "超时后不触发 / 参数 0 时不关"


def check_s_curve(cfg):
    """2026-11-26：过红绿灯 2s 后的 S 弯 —— 默认 bias 模式（循迹接入，不盲打）。

    验五件事：
      1) 前 2s 不动、不推进阶段 5
      2) bias 序列 -A -> +A -> 0（PD 在线，输出的是 bias 不是 fixed_steer）
      3) 走满 4×leg 后回 CRUISE
      4) 整场只走一次
      5) open 模式仍可用（fixed_steer 定时打舵），供现场对比
    """
    import copy
    c = copy.deepcopy(cfg)
    m = dict(c.get("mission", {}))
    m.update({"s_curve_enable": True, "s_curve_delay_sec": 2.0,
              "s_curve_mode": "bias", "s_curve_bias_px": 48.0,
              "s_curve_deg": 5.0, "s_curve_leg_sec": 1.2})
    c["mission"] = m
    sm = MissionStateMachine(c)
    t = launch(sm)
    sm.phase = 4
    sm._t_phase = t

    # 1) 延迟期：不动、不推进阶段
    out, _, t = advance(sm, t, 1.8, lambda tt: perce(tt))
    assert out.note == "s_curve_delay", f"延迟期 note 错: {out.note}"
    assert out.fixed_steer_deg is None, f"延迟期不应打固定舵角: {out.fixed_steer_deg}"
    assert sm.phase == 4, f"延迟期不应推进阶段: {sm.phase}"

    # 2) 第一段：bias 左移（-48），PD 在线（无 fixed_steer）
    out, _, t = advance(sm, t, 0.3, lambda tt: perce(tt))
    assert sm.state == State.S_CURVE, f"2s 后应进 S 弯: {sm.state}"
    assert out.note == "s_curve_left", f"第一段 note 错: {out.note}"
    assert out.steer_bias_px == -48.0, f"第一段应 bias=-48: {out.steer_bias_px}"
    assert out.fixed_steer_deg is None, "bias 模式不得输出固定舵角（不能盲打）"

    # 3) 第二段：bias 右移（+48）
    out, _, t = advance(sm, t, 1.35, lambda tt: perce(tt))
    assert out.note == "s_curve_right", f"第二段 note 错: {out.note}"
    assert out.steer_bias_px == 48.0, f"第二段应 bias=+48: {out.steer_bias_px}"

    # 4) 第三段：回中
    out, _, t = advance(sm, t, 2.5, lambda tt: perce(tt))
    assert out.note == "s_curve_recenter", f"第三段 note 错: {out.note}"
    assert out.steer_bias_px == 0.0, f"第三段应 bias=0: {out.steer_bias_px}"

    # 5) 走完：回 CRUISE
    out, _, t = advance(sm, t, 1.2, lambda tt: perce(tt))
    assert sm._s_curve_done is True, "S 弯未标记完成"
    assert sm.state == State.CRUISE, f"S 弯结束应回巡航: {sm.state}"

    # 6) 只走一次
    _, _, t = advance(sm, t, 3.0, lambda tt: perce(tt))
    assert sm.state != State.S_CURVE, "S 弯不应重复触发"

    # 7) open 模式仍可用（对比用）
    c2 = copy.deepcopy(c)
    c2["mission"]["s_curve_mode"] = "open"
    sm2 = MissionStateMachine(c2)
    t2 = launch(sm2)
    sm2.phase = 4
    sm2._t_phase = t2
    advance(sm2, t2, 1.8, lambda tt: perce(tt))
    out2, _, _ = advance(sm2, t2, 1.9 + 0.3, lambda tt: perce(tt))
    assert out2.fixed_steer_deg is not None, "open 模式应输出固定舵角"
    return "延迟 2s / bias -48->+48->0（PD 在线）/ 4×1.2s / 只走一次 / open 仍可用"


def check_phase_whitelist(cfg):
    """阶段白名单：每个阶段只把该阶段的检测喂给状态机。

    这是"识别越少错误越少"的落地措施：sp2.mp4 里 park_tape 有 92.6% 的帧误报，
    但它只在阶段 4（推进用）/5（泊车用）被允许，斑马线和红绿灯阶段根本看不到它。
    """
    from mission.state_machine import PHASE_ALLOW  # noqa: PLC0415

    sm = MissionStateMachine(cfg, audio=SilentAudio())
    labels = ("barrier", "crosswalk", "signal_red", "signal_green", "cone", "park_tape")
    d = {k: det(k, cx=0.5, cy=0.5, dist=2.0) for k in labels}

    expect = {
        0: {"barrier"},
        1: {"crosswalk"},
        3: {"signal_red", "signal_green"},
        4: {"cone", "park_tape", "barrier"},   # barrier 用于锥桶段直跳 PARK_APPROACH 后选位
        5: {"park_tape", "barrier"},
    }
    for ph, want in expect.items():
        sm.phase = ph
        got = set(sm._filter_dets(d))
        assert got == want, f"阶段 {ph} 白名单错误: {sorted(got)} != {sorted(want)}"
    assert set(PHASE_ALLOW) == set(expect), "白名单表与用例不同步"

    # 未知阶段不过滤：宁可多认，也不要因为阶段号配错把该认的挡住
    sm.phase = 9
    assert len(sm._filter_dets(d)) == len(labels), "未知阶段不该过滤"
    # 过滤不能改动传入的 dict（日志/录像还要看原始检测）
    sm.phase = 1
    sm._filter_dets(d)
    assert len(d) == len(labels), "过滤改动了原始 detections"

    # 阶段 4 -> 5：没有锥桶时，靠"画面底部正中黄线"兜底推进。
    # 2026-11-16 修门控旁路后语义：45s 门控未开（且锥桶未绕满）时，
    # 贴底黄线不再推进阶段（14:12 run 计数 0 就泊车、14:18 计数 1 就泊车，
    # 都是旧代码 elif 分支偷偷 _set_phase(5) 干的）；门控打开后才推进。
    t = launch(sm)
    sm._set_phase(4, t)
    tape = {"park_tape": det("park_tape", cx=0.50, cy=0.92, w=0.60, dist=0.4)}
    _, _, t = advance(sm, t, DT, lambda tt: perce(tt, tape))   # 只跑 1 帧
    assert sm.phase == 4, f"门控未开时贴底黄线不应推进阶段: phase={sm.phase}"
    # 空场推进 46s：过 park_enable_after_sec(45s) 门控。
    # （不带黄线，避免门控一开整个泊车流程当场自己走完；
    #   也不倒拨 _t_launch_start——倒拨成负数会被门控当"未发车"挡回）
    _, _, t = advance(sm, t, 46.0, lambda tt: perce(tt))
    assert sm.phase == 4, f"空场巡航不应推进阶段: phase={sm.phase}"
    # 门控已开，同一块黄线应推进阶段 5
    _, _, t = advance(sm, t, DT, lambda tt: perce(tt, tape))
    assert sm.phase == 5, f"贴底黄线未推进到阶段 5: phase={sm.phase}"
    assert sm.state == State.CRUISE, f"推进阶段时不该改状态: {sm.state}"
    # 下一帧起按阶段 5 判定，同一块黄线应触发泊车接近
    _, _, t = advance(sm, t, DT, lambda tt: perce(tt, tape))
    assert sm.state == State.PARK_APPROACH, f"阶段 5 未进入泊车: {sm.state}"
    return "5 个阶段白名单正确；门控后靠贴底黄线推进到阶段 5"


CHECKS = [
    ("巡线引擎 err 符号", check_engine_sign),
    ("融合与 center_px", check_fusion),
    ("丢线保持", check_lost_hold),
    ("检测器容错", check_pipeline_defensive),
    ("独立 TrackDetector", check_track_detector_sign),
    ("PD 虚拟车闭环", check_virtual_car),
    ("PD 积分抗饱和", check_pd_integral),
    ("闭环误检注入", check_closed_loop_fault),
    ("锥桶闭环避障", check_cone),
    ("锥桶漏检仍能触发", check_cone_sparse_detection),
    ("停车选位与入位", check_park),
    ("挡板左右格判侧(实测cx)", check_park_side_by_cx),
    ("阶段4满N秒才认停车区", check_park_after_phase4),
    ("泊车挡板可信门槛", check_park_entry_gate),
    ("黄线2m转选位", check_park_tape_2m),
    ("停车盲区兜底", check_park_blind),
    ("停车误触发兜底", check_park_false_alarm),
    ("人行道/红绿灯回归", check_crosswalk_signal),
    ("锥桶简单序列", check_cone_seq),
    ("第2锥3s写死", check_cone_force_3s),
    ("第2锥窗口外放弃", check_cone_force_blocked_by_window),
    ("边缘定距行驶", check_edge_drive),
    ("锥桶超时关闭", check_cone_timeout_off),
    ("S 弯(循迹 bias)", check_s_curve),
    ("阶段白名单", check_phase_whitelist),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="5G 无人车离线自检（无需相机/PWM）")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_cfg()
    print(f"配置: {CFG_PATH}")
    print(f"状态机版本: {__import__('mission.state_machine', fromlist=['VERSION']).VERSION}")
    print("-" * 78)
    failed = 0
    for name, fn in CHECKS:
        try:
            detail = fn(cfg)
            print(f"[PASS] {name:<22} {detail if args.verbose else ''}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {name:<22} {type(exc).__name__}: {exc}")
    print("-" * 78)
    print(f"共 {len(CHECKS)} 项，通过 {len(CHECKS) - failed}，失败 {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
