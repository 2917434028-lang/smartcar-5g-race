# -*- coding: utf-8 -*-
"""横向偏置几何限幅（防绕桩/横移冲出跑道）单元测试。

2026-11-16：昨天 14:16 run 绕桩冲出左边界，根因是 cone_avoid_px=110px
大于锥桶区实测车道半宽 85px —— 偏置就是"目标横向落点"，等于命令车
横移出车道。这里锁住 lane_target_limit 的边界算法。
"""
from control.loop import bias_with_guard, lane_target_limit


def test_limit_uses_measured_lane_width():
    """双线可见：半宽取 (right-left)/2 = 85，上限 = 85-22-10 = 53。"""
    assert lane_target_limit(70, 240, 115, 22, 10, 28, 85) == 53


def test_limit_uses_center_distance_on_single_line():
    """单线：中心 155、右线 240 -> 半宽 85（tracker 自学习值），上限 53。

    不能用配置兜底 115（那是旧标定）：锥桶区真实半宽只有 85，
    退回 115 会放行 83px 的出界目标。
    """
    assert lane_target_limit(-1, 240, 115, 22, 10, 28, 85, center_px=155) == 53


def test_limit_falls_back_when_no_center():
    """连中心都没有（PRED 帧）：才退回配置半宽 115 -> 83。"""
    assert lane_target_limit(-1, 240, 115, 22, 10, 28, 85) == 83


def test_limit_floor_keeps_avoidance_alive():
    """宽度学习异常（半宽 30px）时用下限 28，别把避障整个废掉。"""
    assert lane_target_limit(140, 200, 115, 22, 10, 28, 85) == 28


def test_limit_clamps_the_value_that_caused_off_track():
    """昨天出事的权重 110px 必须被压到安全上限以内。"""
    lim = lane_target_limit(70, 240, 115, 22, 10, 28, 85)
    assert min(abs(110.0), lim) == lim == 53 < 85  # 目标仍在车道内


# ---------------------------------------------------------------- 2026-11-17
def test_const_bias_is_not_clamped_as_lateral_shift():
    """auto-zero 恒偏不能吃掉横移额度（15:32 run 的真实 bug）。

    当时 az=+28.8、锥桶 bias=55、limit=52：
      旧：55+28.8=83.8 -> 压到 52 -> 实际横移只剩 52-28.8≈23px（≈15cm）
      新：只压横移 55->52，恒偏照常叠加 -> 实际横移 52px（≈34cm）
    """
    total, extra = bias_with_guard(55.0, 28.8, 52.0)
    assert abs(extra - 52.0) < 1e-6, f"横移应被压到 52px，实际 {extra}"
    assert abs(total - (52.0 + 28.8)) < 1e-6, f"PD 参考应为 横移+恒偏，实际 {total}"


def test_cruising_with_const_bias_is_not_warned():
    """巡航 bias=0、恒偏 29、limit 28：横移为 0，不该触发限幅/告警。"""
    total, extra = bias_with_guard(0.0, 28.8, 28.0)
    assert extra == 0.0
    assert abs(total - 28.8) < 1e-6


def test_negative_bias_still_clamped():
    """2026-11-15 冲出左边界那次（-110）仍必须被压住。"""
    total, extra = bias_with_guard(-110.0, 0.0, 52.0)
    assert extra == -52.0 and total == -52.0


def test_park_bias_not_limited():
    """PARK_* 要跨半格，limit=0 表示不限幅。"""
    total, extra = bias_with_guard(-48.0, 28.8, 0.0)
    assert extra == -48.0 and abs(total - (-19.2)) < 1e-6


# ---------------------------------------------------------------- 2026-11-17
def test_turn_guard_forces_straight_then_stops():
    """绕锥时 2 秒转 90°（视频实测）必须先回中、再刹停，不能再画圈。"""
    from control.loop import TurnGuard

    cfg = {"control": {"center_deg": 111, "turn_guard": True,
                       "turn_guard_deg": 45, "turn_guard_stop_deg": 80,
                       "turn_guard_steer_sec": 99,     # 只测角度，不测时长
                       "turn_guard_straight_sec": 0.5, "turn_guard_stop_sec": 1.0}}
    g = TurnGuard(cfg)
    t = 0.0
    acts = []
    for _ in range(200):                    # 40°/s 一直左转（≈ 11° 舵）
        t += 0.02
        acts.append(g.step(t, 0.02, 122.0, "CONE_SLALOM", 40.0, True, True))
    assert acts.count("straight") > 0, "累计转角超 45° 没有强制回中"
    assert "stop" in acts, "累计转角超 80° 没有刹停"


def test_turn_guard_ignores_normal_lane_change():
    """横移一次（转出去再转回来，净转角≈0）不能触发保护。"""
    from control.loop import TurnGuard

    cfg = {"control": {"center_deg": 111, "turn_guard": True,
                       "turn_guard_deg": 45, "turn_guard_stop_deg": 80,
                       "turn_guard_steer_sec": 99}}
    g = TurnGuard(cfg)
    t = 0.0
    acts = []
    for _ in range(50):                     # 0.9s 右转（22°/s）
        t += 0.02
        acts.append(g.step(t, 0.02, 105.0, "CONE_SLALOM", 22.0, True, True))
    for _ in range(50):                     # 0.9s 反打回来
        t += 0.02
        acts.append(g.step(t, 0.02, 117.0, "CONE_SLALOM", -22.0, True, True))
    assert all(a == "ok" for a in acts), f"正常横移被误判成画圈: {set(acts)}"


def test_turn_guard_uses_steer_when_imu_missing():
    """IMU 不可用时按舵角估算偏航率，仍要能刹住。"""
    from control.loop import TurnGuard

    cfg = {"control": {"center_deg": 111, "turn_guard": True,
                       "turn_guard_deg": 45, "turn_guard_stop_deg": 80,
                       "turn_guard_steer_sec": 99, "turn_guard_cmd_gain": 3.0}}
    g = TurnGuard(cfg)
    t = 0.0
    acts = []
    for _ in range(200):
        t += 0.02
        acts.append(g.step(t, 0.02, 122.0, "CRUISE", 0.0, False, True))
    assert "straight" in acts and "stop" in acts


def test_turn_guard_resets_per_state():
    """每段任务各自计数：上一段转过的角度不能带到下一段。"""
    from control.loop import TurnGuard

    cfg = {"control": {"center_deg": 111, "turn_guard": True,
                       "turn_guard_deg": 45, "turn_guard_stop_deg": 80,
                       "turn_guard_steer_sec": 99}}
    g = TurnGuard(cfg)
    t = 0.0
    for _ in range(40):                     # 0.8s × 40°/s = 32°
        t += 0.02
        g.step(t, 0.02, 122.0, "CONE_SLALOM", 40.0, True, True)
    act = g.step(t + 0.02, 0.02, 111.0, "CRUISE", 0.0, True, True)
    assert act == "ok"


def test_turn_guard_wired_into_control_thread():
    """整链路：任务层一直报 CONE_SLALOM + IMU 报 40°/s -> 先回中、再刹停。"""
    from common import (Heartbeat, LaneInfo, LatestSlot, MissionOutput,
                        ModeManager, Perception, SignalState)
    from control.loop import ControlThread
    from tools.offline_drive_check import load_cfg

    class FakeAct:
        brake_pwm = 8000
        def __init__(self):
            self.calls = []
        def apply(self, steer, speed, mode):
            self.calls.append((steer, speed, mode))

    class FakeImu:
        ok = True
        hz = 50.0
        last_rx = 0.0
        gyro = (0.0, 0.0, 40.0)
        @property
        def yaw_rate(self):
            return 40.0

    cfg = load_cfg()
    cfg.setdefault("control", {})["turn_guard_states"] = ["CONE_"]
    act = FakeAct()
    perc_slot, mis_slot, tel_slot, imu_slot = (LatestSlot() for _ in range(4))
    ct = ControlThread(cfg, act, perc_slot, mis_slot, tel_slot, imu_slot,
                       ModeManager(), Heartbeat())

    now = 100.0
    lane = LaneInfo(valid=True, error_px=0.0, confidence=0.95,
                    left_px=60, right_px=260, center_px=160)
    t = now
    stopped = False
    for _ in range(220):
        t += 0.02
        imu_slot.publish(FakeImu(), t)
        perc = Perception(stamp=t, lane=lane, detections={},
                          signal=SignalState(), healthy=True)
        perc_slot.publish(perc, t)
        mis_slot.publish(MissionOutput(state="CONE_SLALOM", mode=1,
                                       speed_pwm=11800.0, steer_bias_px=0.0, stamp=t), t)
        ct._drive_auto(t, 0.02, perc, t)
        if act.calls[-1][2] == 2:
            stopped = True
    assert stopped, "累计转了 80° 仍然没有刹停"
    assert abs(act.calls[-1][0] - ct.center_deg) < 15.0, "刹停后舵角没有回中"


def test_turn_guard_ignores_other_states():
    """巡航/泊车不受转向保护影响（只有 CONE_* 生效）。"""
    from tools.offline_drive_check import load_cfg
    from control.loop import TurnGuard

    g = TurnGuard(load_cfg())
    assert g.matches("CONE_SLALOM") and g.matches("CONE_RECOVER")
    assert not g.matches("CRUISE") and not g.matches("PARK_ALIGN")


# ---------------------------------------------------------------- 2026-11-18
def test_launch_error_clamped_only_inside_window():
    """发车前 2s：视觉误差 +59 被钳到 +10，窗口外/未发车原样返回。"""
    from control.loop import limit_launch_error
    assert limit_launch_error(59.0, 0.5, 2.0, 10.0) == 10.0
    assert limit_launch_error(-59.0, 1.9, 2.0, 10.0) == -10.0
    assert limit_launch_error(+7.0, 0.5, 2.0, 10.0) == 7.0        # 小误差不动
    assert limit_launch_error(59.0, 2.0, 2.0, 10.0) == 59.0       # 边界：窗口外
    assert limit_launch_error(59.0, 3.0, 2.0, 10.0) == 59.0
    assert limit_launch_error(59.0, -1.0, 2.0, 10.0) == 59.0      # 未发车不管


def test_launch_limit_can_be_disabled():
    """launch_stabilize_sec=0 = 关掉限幅，回到原来的全量纠偏。"""
    from control.loop import limit_launch_error
    assert limit_launch_error(59.0, 0.5, 0.0, 10.0) == 59.0
    assert limit_launch_error(59.0, 0.5, 2.0, 0.0) == 59.0


# ---------------------------------------------------------------- 2026-11-18 绕锥方向
def _resolve_cone_bias(rule_bias, cone_off_px, no_toward_px=5.0, override_px=40.0):
    """与 state_machine 触发段同式的方向判决（只测符号，不测状态机调度）。"""
    import math
    px = abs(rule_bias)
    b = float(rule_bias)
    if abs(cone_off_px) >= override_px:
        b = -math.copysign(px, cone_off_px)
    if abs(cone_off_px) >= no_toward_px and cone_off_px * b > 0.0:
        b = -math.copysign(px, cone_off_px)
    return b


def test_cone_never_drive_toward_cone_small_offset():
    """10:46 run 复现：锥偏左 7px，规则 bias=-55（朝锥）-> 强制改成 +55。"""
    assert _resolve_cone_bias(-55.0, -7.0) == +55.0
    assert _resolve_cone_bias(+55.0, +9.0) == -55.0


def test_cone_correct_direction_unchanged():
    """锥在避让反侧：不干预（这是正常绕行姿态）。"""
    assert _resolve_cone_bias(-55.0, +62.0) == -55.0   # 锥在右、往左避
    assert _resolve_cone_bias(+55.0, -40.0) == +55.0   # 锥在左、往右避


def test_cone_center_deadzone_keeps_rule():
    """锥贴中线（<5px）视觉方向不稳，保留规则不来回翻。"""
    assert _resolve_cone_bias(-55.0, -2.0) == -55.0
    assert _resolve_cone_bias(+55.0, +3.0) == +55.0


# ---------------------------------------------------------------- 2026-11-18 停车提前
def test_stop_params_are_config_driven():
    """signal_stop_w / crosswalk 触发阈值必须能从 config 注入（原来只在 dataclass，改 config 无效）。"""
    import yaml
    from mission.state_machine import MissionStateMachine
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    sm = MissionStateMachine(cfg)
    sp = sm.sp
    # 2026-11-19：阈值会随相机视角重标（H65 远景 0.28->0.20），断言改为
    # 与 config 同源，防止测试把现场调参锁死。
    _sig = cfg.get("mission") or {}   # signal_stop_w 在 mission 段（不是 signal 段）
    assert abs(sp.signal_stop_w - float(_sig.get("signal_stop_w", 0.28))) < 1e-6, sp.signal_stop_w
    assert abs(sp.signal_slow_w - float(_sig.get("signal_slow_w", 0.10))) < 1e-6, sp.signal_slow_w
    # 2026-11-20 17:33：0.68/0.72 -> 0.52/0.60（bbox 换成条纹带后 cy/w 整体变小）。
    # 同样改成"与 config 同源"，别再把现场调参锁死。
    assert abs(sp.crosswalk_trigger_cy - float(_sig.get("crosswalk_trigger_cy", 0.52))) < 1e-6, \
        sp.crosswalk_trigger_cy
    assert abs(sp.crosswalk_trigger_w - float(_sig.get("crosswalk_trigger_w", 0.60))) < 1e-6, \
        sp.crosswalk_trigger_w
    # 2026-11-26：改成与 config 同源。现场为"4s 强制停兜底"把确认帧降到 2
    # （车动起来检出稀疏，3 帧攒不满就永远不触发）；锁死 3 会让现场无法调参。
    assert sp.crosswalk_confirm_frames == int(_sig.get("crosswalk_confirm_frames", 3)), \
        sp.crosswalk_confirm_frames
    assert abs(sp.crosswalk_confirm_window_sec - 0.8) < 1e-6, sp.crosswalk_confirm_window_sec


def test_crosswalk_confirms_with_intermittent_detection():
    """斑马线检测断续（隔帧有/隔帧无）也必须能确认停车。

    2026-11-18 16:54 现场："人行道怎么不停车了"。整段只有零星几帧
    `识别: crosswalk` —— 远处透视压扁凑不够 cw_need 块时检测器整帧返回 []，
    原来"连续 4 帧确认"被连断 1 帧清零，永远攒不满，一次都没停。
    现在改成"0.8s 窗口内命中 3 次"，本用例锁住这个行为。
    """
    from tools.offline_drive_check import SilentAudio, advance, det, launch, load_cfg, perce
    from mission.state_machine import MissionStateMachine, State
    cfg = load_cfg()
    # 2026-12-02：现场可能把 crosswalk_enable 关掉（纯时间兜底）。
    # 本用例验的是**视觉确认机制**本身，必须显式打开，不能跟着现场开关走。
    import copy
    cfg = copy.deepcopy(cfg)
    _m = dict(cfg.get("mission", {}))
    _m["crosswalk_enable"] = True
    cfg["mission"] = _m
    sm = MissionStateMachine(cfg, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 1
    sm._t_phase = t
    sm._t_launch_start = t - 5.0        # 已过 launch_ignore_cw 窗口
    cw = det("crosswalk", cx=0.5, cy=0.72, w=0.80, h=0.10, dist=1.0)
    tick = {"i": 0}

    def fn(tt):
        tick["i"] += 1
        # 隔一帧给一次（检测器在远处就是这种断续节奏）
        return perce(tt, {"crosswalk": cw} if tick["i"] % 2 else {})

    advance(sm, t, 1.2, fn)
    assert sm.state == State.CROSSWALK_STOP, sm.state


def test_stop_params_override_via_custom_config():
    """自定义 config 值要覆盖默认值（证明是动态注入而非写死）。"""
    import yaml, copy
    from mission.state_machine import MissionStateMachine
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    cfg['mission']['signal_stop_w'] = 0.31
    cfg['mission']['crosswalk_confirm_frames'] = 7
    sp = MissionStateMachine(cfg).sp
    assert abs(sp.signal_stop_w - 0.31) < 1e-6
    assert sp.crosswalk_confirm_frames == 7



# ---------------------------------------------------------------- 2026-11-18 全程误差限幅
def test_ctrl_error_clamp_25():
    """人行道->红绿灯段 err 乱跳 -23~+33、ctl 到 -53 把车带右偏：全程钳 ±25。"""
    from control.loop import clamp_ctrl_error
    assert clamp_ctrl_error(-53.0, 25.0) == -25.0
    assert clamp_ctrl_error(+59.0, 25.0) == +25.0
    assert clamp_ctrl_error(+18.0, 25.0) == 18.0      # 小误差原样过
    assert clamp_ctrl_error(-25.0, 25.0) == -25.0     # 边界不动


def test_ctrl_error_clamp_can_be_disabled():
    from control.loop import clamp_ctrl_error
    assert clamp_ctrl_error(-53.0, 0.0) == -53.0
    assert clamp_ctrl_error(-53.0, -1.0) == -53.0



# ---------------------------------------------------------------- 2026-11-18 时间兜底
def test_crosswalk_done_ignore_blocks_second_stop():
    """人行道停完起步后 2s 内，即使还看得见斑马线也不能再停一次。"""
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce
    from mission.state_machine import MissionStateMachine, State
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    sm = MissionStateMachine(cfg, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 1
    sm._t_phase = t
    sm._t_launch_start = t - 5.0        # 已过发车忽略窗口
    sm._t_cw_done = t - 1.0             # 刚起步 1s（< cw_done_ignore_sec=2）
    cw = det("crosswalk", cx=0.5, cy=0.90, w=0.90, h=0.12, dist=0.5)
    _, _, _ = advance(sm, t, 0.8, lambda tt: perce(tt, {"crosswalk": cw}))
    assert sm.state == State.CRUISE, f"起步 2s 内不应再白停，实际 {sm.state}"


# ---------------------------------------------------------------- 2026-11-18 半量放行
def test_ctrl_err_continuous_over_gets_half_ramp():
    """连续 2 帧超限：25 + (|e|-25)*0.5；单帧硬钳；超 50 绝对钳死。"""
    from control.loop import clamp_ctrl_error
    # 连续 2 帧就放行（用户 2026-11-18 口径）
    assert clamp_ctrl_error(40.0, 25.0, over_frames=2, confirm=2, over_ratio=0.5) == 32.5
    assert clamp_ctrl_error(-45.0, 25.0, over_frames=2, confirm=2, over_ratio=0.5) == -35.0
    # 单帧（未达 confirm）仍硬钳
    assert clamp_ctrl_error(40.0, 25.0, over_frames=1, confirm=2, over_ratio=0.5) == 25.0
    # 超过 hard_cap 50 绝对钳死，不管连续多少帧
    assert clamp_ctrl_error(59.0, 25.0, over_frames=99, confirm=2, over_ratio=0.5) == 25.0
    assert clamp_ctrl_error(-80.0, 25.0, over_frames=99, confirm=2, over_ratio=0.5) == -25.0
    # 刚好 50 仍按半量放行（>50 才钳死）
    assert clamp_ctrl_error(50.0, 25.0, over_frames=2, confirm=2, over_ratio=0.5) == 37.5
    # 未超限原样
    assert clamp_ctrl_error(20.0, 25.0, over_frames=9, confirm=2, over_ratio=0.5) == 20.0



# ---------------------------------------------------------------- 2026-11-18 车道保护
def test_lane_overflow_guard():
    """绕锥固定舵角的车道保护：**到限幅值就回中**（余量为 0）。

    2026-11-18 15:58 用户："优先保证循迹不出跑道，哪怕撞锥桶"。
    余量从 20px 收到 0：`lane_target_limit` 已经减掉了车半宽(22)和边距(10)，
    算出来的 limit 本身就是"车中心还能走多远"（本赛道 46px）。
    再 +20 等于要车偏到 66px（43cm、已经压线）才回中，太晚。
    """
    from control.loop import lane_overflow_guard
    assert lane_overflow_guard(44.0, 43.0) is True       # 刚过安全值 -> 回中
    assert lane_overflow_guard(-44.0, 43.0) is True
    assert lane_overflow_guard(43.0, 43.0) is True       # 等于也算到界
    assert lane_overflow_guard(30.0, 43.0) is False      # 还有余量，放行
    assert lane_overflow_guard(-20.0, 43.0) is False
    assert lane_overflow_guard(500.0, 0.0) is False      # 没限幅值时不拦



# ---------------------------------------------------------------- 2026-11-18 大误差冻结
def test_freeze_threshold_two_tiers():
    """偏移越大容忍越短：>35 只给 0.5s，>25 给 1.0s。"""
    from control.loop import freeze_threshold
    assert freeze_threshold(20.0) == (25.0, 1.0)
    assert freeze_threshold(30.0) == (25.0, 1.0)
    assert freeze_threshold(40.0) == (35.0, 0.5)
    assert freeze_threshold(-40.0) == (35.0, 0.5)   # 负偏移同样处理


def test_freeze_params_wired_from_config():
    """config 里的冻结参数能被读到（防止又出现'改了 config 没反应'）。"""
    import inspect
    from control import loop as L
    src = inspect.getsource(L.ControlThread.__init__)
    for k in ("freeze_err_px", "freeze_hold_sec", "freeze_err_hard_px",
              "freeze_hold_hard_sec", "freeze_max_sec", "freeze_speed_scale"):
        assert k in src, f"config 键 {k} 没被读取"



# ---------------------------------------------------------------- 2026-11-18 已在避让侧
def test_cone_open_skips_build_heading_if_already_on_avoid_side():
    """车已经在避让侧时，open 模式不能再往外建航向（13:40 第2锥冲出左边界的原因）。"""
    from tools.offline_drive_check import SilentAudio, advance, launch, perce
    from mission.state_machine import MissionStateMachine, State
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    m = dict(cfg["mission"]); m["cone_steer_mode"] = "open"
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    t = launch(sm)
    # 直接构造"正在绕锥、方向往左、车已在左侧 70px"的局面
    sm.state = State.CONE_SLALOM
    sm._t_state = t
    sm._cone_avoid_bias = -55.0      # 往左避
    sm._cone_min_dist = 1.5
    # 2026-11-18：这道闸门加了前提——上一个锥必须**真的**被绕过。
    # 13:55 run 第 2 个锥就是被误伤的：第 1 个锥还在 1.2m 外(cy 最大 0.46)，
    # 车因避让残留偏到 -40px，就被判"已在避让侧"，一帧舵没打。
    sm._last_cone_passed = True
    sm._cone_passes = 1
    _, outs, _ = advance(sm, t, 0.3,
                         lambda tt: perce(tt, {}, lane_error=-70.0))
    notes = [o.note for o in outs]
    assert "cone_open" not in notes, f"已在避让侧不该再建航向: {notes}"
    assert any(n in ("cone_open_hold", "cone_open_return", "cone_open_recenter")
               for n in notes), notes


def test_cone_was_passed_requires_real_pass():
    """"真的绕过"的严格判据：框到过车头高度，或真靠近到 cone_open_pass_m。

    13:55 run：第 1 个锥 cy 最大 0.46、最近 1.07m，旧逻辑却算"绕过"（只看是否
    出现过），于是第 2 个锥一进来就被判"车已在避让侧"，一帧舵没打。
    """
    from tools.offline_drive_check import SilentAudio, launch
    from mission.state_machine import MissionStateMachine
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    m = dict(cfg["mission"]); m["cone_steer_mode"] = "open"
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    launch(sm)
    sm._cone_max_cy, sm._cone_min_dist = 0.46, 1.07
    assert sm._cone_was_passed() is False, "13:55 那次的现场读数不该算绕过"
    sm._cone_max_cy, sm._cone_min_dist = 0.60, 1.07
    assert sm._cone_was_passed() is True, "框已到车头高度应算绕过"
    sm._cone_max_cy, sm._cone_min_dist = 0.40, 0.35
    assert sm._cone_was_passed() is True, "已靠近到车头距离应算绕过"


def test_cone_open_builds_heading_when_on_opposite_side():
    """车在避让方向的反侧（正常绕行姿态）时，仍要正常建航向。"""
    from tools.offline_drive_check import SilentAudio, advance, launch, perce
    from mission.state_machine import MissionStateMachine, State
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    m = dict(cfg["mission"]); m["cone_steer_mode"] = "open"
    # 2026-11-28：单测固化门槛，不跟现场调参走（现场可能为试绕锥把 abort 设成 9999）。
    m["cone_abort_err_px"] = 56
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    t = launch(sm)
    sm.state = State.CONE_SLALOM
    sm._t_state = t
    sm._cone_avoid_bias = -55.0      # 往左避
    sm._cone_min_dist = 1.5
    _, outs, _ = advance(sm, t, 0.3,
                         lambda tt: perce(tt, {}, lane_error=+10.0))  # 车在右
    notes = [o.note for o in outs]
    assert "cone_open" in notes, f"反侧应正常建航向: {notes}"





# ---------------------------------------------------------------- 2026-11-18 提前收尾
def test_cone_open_next_requires_cone_at_vehicle():
    """锥还没到车头(cy 小)时不许"提前收尾"，否则第1个锥没绕完就收尾 -> 撞锥。

    13:46 run：16.38 锥 cy=0.43 d=1.25m，17.03 就提前收尾（距离抖动到 1.19），
    车没绕过去，19.38 撞上。
    """
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce
    from mission.state_machine import MissionStateMachine, State
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    m = dict(cfg["mission"]); m["cone_steer_mode"] = "open"
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    t = launch(sm); sm.phase = 4
    sm.state = State.CONE_SLALOM
    sm._t_state = t
    sm._cone_avoid_bias = -55.0     # 往左避
    sm._cone_min_dist = 1.19        # 历史最小值已"很近"（模拟距离抖动）
    # cy=0.43 还在画面中部、离车头约 1.2m；cx 偏左 48px
    cone = det("cone_blue", cx=0.35, cy=0.43, w=0.10, h=0.084, dist=1.2)
    _, outs, _ = advance(sm, t, 0.4,
                         lambda tt: perce(tt, {"cone_blue": cone}, lane_error=0.0))
    notes = [o.note for o in outs]
    assert "cone_open_next" not in notes, f"锥未到车头不该提前收尾: {notes}"


def test_cone_open_next_allows_when_cone_at_vehicle():
    """锥真的到车头（cy>=cone_exit_cy 且 d<=cone_exit_m_close）且偏在避让侧时，才允许提前收尾。

    2026-11-18：早退还加了"至少避 cone_min_avoid_sec"这道门，刚触发就判"下一个锥"
    会把避障缩成 0.3s。
    """
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce
    from mission.state_machine import MissionStateMachine, State
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    m = dict(cfg["mission"]); m["cone_steer_mode"] = "open"
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    t = launch(sm); sm.phase = 4
    sm.state = State.CONE_SLALOM
    sm._t_state = t
    sm._cone_avoid_bias = -55.0
    sm._cone_min_dist = 0.5
    cone = det("cone_blue", cx=0.35, cy=0.80, w=0.14, h=0.20, dist=0.5)
    _, outs, _ = advance(sm, t, 0.9,
                         lambda tt: perce(tt, {"cone_blue": cone}, lane_error=0.0))
    notes = [o.note for o in outs]
    # 位置闭环后，"锥已到车头"会直接被 at_head 判定收尾（走正常 done），
    # 不再需要绕到"检测到下一个锥"那条分支；两者都算"允许提前收尾"。
    assert ("cone_open_next" in notes) or ("cone_open_done" in notes), \
        f"锥已到车头应允许收尾: {notes}"
    assert "cone_open" not in notes[:1], f"锥已在车头不该还建航向: {notes[:3]}"


# ---------------------------------------------------------------- 2026-11-18 位置闭环
def test_cone_open_build_extends_until_reach_px():
    """err 一直不到位时，建航向段要延长到 cone_open_extend_sec（旧版 0.6s 就收工）。

    13:55 run 的"不像避障"：0.6s 建航向 + 0.5s 保持 + 0.6s 反打，2.3s 收工，
    全程只横移 21px(14cm)，收尾时锥桶还在正前方 1.20m。现在必须打到
    err 投影 >= cone_avoid_px-8(47px) 才算到位，否则继续打（最长 extend）。
    """
    from tools.offline_drive_check import SilentAudio, advance, launch, perce
    from mission.state_machine import MissionStateMachine, State
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    m = dict(cfg["mission"]); m["cone_steer_mode"] = "open"
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    t = launch(sm)
    sm.state = State.CONE_SLALOM
    sm._t_state = t
    sm._cone_avoid_bias = -55.0        # 往左避
    sm._cone_min_dist = 1.5
    sm._open_ph = "build"
    sm._open_ph_t = t
    _, outs, _ = advance(sm, t, 2.2,
                         lambda tt: perce(tt, {}, lane_error=0.0))   # err 永远不到位
    counts = {}
    order = []
    for o in outs:
        counts[o.note] = counts.get(o.note, 0) + 1
        if o.note not in order:
            order.append(o.note)
    fps = 20.0
    build_t = counts.get("cone_open", 0) / fps
    assert abs(build_t - sm.sp.cone_open_extend_sec) <= 0.15, (
        f"建航向段应延长到 {sm.sp.cone_open_extend_sec}s，实际 {build_t:.2f}s")
    assert order.index("cone_open") < order.index("cone_open_hold"), order


def test_cone_open_returns_immediately_when_already_at_target():
    """err 已经在目标落点附近时，不再建航向，直接反打回正。

    2026-11-18：建航向段是位置闭环的（走到 (cone_avoid_px-8)*reach_ratio≈23.5px 就收），
    车一开始就满足条件时必须立刻反打——否则会朝同侧继续横移出界
    （13:55 第 2 个锥就是这样从 -5 冲到 -54）。
    """
    from tools.offline_drive_check import SilentAudio, advance, launch, perce
    from mission.state_machine import MissionStateMachine, State
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    m = dict(cfg["mission"]); m["cone_steer_mode"] = "open"
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    t = launch(sm)
    sm.state = State.CONE_SLALOM
    sm._t_state = t
    sm._cone_avoid_bias = -55.0
    sm._cone_min_dist = 1.5
    sm._open_ph = "build"
    sm._open_ph_t = t
    _, outs, _ = advance(sm, t, 0.4,
                         lambda tt: perce(tt, {}, lane_error=-60.0))  # 已在 -60px
    notes = [o.note for o in outs]
    assert "cone_open" not in notes, f"已在落点还建航向会冲过头: {notes}"
    # 2026-11-18：build 只跑 1 帧 = 没攒下航向 -> 直接闭环回正，不再开环反打
    assert any(n in ("cone_open_return", "cone_open_recenter") for n in notes), notes


# ---------------------------------------------------------------- 2026-11-18 几何化目标量
def test_cone_avoid_target_scales_with_cone_offset():
    """避障目标量 = 锥相对车道中心的偏移 + 余量，夹在 [min, cone_avoid_px]。

    参考 Control_avoid 的 `error2 -= (len1 + avoid_right_offset)`：
    障碍物偏多少就避多少 + 固定余量，而不是不分青红皂白固定 55px。
    """
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce
    from mission.state_machine import MissionStateMachine
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom

    def dyn_for(cx):
        sm = MissionStateMachine(cfg, audio=SilentAudio())
        t = launch(sm); sm.phase = 4
        near = {"cone_blue": det("cone_blue", cx=cx, cy=0.72, w=0.05, h=0.075, dist=1.0)}
        advance(sm, t, 0.2, lambda tt: perce(tt, near))   # lane_error=0 -> 车道中心 0.5
        return sm._cone_avoid_dyn

    # 锥贴边（离中心很远）：取满量
    assert dyn_for(0.70) == cfg["mission"]["cone_avoid_px"], dyn_for(0.70)
    # 锥就在中线附近：只避 min(30)~45，不再白横移 55px
    near_center = dyn_for(0.53)
    assert 30.0 <= near_center < float(cfg["mission"]["cone_avoid_px"]), near_center


# ---------------------------------------------------------------- 2026-11-18 hybrid 循迹在线
def test_cone_hybrid_keeps_lane_following_online():
    """hybrid：避障不是"接管舵"，而是把目标点平移，PD 全程在线（循迹不中断）。

    对应参考 Control_avoid：`error2 -= (len1 + offset)` 然后 PD。
    所以这一段的输出必须是 bias（走 PD），不是 fixed_steer。
    """
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce
    from mission.state_machine import MissionStateMachine
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    m = dict(cfg["mission"]); m["cone_steer_mode"] = "hybrid"
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    t = launch(sm); sm.phase = 4
    near = {"cone_blue": det("cone_blue", cx=0.70, cy=0.72, w=0.05, h=0.075, dist=1.4)}
    _, outs, _ = advance(sm, t, 1.0, lambda tt: perce(tt, near, lane_error=0.0))
    bias_outs = [o for o in outs if o.note == "cone_bias"]
    assert bias_outs, [o.note for o in outs]
    # 循迹在线：全部走 bias，没有固定舵角
    assert all(o.fixed_steer_deg is None for o in bias_outs), "hybrid 不该用固定舵角"
    # 目标点在斜坡推进：第一个 cone_bias 的偏置小于后面的（不是阶跃）
    assert abs(bias_outs[0].steer_bias_px) < abs(bias_outs[-1].steer_bias_px) + 1e-6
    # 第 1 个锥往左避 -> 偏置为负
    assert bias_outs[-1].steer_bias_px < 0, bias_outs[-1].steer_bias_px


def test_cone_hybrid_falls_back_to_open_when_lane_untrusted():
    """车道置信度崩了（<cone_bias_min_conf）就退化成开环，绝不让 PD 追噪声。"""
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce
    from mission.state_machine import MissionStateMachine, State
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    m = dict(cfg["mission"]); m["cone_steer_mode"] = "hybrid"
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    t = launch(sm); sm.phase = 4
    near = {"cone_blue": det("cone_blue", cx=0.70, cy=0.72, w=0.05, h=0.075, dist=1.4)}

    def low_conf(tt):
        p = perce(tt, near, lane_error=0.0)
        p.lane.confidence = 0.20      # 低于 0.35 -> 不可信
        return p

    _, outs, _ = advance(sm, t, 0.8, low_conf)
    notes = [o.note for o in outs]
    assert "cone_bias" not in notes, f"低置信度不该用闭环避障: {notes}"
    assert any(n.startswith("cone_open") for n in notes), f"应退化成开环: {notes}"


# ---------------------------------------------------------------- 2026-11-18 一次避障内不许切模式
def test_cone_avoid_mode_is_locked_per_maneuver():
    """一次避障内不许在 hybrid / open 之间来回切（14:57 run 舵角乱打的根因）。

    锥桶段 conf 会在 0.10 和 0.95 之间跳，原来逐帧选模式，两套相位机
    （_cone_bias_ph / _open_ph）各走各的，日志里出现
    cone_bias_release -> cone_open -> cone_open_return -> cone_bias_release。
    """
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce
    from mission.state_machine import MissionStateMachine
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    m = dict(cfg["mission"]); m["cone_steer_mode"] = "hybrid"
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    t = launch(sm); sm.phase = 4
    near = {"cone_blue": det("cone_blue", cx=0.70, cy=0.72, w=0.05, h=0.075, dist=1.4)}

    def flicker(tt):
        p = perce(tt, near, lane_error=-5.0)
        # 每 3 帧抖一次置信度（模拟 PRED / 单线降权）
        p.lane.confidence = 0.10 if int((tt - t) / 0.05) % 3 == 0 else 0.95
        return p

    _, outs, _ = advance(sm, t, 1.2, flicker)
    notes = [o.note for o in outs if o.note.startswith("cone_")]
    has_bias = any(n.startswith("cone_bias") for n in notes)
    has_open = any(n.startswith("cone_open") for n in notes)
    assert not (has_bias and has_open), f"一次避障里混用了两套相位机: {notes}"


def test_cone_next_detected_while_avoiding_finishes_this_one():
    """绕第 1 个时画面里出现"下一个锥"（在避让侧且很近）就立刻收尾。

    否则 at_head 会被下一个锥触发 -> 第 1 个还没绕完就收尾，
    接着第 2 个因为太近(cy 超过触发上限)不再触发 -> 直接撞上去。
    """
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce
    from mission.state_machine import MissionStateMachine, State
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    m = dict(cfg["mission"]); m["cone_steer_mode"] = "hybrid"
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    t = launch(sm); sm.phase = 4
    sm.state = State.CONE_SLALOM
    sm._t_state = t - 0.8           # 已经避了 0.8s
    sm._cone_avoid_bias = -55.0     # 往左避（第 1 个锥在右）
    sm._cone_avoid_dyn = 55.0
    sm._cone_bias_ph = "approach"
    sm._cone_mode_locked = True
    # 车道中心 0.5；锥在**左侧**且很近 = 下一个锥（避让侧）
    cone = det("cone_blue", cx=0.35, cy=0.80, w=0.14, h=0.18, dist=0.5)
    _, outs, _ = advance(sm, t, 0.4,
                         lambda tt: perce(tt, {"cone_blue": cone}, lane_error=0.0))
    notes = [o.note for o in outs]
    assert "cone_bias_next" in notes, notes



# ---------------------------------------------------------------- 2026-11-18 15:49 "拐弯角度大"
def test_cone_no_long_return_when_build_barely_steered():
    """建航向只跑了 1 帧时，反打不许打满 0.3s。

    15:38 run 第 1 个锥：锥贴到 0.3m 才触发，build 只 1 帧(0.05s) -> 航向≈1°，
    但旧代码有 0.3s 硬下限，反打照样 9°×0.3s ≈ -9.5° 航向，车头猛甩一下
    —— 这就是用户说的"第一个锥桶拐弯角度有点大"。
    """
    from tools.offline_drive_check import SilentAudio, advance, launch, perce
    from mission.state_machine import MissionStateMachine, State
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    m = dict(cfg["mission"]); m["cone_steer_mode"] = "open"
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    t = launch(sm)
    sm.state = State.CONE_SLALOM
    sm._t_state = t - 0.2
    sm._cone_avoid_bias = -55.0
    sm._cone_min_dist = 1.5
    sm._open_ph = "return"
    sm._open_ph_t = t
    sm._open_build_el = 0.05          # 只打了 1 帧舵
    _, outs, _ = advance(sm, t, 0.5,
                         lambda tt: perce(tt, {}, lane_error=-30.0))
    notes = [o.note for o in outs]
    ret_frames = notes.count("cone_open_return")
    assert ret_frames <= 2, f"build 只有 0.05s，反打不该有 {ret_frames} 帧: {notes}"
    assert "cone_open_recenter" in notes, f"应当直接进闭环回正: {notes}"


def test_cone_return_duration_matches_build_when_real():
    """正常建航向（0.6s 左右）时，反打时长按舵角比例等比，不会长到 2s。"""
    from tools.offline_drive_check import SilentAudio, advance, launch, perce
    from mission.state_machine import MissionStateMachine, State
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    m = dict(cfg["mission"]); m["cone_steer_mode"] = "open"
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    t = launch(sm)
    sm.state = State.CONE_SLALOM
    sm._t_state = t - 0.8
    sm._cone_avoid_bias = -55.0
    sm._cone_min_dist = 1.5
    sm._open_ph = "return"
    sm._open_ph_t = t
    sm._open_build_el = 0.72
    _, outs, _ = advance(sm, t, 1.2,
                         lambda tt: perce(tt, {}, lane_error=-30.0))
    notes = [o.note for o in outs]
    ret_sec = notes.count("cone_open_return") / 20.0
    want = 0.72 * sm.sp.cone_open_deg / sm.sp.cone_open_return_deg
    assert abs(ret_sec - want) <= 0.12, f"反打 {ret_sec:.2f}s 应约 {want:.2f}s"


# ---------------------------------------------------------------- 2026-11-18 15:58 安全优先
def test_cone_aborts_when_hitting_lane_edge():
    """绕锥时实际偏移顶到安全边界 -> 立刻放弃避障，交回巡线保车道。

    用户明确："优先保证循迹不出跑道，哪怕撞锥桶"。
    本赛道半宽 78px、车半宽 22px、边距 10px -> 安全边界 46px，阈值取 56。
    """
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce
    from mission.state_machine import MissionStateMachine, State
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    m = dict(cfg["mission"]); m["cone_steer_mode"] = "open"
    # 2026-11-28：单测固化门槛，不跟现场调参走（现场可能把 abort 设成 9999）。
    m["cone_abort_err_px"] = 56
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    t = launch(sm)
    sm.state = State.CONE_SLALOM
    sm._t_state = t
    sm._cone_avoid_bias = -55.0
    sm._cone_min_dist = 1.5
    sm._open_ph = "build"
    sm._open_ph_t = t
    near = {"cone_blue": det("cone_blue", cx=0.72, cy=0.72, w=0.05, h=0.075, dist=1.4)}
    _, outs, _ = advance(sm, t, 0.5,
                         lambda tt: perce(tt, near, lane_error=-70.0))  # 已顶到边界
    notes = [o.note for o in outs]
    assert "cone_abort_edge" in notes, f"顶到边界必须放弃避障: {notes}"
    assert sm.state == State.CRUISE, sm.state


def test_cone_does_not_abort_inside_safe_zone():
    """安全区内的正常偏移不许误退（否则永远绕不了锥）。"""
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce
    from mission.state_machine import MissionStateMachine, State
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    # 2026-11-28：固化门槛，不跟现场调参走（现场可能设 35 或 9999）。
    cfg["mission"]["cone_abort_err_px"] = 56
    m = dict(cfg["mission"]); m["cone_steer_mode"] = "open"
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    t = launch(sm)
    sm.state = State.CONE_SLALOM
    sm._t_state = t
    sm._cone_avoid_bias = -55.0
    sm._cone_min_dist = 1.5
    near = {"cone_blue": det("cone_blue", cx=0.72, cy=0.72, w=0.05, h=0.075, dist=1.4)}
    _, outs, _ = advance(sm, t, 0.5,
                         lambda tt: perce(tt, near, lane_error=-40.0))  # 安全区内
    notes = [o.note for o in outs]
    assert "cone_abort_edge" not in notes, f"安全区内不该放弃: {notes}"
    assert sm.state == State.CONE_SLALOM, sm.state


# ---------------------------------------------------------------- 2026-11-18 16:24 泊车横移闭环
def _park_sm():
    from tools.offline_drive_check import SilentAudio, launch
    import yaml
    from mission.state_machine import MissionStateMachine, State
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    # 2026-11-18 16:47：现场把 cone_enable 关了（专测循迹/泊车）。
    # 单测验的是代码功能本身，统一强制打开，否则锥桶用例会因"阶段 4 直接跳 5"全红。
    cfg["mission"]["cone_enable"] = True
    # 2026-11-26：现场改走"锥桶关闭 + 过红绿灯开环 S 弯"，S 弯会在阶段 4
    # 抢跑把锥桶/泊车用例全挡掉。单测只看代码本身，统一关掉（与 offline_drive_check 一致）。
    cfg["mission"]["s_curve_enable"] = False
    cfg["mission"]["cone_seq_enable"] = False   # 2026-11-26：序列模式单独验，这里测老 slalom
    m = dict(cfg["mission"]); m["start_phase"] = 5
    # 2026-11-28 15:18：停车预算（进对齐段 N 秒刹停）会把用例在对齐段直接刹停，
    # 这几条用例验的是"开环三段顺序"，统一关掉预算。
    m["park_stop_from_align_sec"] = 0.0
    sm = MissionStateMachine(dict(cfg, mission=m), audio=SilentAudio())
    t = launch(sm)
    sm.state = State.PARK_ALIGN
    sm._t_state = t
    sm._park_t_align = t
    sm._park_need_change = True
    sm._park_bias = -27.0        # 往左换格 27px（18cm，2026-11-18 现场值）
    return sm, t


def test_park_align_open_loop_holds_steer():
    """开环：打舵保持 park_open_sec -> 回正 -> 进蠕行（2026-11-20 16:36 改）。

    现场把泊车横移从"闭环追 bias"改成"一次打舵 + 定时回正"：
    停车区贴到胶带后画面只剩单侧线，闭环越追越偏（目标 22px 走了 70px）。
    这条测试锁住三段顺序，防止以后又改回闭环。
    """
    from tools.offline_drive_check import advance, perce
    from mission.state_machine import State
    sm, t = _park_sm()
    _, outs, _ = advance(sm, t, sm.sp.park_align_sec,
                         lambda tt: perce(tt, {}, lane_error=+30.0))
    open_frames = sum(1 for o in outs if o.note == "park_align_open")
    back_frames = sum(1 for o in outs if o.note == "park_align_back")
    # 2026-11-30：park_open_sec 压到 0.08 后，按仿真步长 0.05 只够 1 帧
    # （原来 0.12 刚好 2.4 帧）。先按步长取整再打折，避免"参数调小反而测试红"。
    want_open = max(1, int(sm.sp.park_open_sec / 0.05)) * 0.8
    assert open_frames >= want_open, f"开环打舵时间不够: {open_frames} < {want_open:.0f}"
    assert back_frames >= 1, "没有回正帧"
    assert sm.state == State.PARK_CREEP, sm.state


def test_park_align_open_loop_ignores_lane_error():
    """开环不看视觉：err 从 +30 变到 -60 也不能改变打舵时长。

    这条是"视觉只能循迹识别到一根线"的保险——停车区视觉再乱，
    横移过程也不该被带跑。
    """
    from tools.offline_drive_check import advance, perce
    from mission.state_machine import State
    sm, t = _park_sm()

    def _lane(tt):
        e = +30.0 if (tt - t) < 0.4 else -60.0
        return perce(tt, {}, lane_error=e)

    _, outs, _ = advance(sm, t, sm.sp.park_align_sec, _lane)
    open_frames = sum(1 for o in outs if o.note == "park_align_open")
    # 丢线帧会被 _park_freeze 扣掉进度（时间不计入开环），所以按 0.5 倍放宽
    want_open = max(1, int(sm.sp.park_open_sec / 0.05)) * 0.5
    assert open_frames >= want_open, f"视觉跳变打断了开环: {open_frames} < {want_open:.0f}"
    # 视觉乱跳可能让蠕行段提前判"越过目标"（bias 撤销）甚至直接 PARKED，
    # 本用例只关心"开环打舵没被打断"，状态上只要求已经离开 PARK_ALIGN。
    assert sm.state in (State.PARK_CREEP, State.PARKED), sm.state


def test_park_align_not_frozen_by_big_error_guard():
    """泊车段不能被"大误差回正"冻住舵角（源码级锁）。

    2026-11-18 16:37 run：刚进 PARK_ALIGN 时 phys=+32 / 目标横移 27，
    净偏差 55px -> 0.5s 就触发【大误差回正】，舵被掰回中、横移中断 1.1s，
    车斜着入库（用户："往左打了一点但是没回正"）。ControlThread 依赖太多、
    不适合在单测里构造，这里直接锁住源码里的豁免分支，防止以后被删。
    """
    import inspect
    import control.loop as cl
    src = inspect.getsource(cl)
    assert '_park_state = "PARK" in state_name' in src, "泊车段大误差回正豁免分支被删了"
    assert "if _park_state:" in src, "泊车段豁免分支没接到冻结判断上"
