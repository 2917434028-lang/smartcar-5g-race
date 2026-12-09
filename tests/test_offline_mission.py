"""离线回归：锥桶 / 停车 / 人行道红绿灯（注入感知事件，不需要相机 / PWM）。

全部断言实现在 tools/offline_drive_check.py，pytest 与车上独立脚本共用同一份用例。
"""
from __future__ import annotations

import pytest

from mission.state_machine import MissionStateMachine, State  # noqa: E402
from tools.offline_drive_check import (  # noqa: E402
    check_cone,
    check_cone_sparse_detection,
    check_crosswalk_signal,
    check_park,
    check_park_blind,
    check_park_false_alarm,
    cfg_with_mode,
    det,
    launch,
    load_cfg,
    perce,
)

CFG = load_cfg()
# 2026-11-28：单测固化"顶边界放弃避障"的门槛，不跟现场调参走。
# 现场为试绕锥会把它调到 35 甚至 9999，那些值会让这些回归用例全红/全绿失真。
CFG.setdefault("mission", {})["cone_abort_err_px"] = 56
# 2026-11-17：默认执行方式改成 open（开环）。下面大量用例断言的是 bias
# （闭环偏置）语义，所以统一用 CFG_BIAS，别让默认值一改就全红。
CFG_BIAS = cfg_with_mode(CFG, "bias")
DT = 0.05
pytestmark = pytest.mark.offline


def test_far_cone_does_not_trigger():
    """旧版 cone.cy>0.55 恒真，远处锥桶也会开环硬打方向。

    2026-11-14 起触发主判据是 cy（画面垂直位置），远处锥桶在画面上部 -> cy 小 -> 不触发。
    """
    from tools.offline_drive_check import advance

    sm = MissionStateMachine(CFG_BIAS)
    t = launch(sm)
    sm.phase = 4
    # 远锥在画面上就是小框：h=0.030(≈7px ≈3.3m) < 触发高 0.040(2.5m)
    far = {"cone_blue": det("cone_blue", cx=0.80, cy=0.32, w=0.04, h=0.030, dist=4.0)}
    out, _, _ = advance(sm, t, 0.50, lambda tt: perce(tt, far))
    assert sm.state == State.CRUISE
    assert out.fixed_steer_deg is None


def test_cone_avoidance_is_closed_loop_and_biased_away():
    check_cone(CFG)


def test_cone_triggers_early_despite_dropped_frames():
    """sp.mp4 实测：2.31m 到 0.33m 只 20 帧且中间漏检 3 帧。

    旧「连续 3 帧」被漏检清零，触发点拖到 0.89m，横移来不及 = 等于没避障。
    """
    check_cone_sparse_detection(CFG)


@pytest.mark.skipif(
    CFG_BIAS.get("mission", {}).get("cone_rule_dir") is False,
    reason="规则写死方向用例仅适用于国赛写死版；完全视觉版按车道中心判侧",
)
def test_cone_direction_matches_physical_steering():
    """规则写死：第 1 个锥 bias<0（左），第 2 个锥 bias>0（右），与 cx 无关。"""
    from tools.offline_drive_check import advance

    for idx, want_positive in ((0, False), (1, True)):
        sm = MissionStateMachine(CFG_BIAS)
        t = launch(sm)
        sm.phase = 4
        # 2026-11-18：方向改由"第几个锥"（_cone_idx）决定，不再用"真绕过数"，
        # 否则某个锥没被确认绕过时第 2 个锥会退回第 1 个的方向。
        sm._cone_idx = idx
        sm._cone_passes = idx
        # 两次都用 cx=0.50 的中性位置：证明方向不再依赖视觉判侧
        # h=0.2(48px)：按 1m=24px 标定 ≈0.5m，已进入 cone_release_m(0.6) 的收偏置区间
        near = {"cone_blue": det("cone_blue", cx=0.50, cy=0.85, w=0.16, h=0.20, dist=1.2)}
        out, _, _ = advance(sm, t, 0.20, lambda tt: perce(tt, near))
        assert sm.state == State.CONE_SLALOM
        assert (out.steer_bias_px > 0) is want_positive, (
            f"第 {idx+1} 个锥方向错: {out.steer_bias_px}")
        assert out.fixed_steer_deg is None


@pytest.mark.skipif(
    CFG_BIAS.get("mission", {}).get("cone_rule_dir") is False,
    reason="规则写死方向用例仅适用于国赛写死版；完全视觉版按车道中心判侧",
)
def test_cone_rule_does_not_push_car_further_to_edge_when_already_there():
    """车已经在规则要求的避让侧且接近目标落点时，不再额外横移顶边界。"""
    from tools.offline_drive_check import advance

    # 2026-11-18：方向由规则决定（第 1 个往左、第 2 个往右），
    # 但"绝不朝锥打"是硬底线 —— 所以这里把锥桶放在**避让方向的反侧**（正常绕行姿态），
    # 只验证"车已经在避让侧就别再往外顶"这条收缩逻辑。
    for idx, err, want_sign, cx in ((0, -50.0, -1.0, 0.60), (1, 50.0, 1.0, 0.40)):
        sm = MissionStateMachine(CFG_BIAS)
        t = launch(sm)
        sm.phase = 4
        sm._cone_idx = idx
        sm._cone_passes = idx
        # h=0.2(48px)：按 1m=24px 标定 ≈0.5m，已进入 cone_release_m(0.6) 的收偏置区间
        near = {"cone_blue": det("cone_blue", cx=cx, cy=0.85, w=0.16, h=0.20, dist=1.2)}
        out, _, _ = advance(sm, t, 0.20,
                            lambda tt: perce(tt, near, lane_error=err))
        assert sm.state == State.CONE_SLALOM
        assert out.steer_bias_px * want_sign > 0, f"方向反了: {out.steer_bias_px}"
        assert abs(out.steer_bias_px) <= abs(err) + 1e-6, (
            f"车已在 +{abs(err):.0f}px 侧，却还被要求横移到 {out.steer_bias_px}px")


def test_cone_outside_lane_is_ignored():
    """SP 第 2 个锥桶在旁边跑道（cx=0.10）：视觉能检到，任务层必须忽略。

    ⚠ 2026-11-18：这个过滤在真实赛道上是**关着**的（config
    cone_ignore_outside_lane=false）—— 绕完第 1 个锥后车在左侧，第 2 个锥的相对
    偏移会到 120px+，开着就会把有效锥桶当旁道锥丢掉（现场日志实测）。
    这里显式打开，只用来保住这条能力本身（SP 回放场景仍可用）。
    """
    from tools.offline_drive_check import advance

    def with_lane(t, cx):
        p = perce(t, {"cone_blue": det("cone_blue", cx=cx, cy=0.85, dist=1.2)})
        p.lane.center_px = 160.0
        p.lane.left_px = 50.0
        p.lane.right_px = 270.0   # 半宽 110px，偏移上限 min(115,110)=110
        return p

    # 旁边跑道：离车道中心 128px -> 忽略
    sm = MissionStateMachine(CFG_BIAS)
    sm.sp.cone_ignore_outside_lane = True
    t = launch(sm)
    sm.phase = 4
    out, _, _ = advance(sm, t, 0.30, lambda tt: with_lane(tt, 0.10))
    assert sm.state == State.CRUISE, "旁边跑道的无效锥桶不该触发避障"
    assert out.steer_bias_px == 0.0

    # 本车道靠边：离中心 102px -> 仍要触发
    sm2 = MissionStateMachine(CFG_BIAS)
    sm2.sp.cone_ignore_outside_lane = True
    t2 = launch(sm2)
    sm2.phase = 4
    out2, _, _ = advance(sm2, t2, 0.30, lambda tt: with_lane(tt, 0.18))
    assert sm2.state == State.CONE_SLALOM, "本车道靠边锥桶不能被过滤掉"
    # 锥桶在车道中心左侧 100px 以上：规则说往左，但往左就是朝锥打 ->
    # 由"绝不朝锥打"底线改成往右避
    assert out2.steer_bias_px > 0, f"不能朝锥打: {out2.steer_bias_px}"


def test_cone_rule_keeps_full_bias_when_car_near_center():
    """车还在中间时不能把 55px 偏置缩成当前 err；SP 回放抓到过这个乘法错误。"""
    from tools.offline_drive_check import advance

    sm = MissionStateMachine(CFG_BIAS)
    t = launch(sm)
    sm.phase = 4
    # h=0.075 -> 18px，按 24px/m 标尺 ≈1.3m（>cone_release_m 0.6），不该收偏置
    near = {"cone_blue": det("cone_blue", cx=0.50, cy=0.70, w=0.044, h=0.075, dist=1.2)}
    out, _, _ = advance(sm, t, 0.20, lambda tt: perce(tt, near, lane_error=10.0))
    assert sm.state == State.CONE_SLALOM
    assert out.steer_bias_px == pytest.approx(-sm.sp.cone_avoid_px), (
        f"车在中间应给满偏置，实际 {out.steer_bias_px}")


def test_cone_side_uses_lane_center_not_image_center():
    """规则默认开启时，即使视觉判侧相反也按"第 1 个往左"执行。

    同时验证关掉规则（cone_rule_dir=false）时退回车道中心判侧的兜底路径。
    """
    from tools.offline_drive_check import advance

    # 规则模式：车偏左 err=-60（车道中心 220），锥桶 cx=0.60(=192px)
    # 视觉会判"锥桶在左"->往右；这里再测一个视觉会判"往左"的反向场景：
    # 锥桶 cx=0.80(=256px) 在车道中心右侧（视觉会说"往左"），规则仍要求第 1 个往左。
    sm = MissionStateMachine(CFG_BIAS)
    t = launch(sm)
    sm.phase = 4
    near = {"cone_blue": det("cone_blue", cx=0.80, cy=0.85, dist=1.2)}
    out, _, _ = advance(sm, t, 0.18, lambda tt: perce(tt, near, lane_error=-40.0))
    assert sm.state == State.CONE_SLALOM
    assert out.steer_bias_px < 0, f"规则写死第 1 个往左，实际 {out.steer_bias_px}"

    # 关掉规则：视觉兜底应按车道中心判侧（锥桶在车道中心右侧 -> 往左）
    sm2 = MissionStateMachine(CFG_BIAS)
    sm2.sp.cone_rule_dir = False
    t2 = launch(sm2)
    sm2.phase = 4
    out2, _, _ = advance(sm2, t2, 0.18,
                         lambda tt: perce(tt, near, lane_error=-40.0))
    assert out2.steer_bias_px < 0, f"视觉兜底应往左，实际 {out2.steer_bias_px}"


def test_cone_avoid_aborts_to_center_when_lane_lost():
    """避障途中看不清线超过 0.25s：回正 + 降速，不再朝外保持舵角。"""
    from tools.offline_drive_check import advance

    sm = MissionStateMachine(CFG_BIAS)
    t = launch(sm)
    sm.phase = 4
    near = {"cone_blue": det("cone_blue", cx=0.80, cy=0.85, dist=1.2)}
    _, _, t = advance(sm, t, 0.20, lambda tt: perce(tt, near))
    assert sm.state == State.CONE_SLALOM
    out, _, _ = advance(sm, t, 0.40, lambda tt: perce(tt, None, lane_valid=False))
    assert out.fixed_steer_deg == sm.center_deg, "丢线后应回正"
    assert out.note == "cone_lane_lost"


def test_cone_recover_freezes_and_centers_when_lane_lost():
    """回正途中再看不清线：冻结回正进度 + 回中 creep，不能靠时间偷跑完回正。"""
    from tools.offline_drive_check import advance

    sm = MissionStateMachine(CFG_BIAS)
    t = launch(sm)
    sm.phase = 4
    sm._enter(State.CONE_RECOVER, t)
    sm._cone_recover_from = 55.0
    sm._avoid_lost_warned = False

    out, _, t = advance(sm, t, 0.50, lambda tt: perce(tt, None, lane_valid=False))
    assert sm.state == State.CONE_RECOVER
    assert out.fixed_steer_deg == sm.center_deg, "回正丢线必须回中位"
    assert out.note == "cone_recover_lane_lost"
    assert out.speed_pwm == sm.speed_creep

    # 线回来后应从原进度继续，而不是已经偷偷收了 0.5s 的 bias
    out2, _, _ = advance(sm, t, DT, lambda tt: perce(tt))
    assert sm.state == State.CONE_RECOVER
    assert out2.fixed_steer_deg is None
    # 0.45s 回正 + 反向过冲后，一帧只该收掉 ~11%，冻住 0.5s 后仍应接近起点值
    assert out2.steer_bias_px > 45.0, f"回正进度被丢线偷跑: {out2.steer_bias_px}"


def test_park_decision_and_four_wheel_creep():
    check_park(CFG)


def test_park_never_drives_straight_into_barrier():
    """挡板拿不到结论时不能直行（车缘会压进挡板 6~7cm），必须兜底横移。"""
    check_park_blind(CFG)


def test_park_phase4_sees_barrier():
    """锥桶段直跳 PARK_APPROACH 时 phase 还是 4，白名单必须放行 barrier。"""
    from mission.state_machine import PHASE_ALLOW  # noqa: PLC0415

    assert "barrier" in PHASE_ALLOW[4], "阶段 4 看不到挡板，接近段选位永远是 UNKNOWN"


def test_park_false_alarm_never_stops_mid_track():
    check_park_false_alarm(CFG)


def test_crosswalk_and_signal_unchanged():
    check_crosswalk_signal(CFG)


def test_mission_config_keys_are_actually_loaded():
    """config.yaml 里曾有一半 mission 键是死配置，改了不生效。"""
    sm = MissionStateMachine(CFG_BIAS)
    sp, m = sm.sp, CFG["mission"]
    pairs = {
        "cone_trigger_dist": "cone_trigger_m",
        "cone_release_m": "cone_release_m",
        "cone_exit_m": "cone_exit_m",
        "cone_avoid_px": "cone_avoid_px",
        "cone_done_after": "cone_done_after",
        "cone_confirm_frames": "cone_confirm_frames",
        "park_change_bias_px": "park_change_bias_px",
        "park_tape_near_m": "park_tape_near_m",
        "park_tape_stop_sec": "park_tape_stop_sec",
        "park_lat_off_m": "park_lat_off_m",
        "camera_fov_h_deg": "camera_fov_h_deg",
    }
    for field, key in pairs.items():
        assert getattr(sp, field) == pytest.approx(float(m[key])), \
            f"mission.{key} 是死配置，状态机没读到"


def test_estop_keeps_brake():
    from tools.offline_drive_check import advance

    sm = MissionStateMachine(CFG_BIAS)
    t = launch(sm)
    out, _, _ = advance(sm, t, 0.5, lambda tt: perce(tt), mode="ESTOP")
    assert sm.state == State.ESTOP and out.mode == 2


def test_cone_open_mode_steers_to_avoid_side():
    """open 模式：第 1 锥（在右）往左打（>center_deg），第 2 锥往右打。

    2026-11-17：第一次写反了（bias>0 打成了 >center），实车会直接朝锥桶撞过去。
    2026-11-18：锥桶摆位改成与规则方向相反的一侧——原用例把第 1 锥放在
    cx=0.42（左）却要求往左打，正是"朝锥打"，会被新的 cone_no_toward_px
    安全底线强制反向。正常绕行时锥桶必须在避让方向的反侧。
    """
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce

    m = dict(CFG["mission"])
    m["cone_steer_mode"] = "open"
    cfg = dict(CFG, mission=m)

    for idx, want in ((0, +1), (1, -1)):
        sm = MissionStateMachine(cfg, audio=SilentAudio())
        t = launch(sm)
        sm.phase = 4
        sm._cone_idx = idx
        sm._cone_passes = idx
        # 第 1 锥在右(0.60)->往左避；第 2 锥在左(0.42)->往右避
        cone = det("cone_blue", cx=0.60 if idx == 0 else 0.42, cy=0.60, w=0.10, dist=1.0)
        _, outs, _ = advance(sm, t, 1.0, lambda tt: perce(tt, {"cone_blue": cone}))
        first = next(o for o in outs if o.note == "cone_open")
        delta = float(first.fixed_steer_deg) - float(sm.center_deg)
        assert delta * want > 0, (
            f"第 {passes + 1} 个锥方向错了：舵 {first.fixed_steer_deg}° vs 中心 {sm.center_deg}°")


def test_cone_rule_strict_ignores_visual_side():
    """规则优先：视觉的 40px 判侧不再改方向；但"绝不朝锥打"是硬底线。

    2026-11-18 现场：同一天两趟摆位不同（15:06 锥在红线右、15:12 锥在左），
    固定规则不可能两种情况都对，所以规则优先 + "同侧就反向"的底线同时存在。
    """
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce

    # 第 1 个锥（规则往左）：
    #   锥在右侧(+62px) -> 视觉想往左、规则也往左 -> 保持 -（规则说了算）
    #   锥在左侧(-102px) -> 规则会让车朝锥打 -> 底线反向，改为往右(+)
    for cx, want_sign, why in ((0.694, -1, "锥在反侧，规则优先"),
                               (0.33, +1, "锥在避让侧，底线反向")):
        sm = MissionStateMachine(CFG_BIAS, audio=SilentAudio())
        t = launch(sm)
        sm.phase = 4
        near = {"cone_blue": det("cone_blue", cx=cx, cy=0.71, w=0.044, h=0.075, dist=1.0)}
        out, _, _ = advance(sm, t, 0.30, lambda tt: perce(tt, near))
        assert sm.state == State.CONE_SLALOM
        assert out.steer_bias_px * want_sign > 0, (
            f"{why}: cx={cx} 得到 {out.steer_bias_px}")

    # 第 2 个锥（规则往右）：锥在左 -> 保持 +；锥在右 -> 底线反向，改为往左
    for cx, want_sign, why in ((0.33, +1, "锥在反侧，规则优先"),
                               (0.694, -1, "锥在避让侧，底线反向")):
        sm = MissionStateMachine(CFG_BIAS, audio=SilentAudio())
        t = launch(sm)
        sm.phase = 4
        sm._cone_idx = 1
        sm._cone_passes = 1
        near = {"cone_blue": det("cone_blue", cx=cx, cy=0.71, w=0.044, h=0.075, dist=1.0)}
        out, _, _ = advance(sm, t, 0.30, lambda tt: perce(tt, near))
        assert out.steer_bias_px * want_sign > 0, (
            f"{why}: cx={cx} 得到 {out.steer_bias_px}")


def test_cone_rule_legacy_visual_override_still_available():
    """关掉 cone_rule_strict 后，旧的"视觉优先/绝不朝锥打"仍然生效（保底回退）。"""
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce

    m = dict(CFG_BIAS["mission"])
    m["cone_rule_strict"] = False
    sm = MissionStateMachine(dict(CFG_BIAS, mission=m), audio=SilentAudio())
    t = launch(sm)
    sm.phase = 4
    near = {"cone_blue": det("cone_blue", cx=0.33, cy=0.71, w=0.044, h=0.075, dist=1.0)}
    out, _, _ = advance(sm, t, 0.30, lambda tt: perce(tt, near))
    assert out.steer_bias_px > 0, f"非 strict 时锥在左应往右避: {out.steer_bias_px}"


def test_cone_avoid_holds_min_time_even_if_cone_disappears():
    """锥桶侧向出画不能当成"已绕过"：至少保持 cone_hold_sec。"""
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce

    sm = MissionStateMachine(CFG_BIAS, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 4
    near = {"cone_blue": det("cone_blue", cx=0.694, cy=0.71, w=0.044, h=0.075, dist=1.0)}
    _, _, t = advance(sm, t, 0.30, lambda tt: perce(tt, near))
    assert sm.state == State.CONE_SLALOM
    # 锥桶突然消失（侧向出画）
    out, outs, t = advance(sm, t, sm.sp.cone_hold_sec - 0.4, lambda tt: perce(tt, {}))
    assert sm.state == State.CONE_SLALOM, (
        f"不足 {sm.sp.cone_hold_sec}s 就不该退出避障（实际 {sm.state}，bias={out.steer_bias_px}）")
    assert abs(out.steer_bias_px) > 10.0, "保持期间偏置不能提前归零"


# ---------------------------------------------------------------- 2026-11-17 现场
def test_test_mode_phase_survives_launch():
    """`--phase 4` 必须活到发车之后。

    17:09 run：`阶段切换: 4 -> 1`，阶段 1 白名单只有 crosswalk，锥桶被全部滤掉，
    整趟没有一次 CONE_SLALOM（现场表现就是"第一个勉强过、第二个压过去"）。
    """
    from tools.offline_drive_check import SilentAudio, det, launch, perce

    m = dict(CFG["mission"])
    m["start_phase"] = 4
    sm = MissionStateMachine(dict(CFG, mission=m), audio=SilentAudio())
    t = launch(sm)
    assert sm.phase == 4, f"发车后 phase 被打回 {sm.phase}，锥桶段会被白名单滤掉"
    # 阶段 4 下锥桶必须能进状态机（不被 _filter_dets 丢掉）
    scene = {"cone_blue": det("cone_blue", cx=0.70, cy=0.72, w=0.05, h=0.075, dist=1.0)}
    for _ in range(6):
        t += 0.0667
        sm.step(t, "AUTO", perce(t, scene))
    assert sm.state == State.CONE_SLALOM, f"阶段 4 下锥桶没触发: {sm.state}"


def test_two_cones_opposite_sides_both_avoided():
    """两锥间距 3m、一右一左：必须各避一次，且方向相反、不能重复计数。

    修前：第 1 锥 1.3s 就过了，但 _nearest_cone 立刻锁上第 2 锥，
    同一个 CONE_SLALOM 继续用 -55 往第 2 锥上撞（仿真复现到 4.6s 超时）。
    """
    import copy as _copy
    from tools.offline_drive_check import SilentAudio, det, launch, perce

    cfg = _copy.deepcopy(CFG)
    cfg["mission"]["start_phase"] = 4
    sm = MissionStateMachine(cfg, audio=SilentAudio())
    t = launch(sm)

    V = 0.9
    def cone_at(d, cx):
        if d <= 0.22 or d > 4.0:
            return None
        h_px = 18.0 / d
        cy = 0.95 if d < 0.35 else min(0.92, 0.72 - 0.035 * (d - 1.0))
        return det("cone_blue", cx=cx, cy=cy, w=h_px * 0.75 / 320.0, h=h_px / 240.0, dist=h_px)

    t0 = t + 0.02
    t = t0
    triggers = []
    prev = sm.state
    for _ in range(int(8.0 / 0.0667)):
        d1 = 1.5 - V * (t - t0)
        d2 = d1 + 3.0
        scene = {}
        c1, c2 = cone_at(d1, 0.70), cone_at(d2, 0.30)   # 第1锥在右，第2锥在左
        if c1:
            scene["cone_blue"] = c1
        elif c2:
            scene["cone_blue"] = c2
        out = sm.step(t, "AUTO", perce(t, scene))
        if sm.state == State.CONE_SLALOM and prev != State.CONE_SLALOM:
            # 2026-11-19 三段式：cone_steer_mode=open 时触发帧输出的是**固定舵角**
            # （bias=0），不再输出闭环 bias。统一换算成"往哪边打"：
            #   fixed_steer - center > 0  => 左打 (>111 是左打)
            #   bias < 0                  => 往左移
            # 两种模式下"正数=往左"的语义一致，所以下面的断言不用分模式。
            _fd = out.fixed_steer_deg
            if _fd is not None:
                triggers.append(round(float(_fd) - float(sm.center_deg)))
            else:
                triggers.append(-round(float(out.steer_bias_px)))
        prev = sm.state
        t += 1 / 15

    assert sm._cone_passes == 2, f"两锥只计了 {sm._cone_passes} 次通过"
    assert len(triggers) == 2, f"应各触发一次，实际 {triggers}"
    assert triggers[0] > 0, f"第 1 锥在右 -> 应往左打(角度>中位)，实际 {triggers[0]}"
    assert triggers[1] < 0, f"第 2 锥在左 -> 应往右打(角度<中位)，实际 {triggers[1]}"


def test_passed_cone_does_not_retrigger():
    """刚绕过的锥桶（已在画面最底部）不能被当成新锥再触发一次。"""
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce

    sm = MissionStateMachine(CFG_BIAS, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 4
    near = {"cone_blue": det("cone_blue", cx=0.70, cy=0.72, w=0.05, h=0.075, dist=1.0)}
    _, _, t = advance(sm, t, 0.30, lambda tt: perce(tt, near))
    assert sm.state == State.CONE_SLALOM
    # 绕过去之后它掉到画面最底部（cy=0.96），此时冷却期已过，也不能再触发
    bottom = {"cone_blue": det("cone_blue", cx=0.70, cy=0.96, w=0.12, h=0.18, dist=0.3)}
    _, _, t = advance(sm, t, sm.sp.cone_hold_sec + sm.sp.cone_cooldown_sec + 0.6,
                      lambda tt: perce(tt, bottom))
    assert sm.state != State.CONE_SLALOM, "已过的锥桶被重复触发了一次避障"


def test_cone_open_mode_profile_is_bounded_and_symmetric():
    """开环绕锥：只打 cone_open_deg，且必须反向回正（不能一直朝一边打）。"""
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce

    cfg = cfg_with_mode(CFG, "open")
    sm = MissionStateMachine(cfg, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 4
    near = {"cone_blue": det("cone_blue", cx=0.70, cy=0.72, w=0.05, h=0.075, dist=1.0)}
    # 2026-11-18：四段改成 6°x0.6s（小方向慢打），总时长 2.3s，窗口给到 2.8s
    _, outs, _ = advance(sm, t, 2.8, lambda tt: perce(tt, near))

    open_outs = [o for o in outs if o.note in ("cone_open", "cone_open_return")]
    assert open_outs, "开环段没有任何固定舵角输出"
    dev = [o.fixed_steer_deg - sm.center_deg for o in open_outs]
    # 2026-11-18：反打舵角(9°)比建航向(6°)大，用户要求"回正快一点"
    _lim = max(sm.sp.cone_open_deg, sm.sp.cone_open_return_deg) + 1e-6
    assert max(abs(d) for d in dev) <= _lim, f"舵角超出配置：{dev[:5]}"
    assert any(d > 0 for d in dev) and any(d < 0 for d in dev), (
        f"没有反向回正，一路朝一边打：{sorted(set(round(d,1) for d in dev))}")


def test_cone_open_sequence_four_phases_with_right_durations():
    """开环必须走出 建航向 -> 反打 -> 收尾回正，且每段时长对得上位置闭环逻辑。

    2026-11-17 bug：触发时用 cone.distance_m(0.33m) 当"已到车头"的种子，
    0.33 <= cone_open_pass_m(0.40) 让第一帧就跳进反打，保持段被整段吞掉。
    2026-11-18：改成位置闭环——"保持航向"段只在**建航向跑到上限还没到位**时
    才出现（视觉没反馈时的兜底）；正常有反馈时是 建航向 -> 立刻反打（对称抵消航向）。
    """
    from tools.offline_drive_check import SilentAudio, advance, det, launch, perce

    cfg = cfg_with_mode(CFG, "open")
    sm = MissionStateMachine(cfg, audio=SilentAudio())
    t = launch(sm)
    sm.phase = 4
    near = {"cone_blue": det("cone_blue", cx=0.70, cy=0.72, w=0.05, h=0.075, dist=1.0)}

    def fn(tt):
        # 模拟车真的在往左横移：err 以 ~90px/s 变化，约 0.26s 到 23.5px 的"半程"线
        if sm.state == State.CONE_SLALOM:
            k = min(1.0, (tt - sm._t_state) / 0.9)
            return perce(tt, near, lane_error=-55.0 * k)
        return perce(tt, near)

    _, outs, _ = advance(sm, t, 2.0, fn)

    counts, order = {}, []
    for o in outs:
        counts[o.note] = counts.get(o.note, 0) + 1
        if o.note not in order:
            order.append(o.note)

    for phase in ("cone_open", "cone_open_return", "cone_open_recenter"):
        assert phase in counts, f"缺少 {phase} 段，实际序列 {order}"
    assert order.index("cone_open") < order.index("cone_open_return") < \
        order.index("cone_open_recenter"), f"顺序错: {order}"

    fps = 20.0   # advance 的步长是 DT=0.05
    build = counts["cone_open"] / fps
    ret = counts["cone_open_return"] / fps
    # 反打时长 = 建航向时长 × (建航向舵角/反打舵角)：航向积分抵消，车头回 0°
    want_ret = max(0.5 * sm.sp.cone_open_return_sec,
                   build * sm.sp.cone_open_deg / sm.sp.cone_open_return_deg)
    assert abs(ret - want_ret) <= 0.15, \
        f"反打 {ret:.2f}s 应为 {want_ret:.2f}s（建航向 {build:.2f}s、9°反打）"
    rec = counts["cone_open_recenter"] / fps
    assert abs(rec - sm.sp.cone_open_recenter_sec) <= 0.15, f"回正段 {rec:.2f}s 不符"


def test_start_phase_5_is_not_truncated_on_launch():
    """`--phase 5`（只测停车区）发车后必须还是 5，不能被打回 4。

    2026-11-18 16:14 现场：用户跑 `test_cone_park.py --phase 5`，日志却是
    `阶段切换: 5 -> 4` + 锥桶触发 —— 发车时 `min(4, start_phase)` 把 5 截断了。
    """
    from tools.offline_drive_check import SilentAudio, launch
    m = dict(CFG["mission"])
    m["start_phase"] = 5
    sm = MissionStateMachine(dict(CFG, mission=m), audio=SilentAudio())
    t = launch(sm)
    assert sm.state == State.CRUISE
    assert int(sm.phase) == 5, f"phase 5 被改成了 {sm.phase}"
    # 而且泊车门槛必须已经开门（只测停车区不能等 45s）
    assert sm._park_gate_open(t + 0.1), "phase 5 测试模式应跳过 45s 泊车门槛"
