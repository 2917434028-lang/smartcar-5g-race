"""控制线程：纯视觉控制，彻底移除 IMU 干扰。"""
from __future__ import annotations

import logging
import math
import time
from collections import deque
from typing import Optional

from common import MODE_AUTO, MODE_ESTOP, MODE_REMOTE, Heartbeat, LatestSlot, MissionOutput, Perception, Rate, StoppableThread
from control.pd import PDController
from control.trust import LaneTrustGate

log = logging.getLogger("control")


def lane_target_limit(left_px: float, right_px: float, hw_fallback: float,
                      car_half_px: float, margin_px: float,
                      lo_px: float, hi_px: float,
                      center_px: float = -1.0) -> float:
    """偏置目标的几何安全上限（px）：目标落点离车道中心最远能到多少。

    2026-11-16 新增。背景：锥桶避障用"闭环横向偏置"，偏置值就是车辆稳态
    会停到的横向位置。昨天 cone_avoid_px=110 时，锥桶区车道半宽只有 ~85px，
    等于命令车横移出车道边缘 —— 绕桩直接冲出跑道。
    半宽取值优先级：① 双线实测 (right-left)/2；② 单线时用"车道中心到可见
    线的距离"（等于 tracker 在线自学习的 hw，比配置里的旧标定准）；③ 兜底
    配置值。上限再夹在 [lo, hi]：lo 防宽度学习异常时避障全废，hi 防兜底
    值过大。
    """
    hw = 0.0
    if left_px > 0.0 and right_px > 0.0:
        hw = 0.5 * (float(right_px) - float(left_px))
    elif center_px > 0.0:
        if left_px > 0.0:
            hw = abs(float(center_px) - float(left_px))
        elif right_px > 0.0:
            hw = abs(float(right_px) - float(center_px))
    if hw <= 0.0:
        hw = float(hw_fallback)
    # 自学习值不应超过配置标定太多（超出说明这一帧配对/补全异常，取保守值）
    hw = min(hw, float(hw_fallback))
    return max(float(lo_px), min(float(hi_px), hw - float(car_half_px) - float(margin_px)))


def limit_launch_error(error_px: float, launch_elapsed: float,
                       stabilize_sec: float, max_err_px: float) -> float:
    """发车稳定窗口内把 PD 误差钳到 ±max_err_px（2026-11-18）。

    launch_elapsed < 0 表示本次 run 还没发车（不做限幅）。窗口外原样返回。
    只影响送进 PD 的数；视觉真值仍可在日志的 err= 字段里看到。
    """
    if stabilize_sec <= 0.0 or max_err_px <= 0.0:
        return float(error_px)
    if launch_elapsed < 0.0 or launch_elapsed >= stabilize_sec:
        return float(error_px)
    e = float(error_px)
    if abs(e) > float(max_err_px):
        return math.copysign(float(max_err_px), e)
    return e


def freeze_threshold(phys_abs: float, px: float = 25.0, hold: float = 1.0,
                     hard_px: float = 35.0, hard_hold: float = 0.5):
    """大误差冻结的双档阈值（2026-11-18）。

    偏移越大容忍越短：>hard_px 只给 hard_hold 秒，>px 给 hold 秒。
    返回 (阈值, 保持时长)；phys_abs 未超 px 时返回 (px, hold) 供外部比较。
    """
    a = abs(float(phys_abs))
    if a > float(hard_px):
        return float(hard_px), float(hard_hold)
    return float(px), float(hold)


def _median_of(vals) -> float:
    """中值（不依赖 numpy）。m1029 的 3 帧中值滤波用它。"""
    s = sorted(float(v) for v in vals)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def m1029_gate_error(err: float, last_valid: float, valid_cnt: int,
                     hist: deque, jump_px: float):
    """m1029 误差预处理：跳变保护 + 中值滤波（纯函数，便于单测）。

    返回 (err_used, last_valid, valid_cnt, jumped)。

    跳变保护：与上一次**采纳**的误差差超过 jump_px 就不接受（沿用上值）。
    为什么必须在上值而不是"丢掉本帧直接返回"：丢掉会让 PD 用 0 误差，
    等于命令回中；而突跳多半是单帧误检，真实位置还在上值附近。
    中值而不是平均：平均值会被野值污染（+70 掺进 -5 变成 +32）。
    """
    jumped = False
    e = float(err)
    if valid_cnt > 0 and abs(e - float(last_valid)) > float(jump_px):
        e = float(last_valid)
        jumped = True
    else:
        last_valid = e
        valid_cnt += 1
    hist.append(e)
    return _median_of(hist), float(last_valid), int(valid_cnt), jumped


def launch_guard_active(now: float, starts, guard_sec: float) -> bool:
    """起步保护窗口（纯函数，便于单测）：任一启动时刻在 guard_sec 之内 -> True。

    starts 里可以放多个时刻（首次发车 _launch_t、离开停车状态 _stop_exit_t），
    任意一个落在窗口内都算"刚起步"。guard_sec<=0 = 关闭。
    """
    if guard_sec <= 0.0:
        return False
    for t0 in starts:
        if t0 is None or t0 < 0:
            continue
        dt = now - t0
        # dt<0 说明这个时刻是"未来"（另一个启动点还没发生），不能算在窗口内
        if 0.0 <= dt < guard_sec:
            return True
    return False


def post_signal_clamp(clamp_px: float, now: float, t0: float, delay: float,
                      strict_px: float, extra_abs: float = 0.0) -> float:
    """过红灯起步后的限幅收紧（纯函数，便于单测）。

    clamp_px : 原本送进 PD 的误差上限（已含 |主动横移量|）
    t0       : 离开 SIGNAL_STOP 的时刻，<0 = 没停过红灯
    delay    : 起步多少秒之后开始收紧
    strict_px: 收紧后的上限（默认 15）
    extra_abs: 主动横移量绝对值，窗口跟着平移（避障/泊车不被卡死）
    """
    if clamp_px <= 0.0 or t0 < 0.0 or strict_px <= 0.0:
        return clamp_px
    if (now - t0) < delay:
        return clamp_px
    return min(clamp_px, strict_px + extra_abs)


def clamp_ctrl_error(error_px: float, max_px: float,
                     over_frames: int = 0, confirm: int = 2,
                     over_ratio: float = 0.5, hard_cap_px: float = 50.0) -> float:
    """全程净误差限幅（2026-11-18）。max_px<=0 = 关闭。

    只钳"送进 PD 的净误差"（已扣恒偏），不钳视觉原始 err：
    恒偏 +29.5 若被一起钳到 25，会让车稳态偏 4px 且永远纠不回来。

    2026-11-18 用户要求的分段策略：
      · 偶发单帧超限（抖动/误检）   -> 硬钳 max_px，不让假误差猛打舵
      · 连续 over_frames>=confirm   -> 按"超出量的一半"放行：
            limit = max_px + (|e| - max_px) * over_ratio
        例 max=25/ratio=0.5：40 -> 32.5、45 -> 35。
      · |e| > hard_cap_px(50)       -> **绝对钳死** max_px。
        50px 以上的偏差在正常跑里不可能出现（车道半宽 85~115），
        一定是误检/误配，不能给它任何放行额度。

    2026-11-18 用户口径：连续**两帧**才算"真偏"；超过 50 绝对不放行。
    """
    if max_px <= 0.0:
        return float(error_px)
    e = float(error_px)
    a = abs(e)
    if a <= float(max_px):
        return e
    if hard_cap_px > 0.0 and a > float(hard_cap_px):
        return math.copysign(float(max_px), e)
    if confirm > 0 and over_frames >= int(confirm):
        return math.copysign(float(max_px) + (a - float(max_px)) * float(over_ratio), e)
    return math.copysign(float(max_px), e)


def lane_overflow_guard(phys_px: float, limit_px: float, margin_px: float = 0.0) -> bool:
    """open 绕锥时的车道保护判据（2026-11-18）。

    车相对车道中心的实际偏移 >= 几何限幅值 + 余量 时返回 True（应回中）。

    ⚠ 2026-11-18 15:58 用户："优先保证循迹不出跑道，哪怕撞锥桶"。
      余量从 20px 收到 **0**：`lane_target_limit` 已经减掉了车半宽(22)和边距(10)，
      算出来的就是"车中心还能走多远"的安全值（本赛道 78-22-10 = 46px）。
      再 +20 等于要车偏到 66px（43cm、贴着甚至越过边线）才回中 —— 太晚。
      现在到限幅值就回中，宁可少绕一点/撞锥，也不能压线出界。
    """
    lim = float(limit_px)
    if lim <= 0.0:
        return False
    return abs(float(phys_px)) >= (lim + float(margin_px))


def bias_with_guard(bias_mission: float, const_bias: float, limit: float):
    """把"任务横移"和"恒偏"分开，只对横移做几何限幅。

    返回 (bias_total, extra)：
      extra      = 限幅后的任务横移（真正会让车横移的量）
      bias_total = extra + const_bias（送进 PD 的误差参考，含相机/摆位恒偏）

    2026-11-17 实车教训：const_bias（auto-zero 的 +28.8px）只是"车摆在正中时
    也会读到的读数偏移"，不代表任何横向位移。把它一起塞进限幅，会把 55px 的
    绕锥横移压成 52-28.8≈23px（≈15cm，本该 34cm），车绕不过锥桶；同时巡航段
    还会不停报 "偏置 +29 -> +28" 的假告警。
    limit <= 0 表示不启用限幅（PARK_* 需要大横移）。
    """
    extra = float(bias_mission)
    if limit > 0.0 and abs(extra) > limit:
        extra = math.copysign(float(limit), extra)
    return extra + float(const_bias), extra


class TurnGuard:
    """累计转向保护：转得太多就先回中，再超就刹停（2026-11-17 实车画圈）。

    17:25/17:26 两次 run：绕锥触发后舵 122° 保持了 1.8s，车 2 秒内转了 ~90°，
    直接斜冲出赛道（视频 8.2~9.4s 画面整个横过来）。
    这里给一个与视觉无关的**物理量**兜底：航向累计变化 / 同方向持续打舵时长。

    数据源优先级：
      ① IMU gyro_z 积分（真·航向变化，50Hz）
      ② 没有 IMU 时用舵角估算：偏航率 ≈ (舵角-中位) × turn_guard_cmd_gain

    三档动作：
      ok       照常
      straight 强制回中 + 降到蠕行速度，持续 turn_guard_straight_sec
      stop     硬刹 turn_guard_stop_sec（然后计数清零，交还视觉）
    """

    def __init__(self, cfg: dict) -> None:
        c = cfg.get("control", {}) or {}
        self.enabled = bool(c.get("turn_guard", True))
        self.max_deg = float(c.get("turn_guard_deg", 45.0))
        self.stop_deg = float(c.get("turn_guard_stop_deg", 80.0))
        self.max_steer_sec = float(c.get("turn_guard_steer_sec", 2.0))
        self.straight_sec = float(c.get("turn_guard_straight_sec", 1.2))
        self.stop_sec = float(c.get("turn_guard_stop_sec", 1.2))
        self.cmd_gain = float(c.get("turn_guard_cmd_gain", 3.0))
        self.creep_scale = float(c.get("turn_guard_creep_scale", 0.35))
        self.dead_deg = float(c.get("turn_guard_dead_deg", 1.5))
        self.center = float(c.get("center_deg", 111.0))
        # 生效状态前缀：默认只管绕锥（画圈就出在这里）。正常巡线纠偏会长时间
        # 单方向打舵，若一并纳入，会被"强制回中"打断反而更歪。
        raw = c.get("turn_guard_states", ["CONE_"])
        self.states = tuple(str(x) for x in (raw if isinstance(raw, (list, tuple)) else [raw]))

        self._state = ""
        self._deg = 0.0            # 有符号净转角（正=左）
        self._one_side_sec = 0.0   # 同方向持续打舵时长
        self._side = 0
        self._hold_action = "ok"
        self._hold_until = 0.0
        self._last_warn = -100.0
        self.last_action = "ok"

    def matches(self, state: str) -> bool:
        return any(state.startswith(p) for p in self.states)

    def reset(self) -> None:
        self._state = ""
        self._deg = 0.0
        self._one_side_sec = 0.0
        self._side = 0
        self._hold_action = "ok"
        self._hold_until = 0.0

    def step(self, now: float, dt: float, steer: float, state: str,
             yaw_rate: float, imu_ok: bool, active: bool) -> str:
        if not self.enabled or not active:
            self.reset()
            self.last_action = "ok"
            return "ok"

        # 任务状态变了就重新起算（每段避障/每段泊车各自独立）
        if state != self._state:
            self._state = state
            self._deg = 0.0
            self._one_side_sec = 0.0
            self._side = 0
            self._hold_action = "ok"
            self._hold_until = 0.0

        dt = max(0.0, min(0.2, dt))
        dev = float(steer) - self.center

        # ---- 累计航向变化 ----
        if imu_ok:
            self._deg += float(yaw_rate) * dt
        else:
            self._deg += dev * self.cmd_gain * dt

        # ---- 同方向持续打舵时长（PD 一直往一边推 = 正在画圈）----
        sign = 1 if dev > self.dead_deg else (-1 if dev < -self.dead_deg else 0)
        if sign == 0 or sign != self._side:
            self._side = sign
            self._one_side_sec = 0.0
        else:
            self._one_side_sec += dt

        # 正在执行 straight / stop
        if now < self._hold_until:
            self.last_action = self._hold_action
            return self._hold_action

        # ---- 超限判定 ----
        if abs(self._deg) >= self.stop_deg:
            self._hold_action = "stop"
            self._hold_until = now + self.stop_sec
            self._deg = 0.0
            self._one_side_sec = 0.0
            self._side = 0
            if (now - self._last_warn) > 0.5:
                self._last_warn = now
                log.error("【转向保护】累计转角达 %.0f°(阈值 %.0f)，刹停 %.1fs 防画圈出界"
                          "（state=%s 舵=%.0f°）",
                          abs(self._deg) or self.stop_deg, self.stop_deg,
                          self.stop_sec, state, steer)
            self.last_action = "stop"
            return "stop"

        if (abs(self._deg) >= self.max_deg
                or (self._one_side_sec >= self.max_steer_sec
                    and abs(self._deg) >= self.max_deg * 0.4)):
            self._hold_action = "straight"
            self._hold_until = now + self.straight_sec
            if (now - self._last_warn) > 1.0:
                self._last_warn = now
                log.warning("【转向保护】累计转角 %+.0f° 持续打舵 %.1fs，强制回中 %.1fs"
                            "（state=%s 舵=%.0f°）",
                            self._deg, self._one_side_sec, self.straight_sec, state, steer)
            self.last_action = "straight"
            return "straight"

        self.last_action = "ok"
        return "ok"


class ControlThread(StoppableThread):
    def __init__(
        self,
        cfg: dict,
        actuator,
        perception_slot: LatestSlot,
        mission_slot: LatestSlot,
        teleop_slot: LatestSlot,
        imu_slot: LatestSlot,
        modes,
        heartbeat: Heartbeat,
        on_error=None,
    ) -> None:
        super().__init__("control", on_error)
        self.cfg = cfg
        c = cfg["control"]
        # ---- 恒定巡线零点偏置（2026-11-15 接通）----
        # config control.steer_bias_px 原来只是个"没人读的死配置"（mission._out
        # 默认 bias=0，只有锥桶/泊车才填非零）。主相机光轴与车头轴不平行
        # （实测 VP_x≈142≠160，约 3~4° 右偏）导致静止居中时 raw err 恒 +34，
        # 这个恒定偏移在这里统一减掉；锥桶/泊车的 out.steer_bias_px 叠加其上。
        self.base_bias_px = float(c.get("steer_bias_px", 0.0))
        # ---- 发车自动归零（2026-11-15）----
        # 固定 bias 跨 run 沿用不可靠：13:10 静止测得 +34，13:21 同摆位读数变
        # -29~-6（车/相机被动过或摆放位置不同），沿用旧值把 ~0 的车推成 -34
        # 幻觉误差 → 舵 105° 硬往右。改为每次发车前在 INIT/等待段静止时采集
        # err 样本，切入巡航那一刻取中位数作为本次 run 的恒偏补偿。
        # 前提：发车前把车摆正。样本不足或 |中位| 超上限时不启用（宁可不补）。
        self._az_enable = bool(c.get("auto_zero_bias", True))
        self._az_min_samples = int(c.get("auto_zero_min_samples", 15))
        self._az_max_abs = float(c.get("auto_zero_max_abs", 40.0))
        # 2026-11-18：发车 bias 强制归零。**默认关闭**——13:55 两段实测：车摆正但相机
        # 光轴偏 3~4°，静止 err 稳定读 +16.7/+31.1px；强制归零后 PD 把这条假误差当真，
        # 往左打，err 从 +17 掉到 -45，车真跑到左边。这个常数是相机偏置，必须补掉。
        # 保留开关只作现场对比用：config control.launch_bias_zero: true 才生效。
        self._launch_bias_zero = bool(c.get("launch_bias_zero", False))
        self._az_samples = []
        self._az_bias = 0.0
        self._az_frozen = not self._az_enable
        self._az_skip_t = -100.0     # 「恒偏暂停」日志节流（见 const_bias 可信门）
        # ---- 2026-11-18：发车前 2s 误差限幅 ----
        # 记录发车时刻（= auto-zero 冻结那一刻），窗口内把喂给 PD 的误差钳到
        # ±launch_max_err_px。现场 10:36 run：err 1s 内 +59→+9（50px 跳变，
        # 不可能是真实横移），PD 跟着假误差把舵从 111 打到 116 再把车带偏。
        self._launch_t = -1.0
        self._launch_stab_sec = float(c.get("launch_stabilize_sec", 0.0))
        self._launch_max_err = float(c.get("launch_max_err_px", 10.0))
        # 2026-11-18：全程 err 限幅（0 = 关）。发车窗口内以 launch_max_err 为准。
        self._max_ctrl_err = float(c.get("max_ctrl_err_px", 25.0))
        # 2026-11-28 12:13：锥桶段单独放开净误差限幅（0 = 不放开，沿用 max_ctrl_err）。
        # 绕锥要在 3m 内打出 40cm 横移，任务 bias 80px；但净误差被 25px 钳住后
        # kp*25≈3° 舵角（≈10°/s 偏航），0.9s 只走 5cm —— 这是"角度加多大都
        # 只横移一点点"的真正原因。只对 CONE_* 状态放开，正常巡线仍是 25px。
        self._cone_ctrl_err = float(c.get("cone_ctrl_err_px", 0.0))
        self._ctrl_warn_t = -100.0
        # 2026-11-18：连续超限按比例放行（见 clamp_ctrl_error）
        self._ctrl_over_ratio = float(c.get("max_ctrl_err_over_ratio", 0.5))
        self._ctrl_over_confirm = int(c.get("max_ctrl_err_confirm_frames", 2))
        self._ctrl_hard_cap = float(c.get("max_ctrl_err_hard_cap_px", 50.0))
        self._ctrl_over_cnt = 0
        # 2026-11-18 大误差冻结：实际偏移持续超限就不采纳该误差（防跑出跑道）
        self._freeze_px = float(c.get("freeze_err_px", 25.0))
        self._freeze_sec = float(c.get("freeze_hold_sec", 1.0))
        self._freeze_hard_px = float(c.get("freeze_err_hard_px", 35.0))
        self._freeze_hard_sec = float(c.get("freeze_hold_hard_sec", 0.5))
        # 2026-11-19 15:57 用户定案：限幅/回正阈值对所有置信度一视同仁（25/35），
        # 不再有 trust_* 分级放开（曾试过 conf≥0.75 放宽到 70px，用户否决）。
        # ---- 过红灯起步后收紧限幅（2026-11-19 17:00 用户要求）----
        # 红灯停完重新起步 -> 3s 之后 err 上限从 25 收紧到 15，此后一直保持。
        self._post_signal_sec = float(c.get("post_signal_strict_sec", 3.0))
        self._post_signal_err = float(c.get("post_signal_strict_err_px", 15.0))
        self._in_signal = False
        self._post_signal_t = -1.0
        self._post_strict_on = False
        # ---- 起步豁免"大误差回正"（2026-11-19 17:20 用户要求 A）----
        # 任何 *_STOP 状态结束后 freeze_suppress_sec 秒内不冻结舵角：
        # 刚起步时 err 大是"停歪了/起步朝向不正"，舵正在修，冻结只会让它直着跑偏。
        self._freeze_guard_sec = float(c.get("freeze_suppress_sec", 3.0))
        self._stop_exit_t = -1.0
        self._was_stopped = False
        self._guard_log_t = -100.0
        self._freeze_max_sec = float(c.get("freeze_max_sec", 2.0))
        self._freeze_speed_scale = float(c.get("freeze_speed_scale", 0.5))
        # 2026-11-18：回正时朝车道中心反打的角度。纯回中只停止转向、不改变航向，
        # 车会沿已经偏掉的航向继续走（13:32 run 2s 到期 offset 还有 -22px 就是这么来的）。
        self._freeze_recenter_deg = float(c.get("freeze_recenter_deg", 4.0))
        self._freeze_recenter_max_deg = float(c.get("freeze_recenter_max_deg", 10.0))
        self._big_err_since = None
        self._frozen = False
        self._freeze_t = 0.0
        # 2026-11-18：几何限幅值记忆。open 模式固定舵角分支要用它做车道保护，
        # 但 last_limit_px 在固定舵角时会清零，所以单独存一份。
        self._limit_mem = 0.0
        self._lane_protect_t = -100.0
        self._launch_warn_t = -100.0
        # ---- 控制算法选择（2026-11-19）----
        # m1029：以 10-29 为主体（纯 PD + 跳变保护 + 中值 + 丢线保持 + 停车重置）
        # legacy：今天在跑的全保护路径。两条都在，配置一行切换。
        self._algo = str(c.get("algo", "legacy")).lower()
        _m = c.get("m1029") or {}
        self._m_min_conf = float(_m.get("min_conf", 0.42))
        self._m_jump_px = float(_m.get("jump_limit_px", 45.0))
        # ---- 误差几何边界（2026-11-19 第⑨条）----
        # error_limit_px 是"允许进入计算的最大误差"，不是保护：err=200 时
        # kp*err = 28°，车会越修越偏直到出界。这里加三道保护，
        # 正常工况 |err| <= slow 时一行都不介入。
        self._m_err_guard = bool(_m.get("error_guard_enable", True))
        self._m_err_hard = float(_m.get("error_hard_limit_px", 60.0))
        self._m_err_slow = float(_m.get("large_error_slowdown_px", 35.0))
        self._m_err_stop_sec = float(_m.get("large_error_stop_sec", 0.8))
        # 2026-11-20 14:48 用户现场要求**取消**"误差持续超限 -> 刹停等接管"：
        # 车偏了但还在纠正时被刹停，比继续纠更糟（而且那次还触发了线程崩溃）。
        # 关掉后只剩"截断 + 降速"，车永远不会因为 err 大而自己停下。
        self._m_err_stop_on = bool(_m.get("error_stop_enable", False))
        self._m_err_big_t = 0.0        # |err| 超过 slow 的连续时长
        self._m_err_speed_scale = 1.0
        self._m_err_stop_log_t = -100.0
        # 2026-11-20：误差保护改成**锁存**。原来刹一帧后主循环下一帧又调
        # pd.update()，车带着错误方向继续跑（日志实测：刹停后 err 又变回 -13、
        # 然后 +26，车自己"恢复"了）。锁存后必须经过一次 _m_reset_control()
        # 才解除，而它只在"进入停车状态 / 绕锥结束"时被调用。
        self._m_err_tripped = False
        self._m_trip_log_t = -100.0
        self._m_median_n = max(1, int(_m.get("median_window", 3)))
        self._m_max_hold = int(_m.get("max_hold_lost", 3))
        # 2026-11-20 14:06：丢线恢复要"连续 N 帧合格"才交回 PD（现场要求）
        self._m_recover_after = int(_m.get("recover_after_lost_frames", 3))
        self._m_recover_need = int(_m.get("recover_confirm_frames", 3))
        self._m_recover_err = float(_m.get("recover_err_max_px", 30.0))
        self._m_good_n = 0
        self._m_recenter_sec = float(_m.get("launch_recenter_sec", 0.5))
        self._m_creep_sec = float(_m.get("launch_creep_sec", 0.8))
        self._m_mid_sec = float(_m.get("launch_mid_sec", 2.0))
        self._m_lost_pwm = float(_m.get("lost_speed_pwm", 11800.0))
        self._m_bias_on = bool(_m.get("bias_enable", True))
        _sp = cfg.get("speed") or {}
        self._m_creep_pwm = float(_sp.get("creep", 11800.0))
        self._m_approach_pwm = float(_sp.get("approach", 12200.0))
        # 运行状态
        self._m_err_hist: deque = deque(maxlen=self._m_median_n)
        self._m_last_valid_err = 0.0
        self._m_valid_cnt = 0
        self._m_lost = 0
        self._m_lost_total = 0
        self._m_stopped = False
        self._m_stop_t = -100.0
        self._m_launch_t = -100.0
        self._m_warn_t = -100.0
        self._m_recenter_done = True
        # 恢复循迹前是否要把 D 项参考值播种成当前误差（见 pd.seed_error）。
        # 任何走了 hold() 的帧都会把它置 True —— hold 会清 last_error，
        # 不播种的话恢复第一帧会凭空多出 kd*err 的舵角。
        self._m_need_seed = True
        # 2026-11-27 10:14：状态切换后这段时间内**强制只用 P**（每帧重新播种 D 参考）。
        # 现场：绕锥结束 CONE_SEQ->CRUISE，err 从 -60 跳回 -7，差值 53 让 D 项
        # 打出 +3°（限幅顶满），本该右打舵纠正却继续左打 -> 冲出左边界。
        self._m_p_only_until = 0.0
        self._m_seed_log_t = -100.0
        self.pd = PDController(
            kp=c["kp"],
            kd=c["kd"],
            ki=float(c.get("ki", 0.0)),
            dead_px=float(c.get("dead_px", 0.0)),
            i_gate_px=float(c.get("i_gate_px", 45.0)),
            i_lim_deg=float(c.get("i_lim_deg", 4.0)),
            d_alpha=float(c.get("d_alpha", 1.0)),
            dt_ref=float(c.get("dt_ref", 0.02)),
            d_lim_deg=float(c.get("d_lim_deg", 3.0)),
            kd_rate=float(c.get("kd_rate", 0.0)),
            d_rate_alpha=float(c.get("d_rate_alpha", 0.3)),
            pure_pd=(self._algo == "m1029"),
            center_deg=c["center_deg"],
            error_limit_px=c["error_limit_px"],
            steer_rate_deg_s=c["steer_rate_deg_s"],
            steer_min_deg=cfg["vehicle"]["steer_min_deg"],
            steer_max_deg=cfg["vehicle"]["steer_max_deg"],
        )
        self.actuator = actuator
        # 感知信任门：把 lane.confidence 接到控制权限上，并在"感知可疑且误差持续
        # 发散"时回正 + 降速自救。视频回放是开环，测不出这一层；见 control/trust.py。
        self.trust = LaneTrustGate(c)
        # 累计转向保护（2026-11-17）：绕锥时舵 122° 保持 1.8s -> 2 秒转 90° 冲出赛道。
        # 这是与视觉无关的物理兜底，见 TurnGuard 注释。
        self.turn_guard = TurnGuard(cfg)
        self.neutral_pwm = float(cfg["vehicle"].get("neutral_pwm", 12000.0))
        self.perception_slot = perception_slot
        self.mission_slot = mission_slot
        self.teleop_slot = teleop_slot
        self.imu_slot = imu_slot
        self.modes = modes
        self.hb = heartbeat
        self.cmd_timeout = float(cfg["vehicle"]["cmd_timeout_sec"])
        self.hb_timeout = float(cfg["network"]["heartbeat_timeout_sec"])
        self.perception_timeout = float(cfg["mission"]["perception_timeout_sec"])
        self.width = int(cfg["camera"]["width"])
        self.center_deg = float(c["center_deg"])
        self.last_steer = self.center_deg
        self.last_mode = 2
        self._last_mission_state = ""
        # ---- 调试可观测量（2026-11-17，1Hz 日志/CSV 用）----
        # bias_total = 实际生效的目标横向落点（已含 base/auto-zero 并过几何限幅）
        # err_ctrl   = 控制误差 = lane.error_px - bias_total（PD 真正吃的那个数）
        # 之前日志只有 err，看到"err 20 但舵不动"时无法区分是 bias 抵消了，
        # 还是信任门降权了，还是限幅截断了。
        self.last_bias_total = 0.0
        self.last_err_ctrl = 0.0
        self.last_limit_px = 0.0     # 本次几何限幅的上限（0=未启用/未计算）
        # 过冲告警：实际偏移超过 limit 这么多 px（≈5cm）才吼，避免噪声刷屏
        self._overshoot_px = float(c.get("overshoot_warn_px", 8.0))
        self._over_warn_t = -100.0
        self._bogus_warn_t = -100.0
        # 限幅上限的滑动中位数（0.3s@50Hz）。单帧 hw 估错会让上限从 50 掉到 28，
        # 等于只给 18cm 横移——16:05 run 就是这样把绕锥压瘸的。
        self._limit_hist: deque = deque(maxlen=15)
        # 绕锥段的最低信任置信度：低于它就保持舵角，不追噪声（见 _drive_auto）
        self._cone_min_conf = float(c.get("cone_slalom_min_conf", 0.50))
        # 车道宽度的物理下限（px）。实测正常双线 160~230px，锥桶段被误配成 27~80px
        # 却仍报 conf=0.95——这种帧不能拿来做横向控制。
        # 2026-11-18 15:38 现场：真车道全宽 230（hw=115），120 太松 ——
        # 锥桶段锁错线把全宽估成 142（hw=71），142 > 120 因此"不算异常"，
        # 仍然拿假中线算 err，于是过完锥桶 err 在 ±50 之间跳。
        # 提到 175（真值的 76%）：142 这类半道宽一律判误配、保持舵角不追假中线。
        self._min_lane_w = float(c.get("min_lane_width_px", 175.0))
        # ---- 丢线渐进降速（2026-11-15）----
        # 丢线时原来的行为是"保持舵角 + 全速"，sp2.mp4 全长 3727 帧里有 19.1%
        # 的帧走这条路，最长一段 2.2 秒。保持舵角的前提是"这段路是直的"，
        # 一旦是在弯里丢的线，2 秒全速 blind = 直接冲出跑道，而且撞了才知道。
        # 现在改成：丢线超过 lost_slow_sec 起降速，到 lost_deep_sec 降到
        # lost_speed_scale；恢复视觉后按同样的斜率平滑回到全速，不突变。
        self.lost_slow_sec = float(c.get("lost_slow_sec", 0.4))
        self.lost_deep_sec = float(c.get("lost_deep_sec", 1.2))
        self.lost_speed_scale = float(c.get("lost_speed_scale", 0.55))
        self._lost_alpha = float(c.get("lost_speed_alpha", 0.15))
        self._lane_ok_t = time.monotonic()   # 最后一次拿到有效车道线的时间
        self._lost_scale = 1.0               # 平滑后的降速系数
        # ---- 横向偏置的几何限幅（防冲出跑道，2026-11-16）----
        # 车道内安全边界：目标落点 = 半宽 - 车身半宽 - 边距。
        # 泊车（PARK_*）横移需要大偏置，不限；巡线/绕锥一律限。
        self._guard_on = bool(c.get("lane_edge_guard", True))
        self._car_half_px = float(c.get("car_half_width_px", 22.0))
        self._edge_margin_px = float(c.get("lane_edge_margin_px", 10.0))
        self._limit_lo = float(c.get("bias_target_min_px", 28.0))
        # 2026-11-18 用户："避障的角度加大一点"。
        # 锥桶段车道半宽估计会崩（14:09 run hw=68，真值 115），几何限幅跟着掉到 32px，
        # 55px 的避障量被砍成 32px(21cm)，PD 只给 4.2°，看着"不敢绕"。
        # 这一段本来就知道车道是 1.5m，给一个物理下限。
        # 2026-11-18 15:58 安全优先：默认 0 = 不让绕锥段突破几何安全上限。
        # 旧值 50~60 会把"车中心最多还能走 46px"抬到 60px，等于允许车压线。
        self._cone_limit_floor = float(c.get("cone_limit_floor_px", 0.0))
        # 2026-11-18 16:29 用户："偏左出跑道了"。泊车段原来完全跳过几何限幅
        # （"PARK" not in state_name），横移量给多大就横移多大 —— 本赛道半宽只有
        # 54cm，车宽 30cm，给 28cm 就只剩 10cm 余量。这里给泊车段一个硬上限。
        self._park_limit_px = float(c.get("park_limit_px", 30.0))
        self._limit_hi = float(c.get("bias_target_max_px", 85.0))
        self._hw_fallback = float(c.get("lane_half_width_px", 115.0))
        self._guard_warn_t = 0.0

    def run_loop(self) -> None:
        rate = Rate(50)
        last_t = time.monotonic()
        self._lane_ok_t = last_t
        while not self.stopped:
            now = time.monotonic()
            dt = now - last_t
            last_t = now

            mode = self.modes.mode
            perc, perc_stamp, _ = self.perception_slot.get()

            if mode == MODE_ESTOP:
                self._brake()
            elif mode == MODE_REMOTE:
                self._drive_remote(now)
            elif mode == MODE_AUTO:
                if self._algo == "m1029":
                    self._drive_auto_m1029(now, dt, perc, perc_stamp)
                else:
                    self._drive_auto(now, dt, perc, perc_stamp)
            else:
                self._brake()

            self.hb.beat("control")
            if not rate.wait(self._stop_evt):
                break

    def _drive_remote(self, now: float) -> None:
        cmd, stamp, _ = self.teleop_slot.get()
        if cmd is None or (now - stamp) > self.hb_timeout:
            self._brake()
            self.pd.reset(self.last_steer)
            return
        self.pd.reset(cmd.steering_deg)
        self.last_steer = cmd.steering_deg
        self.last_mode = int(cmd.mode)
        self.actuator.apply(cmd.steering_deg, cmd.throttle_pwm, int(cmd.mode))

    # ==================================================================
    # 1029 主体路径（2026-11-19 用户方案，control.algo=m1029 时启用）
    # ------------------------------------------------------------------
    # 链路：视觉 err -> 置信度门 -> 45px 跳变保护 -> 3 帧中值 -> 纯 PD -> 舵机
    # 刻意**不做**的（全在 legacy 分支，需要时把 algo 改回 legacy）：
    #   信任门 kp 缩放 / 横向几何限幅 / 大误差回正冻结 / auto-zero 恒偏 /
    #   误差限幅 25px / PRED 保持 / 发车稳定窗口。
    # 这些是 11-14~11-19 为了弥补视觉不稳一层层加上去的，实测副作用是
    # "看得见偏却修不回来"（err=100px 时舵只动 3.3°，1029 是 14°）。
    # 1029 能跑好，靠的就是不绑 —— 换成在**误差侧**加保护（跳变 + 中值）。
    # ==================================================================
    def _m_reset_control(self) -> None:
        """停车/红灯/离开停车：清空 PD 记忆、中值历史、跳变保护状态。"""
        self.pd.reset(self.center_deg)
        self.last_steer = self.pd.steer_deg
        self._m_err_hist.clear()
        self._m_last_valid_err = 0.0
        self._m_valid_cnt = 0
        self._m_lost = 0
        self._m_need_seed = True
        self._m_err_big_t = 0.0
        self._m_err_speed_scale = 1.0
        self._m_err_tripped = False          # 只有这里能解除 SAFE_STOP 锁存
        self.last_bias_total = 0.0
        self.last_err_ctrl = 0.0
        self.last_limit_px = 0.0

    def _m_hold(self, angle: float, dt: float) -> float:
        """m1029 统一的"不打舵、逼近目标角"出口。

        所有 hold 都走这里，是为了不漏掉 seed 标记：pd.hold() 内部会
        last_error=0，而 m1029 的 D 项是 kd*(e-last_e)，恢复循迹第一帧若
        不先 seed_error(e)，就会凭空多打 kd*e 度（e=50px -> 5°）。
        起步回中 / 丢线保持 / 绕锥开环 / 转向保护回中 都会经过这里。
        """
        self._m_need_seed = True
        return self.pd.hold(angle, dt)

    def _m_error_guard(self, now: float, dt: float, err: float):
        """误差几何边界（2026-11-19）。返回 (限幅后 err, 速度缩放, 是否刹停)。

        三道保护，对应"err 缓慢漂移导致出界"这条失控路径：

          1) |err| > hard(60)：**截断**。舵角最多 kp*60 = 8.4°，
             不再随 err 增长而放大（原来 260px 能打出 36°）。
          2) |err| > slow(35)：降速，按"中位以上插值"，
             **绝不把 creep 加速**（这个坑 2026-11-17 踩过）。
          3) 超限持续：>60 连续 stop_sec(0.8s) 刹停；
             35~60 连续 2.5*stop_sec(2.0s) 也刹停
             —— 正常过弯不会持续 2 秒偏 35px，持续了就是视觉选错线。

        正常工况 |err| <= 35：计时清零、速度不变、err 原样，**零介入**。
        """
        a = abs(err)
        if a <= self._m_err_slow:
            self._m_err_big_t = 0.0
            return err, 1.0, False

        self._m_err_big_t += dt
        if a > self._m_err_hard:
            lim = math.copysign(self._m_err_hard, err)
            if self._m_err_stop_on and self._m_err_big_t >= self._m_err_stop_sec:
                return lim, 0.0, True
            return lim, 0.55, False

        # slow < |err| <= hard：线性降速 1.0 -> 0.7
        frac = (a - self._m_err_slow) / max(1e-6, self._m_err_hard - self._m_err_slow)
        scale = 1.0 - 0.3 * min(1.0, frac)
        if self._m_err_stop_on and self._m_err_big_t >= 2.5 * self._m_err_stop_sec:
            return err, 0.0, True
        return err, scale, False

    def _m_speed(self, now: float, out_pwm: float) -> float:
        """起步分档速度：0~creep 秒蠕行、creep~mid 秒接近速、之后交回任务层。"""
        if self._m_launch_t < 0.0:
            return float(out_pwm)
        el = now - self._m_launch_t
        if el < 0.0:
            return float(out_pwm)
        if el < self._m_creep_sec:
            return self._m_creep_pwm
        if el < self._m_mid_sec:
            return self._m_approach_pwm
        return float(out_pwm)

    def _m_turn_guard(self, now: float, dt: float, state_name: str) -> str:
        """累计转向保护（只在 CONE_* 段生效，防绕锥画圈）。返回 ok/straight/stop。"""
        yaw_rate, imu_ok = self._imu_yaw_rate(now)
        act = self.turn_guard.step(
            now, dt, self.last_steer, state_name, yaw_rate, imu_ok,
            active=("CONE" in state_name))
        if act == "straight":
            self.last_steer = self._m_hold(self.center_deg, dt)
        elif act == "stop":
            self.last_mode = 2
            self.last_steer = self.center_deg
            self.actuator.apply(self.center_deg, self.actuator.brake_pwm, 2)
        return act

    def _drive_auto_m1029(self, now: float, dt: float, perc: Optional[Perception],
                         perc_stamp: float) -> None:
        out, out_stamp, _ = self.mission_slot.get()
        if not isinstance(out, MissionOutput) or (now - out_stamp) > self.cmd_timeout:
            self._brake()
            return

        # 2026-11-20 14:48 现场崩溃修复：state_name 原来定义在 749 行（mode==2
        # 之后），而上面的 SAFE_STOP 锁存分支（734）就要用它 —— 一旦误差锁存
        # 触发就是 UnboundLocalError，整个 control 线程退出。挪到函数最前面。
        state_name = getattr(out.state, "name", "") or str(out.state)

        # ---- 发车前等待（mode=2）：锁住舵，不调 PD ----
        if int(out.mode) == 2:
            self.last_mode = 2
            self.actuator.apply(self.last_steer, out.speed_pwm, 2)
            return

        # ---- SAFE_STOP 锁存（2026-11-20）：误差曾持续超限 -> 一直刹，不自动恢复 ----
        # 解除条件：_m_reset_control()（进入停车状态 / 绕锥结束时调用）。
        # 这一段必须在 pd.update() 之前，否则"刹一帧又继续"会重现。
        if self._m_err_tripped:
            if (now - self._m_trip_log_t) > 2.0:
                self._m_trip_log_t = now
                log.error("【1029】SAFE_STOP 锁存中：误差曾持续超限，保持刹车；"
                          "等任务层进入停车状态或重启才恢复（%s）", state_name)
            self.last_steer = self._m_hold(self.center_deg, dt)
            self.last_err_ctrl = self._m_last_valid_err
            self._brake()
            return

        if (now - perc_stamp) > self.perception_timeout or (perc is not None and not perc.healthy):
            self._brake()
            return

        self.last_mode = 1

        # ---- 停车状态（红灯/人行道/泊车）：重置 + 回中，期间绝不调 pd.update ----
        stopped = ("_STOP" in state_name) or state_name.startswith("WAIT_") \
            or state_name == "PARKED"
        if stopped:
            if not self._m_stopped:
                self._m_stopped = True
                self._m_stop_t = now
                self._m_reset_control()
                log.info("【1029】进入停车 %s：PD/中值/跳变历史清零，回中 %.0f°",
                         state_name, self.center_deg)
            self.actuator.apply(self.center_deg, out.speed_pwm, 2)
            return
        if self._m_stopped:
            self._m_stopped = False
            self._m_stop_t = now
            self._m_launch_t = now
            self._m_reset_control()
            log.info("【1029】离开停车 %s：回中 %.2fs 后按 %.0f/%.0f/任务值分档提速",
                     state_name, self._m_recenter_sec, self._m_creep_pwm, self._m_approach_pwm)

        # 绕锥结束（2026-11-19 三段式）：从 CONE_* 切回普通循迹时清 PD 误差历史。
        # 锥桶段用的是开环固定舵角，期间 PD 的 last_error 停在上一次的值；
        # 不清的话恢复循迹第一帧会算出一个假的微分（kd*(e-last_e)），
        # 而那正是"绕完锥突然偏一下"的来源。
        _prev_state = getattr(self, "_m_prev_state", "")
        if _prev_state.startswith("CONE") and not state_name.startswith("CONE"):
            self._m_reset_control()
            log.info("【1029】绕锥结束 %s -> %s：PD/中值/跳变历史清零", _prev_state, state_name)
        self._m_prev_state = state_name

        # ---- 起步回中窗口（先把车头摆正，再交给 PD）----
        if self._m_stop_t > 0.0 and (now - self._m_stop_t) < self._m_recenter_sec:
            self.last_steer = self._m_hold(self.center_deg, dt)
            self.last_err_ctrl = 0.0
            self.actuator.apply(self.last_steer, self._m_creep_pwm, 1)
            return

        # ---- 固定舵角（绕锥开环/泊车横移）优先，仍过转向保护 ----
        if out.fixed_steer_deg is not None:
            self.last_steer = self._m_hold(float(out.fixed_steer_deg), dt)
            self._m_lost = 0
            self.last_bias_total = 0.0
            self.last_err_ctrl = 0.0
            self.last_limit_px = 0.0
            if self._m_turn_guard(now, dt, state_name) == "stop":
                return
            self.actuator.apply(self.last_steer, self._m_speed(now, out.speed_pwm), 1)
            return

        lane = perc.lane if perc is not None else None
        ok = bool(lane is not None and lane.valid
                  and float(lane.confidence) >= self._m_min_conf)
        # 2026-11-20：恢复 PD 不只看 conf。日志实测"连续丢线 11 帧后恢复循迹，
        # 直接拿 err=-60 重新进 PD"——P 项会立刻打出大舵角。所以大误差帧
        # 判成"不可用"，继续走丢线保持（<=max_hold 帧内保持上次舵角）。
        # 2026-11-20 14:06：**PRED（丢线保持）与 ROWSCAN_FALLBACK（兜底引擎）不得
        # 直接驱动 PD**。日志实测 PRED 给 err=-46.5、FALLBACK 给 err=-78.0，
        # 一帧就能打出 6~11° 舵角，是"最后两秒画龙、方向打过头"的主因。
        _src = str(getattr(lane, "source", "") or "") if lane is not None else ""
        if ok and (_src.startswith("PRED") or "FALLBACK" in _src):
            ok = False
        if ok and abs(float(lane.error_px)) > self._m_err_hard:
            ok = False

        # ---- 恢复确认：丢线过之后，要连续 N 帧合格才重新交回 PD ----
        if ok:
            self._m_good_n += 1
            if self._m_lost >= self._m_recover_after and (
                    self._m_good_n < self._m_recover_need
                    or abs(float(lane.error_px)) > self._m_recover_err):
                ok = False
        else:
            self._m_good_n = 0

        # ---- 丢线：<=N 帧保持舵角继续走；超过才回中 + 降速 ----
        if not ok:
            self._m_lost += 1
            if self._m_lost <= self._m_max_hold:
                self.last_steer = self._m_hold(self.last_steer, dt)
                self.last_err_ctrl = self._m_last_valid_err
                if (now - self._m_warn_t) > 1.0:
                    self._m_warn_t = now
                    log.info("【1029】短暂丢线 %d/%d 帧，保持舵角 %.1f°（不回中）",
                             self._m_lost, self._m_max_hold, self.last_steer)
                if self._m_turn_guard(now, dt, state_name) == "stop":
                    return
                self.actuator.apply(self.last_steer, self._m_speed(now, out.speed_pwm), 1)
                return
            self.last_steer = self._m_hold(self.center_deg, dt)
            self.last_err_ctrl = 0.0
            if (now - self._m_warn_t) > 1.0:
                self._m_warn_t = now
                log.warning("【1029】连续丢线 %d 帧(>%d)，回中 + 降速 %.0f（%s）",
                            self._m_lost, self._m_max_hold, self._m_lost_pwm, state_name)
            self.actuator.apply(self.last_steer, self._m_lost_pwm, 1)
            return

        # ---- 有效帧：跳变保护 -> 中值 -> 纯 PD ----
        self._m_lost = 0
        err = float(lane.error_px)
        if self._m_bias_on:
            err -= float(out.steer_bias_px)
        err_used, self._m_last_valid_err, self._m_valid_cnt, jumped = m1029_gate_error(
            err, self._m_last_valid_err, self._m_valid_cnt,
            self._m_err_hist, self._m_jump_px)
        if jumped and (now - self._m_warn_t) > 1.0:
            self._m_warn_t = now
            log.warning("【1029】跳变保护 err %+.0f -> 沿用 %+.0f（差 > %.0fpx）",
                        err, self._m_last_valid_err, self._m_jump_px)

        self.last_bias_total = float(out.steer_bias_px) if self._m_bias_on else 0.0
        self.last_err_ctrl = err_used
        self.last_limit_px = 0.0
        # 恢复循迹第一帧：先把 D 项参考播种成当前误差，让这一帧退化成纯 P。
        # 否则 hold() 留下的 last_error=0 会算出 kd*err（50px -> 5°）的假微分。
        if self._m_need_seed:
            self.pd.seed_error(err_used)
            self._m_need_seed = False
        elif now < self._m_p_only_until:
            # 切换后的 P-only 窗口：每帧把 D 参考对齐当前 err，D 项恒为 0
            self.pd.seed_error(err_used)
            if (now - self._m_seed_log_t) > 0.5:
                self._m_seed_log_t = now
                log.info("【1029】恢复循迹：D 项参考播种为 err=%+.0f（首帧只用 P）", err_used)
        # ---- 误差几何边界（截断 / 降速 / 持续超限刹停）----
        self._m_err_speed_scale = 1.0
        # 2026-11-26 20:54 用户："锥桶避障不蠕动，直接开过去，永远循迹第一"。
        # 避障是靠 bias 平移目标点，err 天然会变大（bias 20px 叠在车道误差上），
        # 再触发"|err|>35 就降速"车就蠕动。避障段整段跳过这道边界，全速交给 PD；
        # 物理兜底还在 TurnGuard（累计转角 45° 回中 / 80° 刹停）。
        if self._m_err_guard and "CONE" not in state_name:
            err_used, _g_scale, _g_stop = self._m_error_guard(now, dt, err_used)
            self._m_err_speed_scale = _g_scale
            if _g_stop:
                self._m_err_tripped = True       # 锁存，不再自动恢复
                if (now - self._m_err_stop_log_t) > 1.0:
                    self._m_err_stop_log_t = now
                    log.error("【1029】误差持续超限 %.1fs（|err|>%.0f）-> 刹停等接管"
                              "  累计偏置=%+.0f bias=%+.0f %s",
                              self._m_err_big_t, self._m_err_slow,
                              self.last_err_ctrl, self.last_bias_total, state_name)
                self._brake()
                return

        self.last_steer = self.pd.update(err_used, dt)

        if self._m_turn_guard(now, dt, state_name) == "stop":
            return
        _spd = self._m_speed(now, out.speed_pwm)
        if self._m_err_speed_scale < 1.0 and _spd > self.neutral_pwm:
            # 只对中位以上插值：creep/approach 低于中位，直接乘会把它变慢到倒退
            _spd = self.neutral_pwm + (_spd - self.neutral_pwm) * self._m_err_speed_scale
        self.actuator.apply(self.last_steer, _spd, 1)

    def _drive_auto(self, now: float, dt: float, perc: Optional[Perception], perc_stamp: float) -> None:
        out, out_stamp, _ = self.mission_slot.get()
        if not isinstance(out, MissionOutput) or (now - out_stamp) > self.cmd_timeout:
            self._brake()
            return

        if out.mode == 2:
            self.last_mode = 2
            # 发车自动归零：静止等待段采集 err 样本（只收 valid 且双线/单线可信的帧）
            # 2026-11-19 15:21 run 教训：原条件只看 valid，单线补全/兜底引擎
            # （LOW_LIGHT/AGILE/SINGLE 补出来的）也进了样本，178 帧里混着
            # err≈+31 的假读数，把恒偏烧成 +31.5px —— 整个 run 的 err 被系统性
            # 减掉 31px，"车偏了却看起来正常"。
            # 现在只收**真实双线**：conf>=0.85（分级后双线 0.90~0.95、单线补全 ≤0.75）
            # 且左右线都是观测值（补全会把对侧设为几何外推——这里用 conf 已能区分）。
            if (not self._az_frozen and perc is not None and perc.lane.valid
                    and float(perc.lane.confidence) >= 0.85
                    and len(self._az_samples) < 300):
                self._az_samples.append(float(perc.lane.error_px))
            self.actuator.apply(self.last_steer, out.speed_pwm, 2)
            return

        # 切入行驶：冻结自动归零 bias
        if not self._az_frozen:
            self._az_frozen = True
            self._launch_t = now   # 2026-11-18：发车时刻，供前 2s 误差限幅用
            _med = None
            if len(self._az_samples) >= self._az_min_samples:
                import statistics as _st
                _med = float(_st.median(self._az_samples[-120:]))
            if self._launch_bias_zero:
                # 用户 2026-11-18：车已摆正 -> 发车一律 bias=0，不做恒偏补偿。
                self._az_bias = 0.0
                if _med is None:
                    log.info("【发车归零】bias = 0（车已摆正，不做恒偏补偿）；静止样本 %d 帧不足",
                             len(self._az_samples))
                else:
                    log.info("【发车归零】bias = 0（车已摆正，不做恒偏补偿）；"
                             "静止 err 中位 %+.1fpx（%d 帧，仅记录不生效）",
                             _med, len(self._az_samples))
            elif _med is not None:
                if abs(_med) <= self._az_max_abs:
                    self._az_bias = _med
                    log.info("【自动归零】发车前 %d 帧样本，恒偏补偿 = %+.1fpx（本次 run 生效）",
                             len(self._az_samples), _med)
                else:
                    log.warning("【自动归零】发车前 err 中位 %+.1fpx 超限(±%.0f)，不启用补偿"
                                "——发车前请把车摆正", _med, self._az_max_abs)
            else:
                log.warning("【自动归零】静止样本不足（%d/%d），本次 run 无恒偏补偿",
                            len(self._az_samples), self._az_min_samples)

        if (now - perc_stamp) > self.perception_timeout or (perc is not None and not perc.healthy):
            self._brake()
            return

        # 任务状态切换时清掉积分/微分记忆（但保留当前舵角），
        # 否则人行道停车 / 绕锥 / 泊车期间攒下的 I 项会在回到巡线后继续推旧方向。
        state_name = getattr(out.state, "name", "") or str(out.state)
        if out.state != self._last_mission_state:
            self._last_mission_state = out.state
            self.pd.clear_memory()
            self.trust.reset()
            # 2026-11-27：切换后 0.3s 内只用 P（D 参考每帧重播种），
            # 防止"上一种状态留下的 err 参考"在切换瞬间算出巨大假微分。
            self._m_p_only_until = now + 0.3
            self._m_need_seed = True

        speed_scale = 1.0

        # 1. 强制固定角度（绕锥、起步锁直等）
        if out.fixed_steer_deg is not None:
            _cmd = out.fixed_steer_deg
            # ---- 2026-11-18 车道保护（用户要求"小角度多打，但不能出车道"）----
            # open 开环的固定舵角**完全绕过几何限幅和信任门**，唯一兜底是 TurnGuard
            # 的 45°/80°——那时车头已经横过来了。这里补一道"位置"保护：
            # 车道有效、且车相对车道中心的**实际偏移**超过 限幅值+20px 时，不再
            # 按固定舵角继续往外横移，直接回中（保住车身在车道内）。
            # 正常绕锥横移 ~55px、限幅值 43~53px，+20 的余量不会误伤。
            if (self._guard_on and perc is not None and perc.lane.valid):
                _const_b = self.base_bias_px + (
                    0.0 if int(getattr(out, "phase", -1)) == 4 else self._az_bias)
                _phys = abs(float(perc.lane.error_px) - _const_b)
                # 没算过 limit（历史为空）时用**保守下限**兜底，绝不用上限：
                # 安全优先的前提下，"高估可用宽度"是最危险的错误。
                _lim = self._limit_mem if self._limit_mem > 0.0 else self._limit_lo
                if lane_overflow_guard(_phys, _lim):
                    _cmd = self.center_deg
                    if (now - self._lane_protect_t) > 0.5:
                        self._lane_protect_t = now
                        log.warning("【车道保护】实际偏移 %.0fpx ≥ 上限%.0f+20，"
                                    "绕锥固定舵角回中（防止出车道）", _phys, _lim)
            self.last_steer = self.pd.hold(_cmd, dt)
            # 固定舵角期间本来就不看视觉，不参与丢线计时，否则绕锥一结束
            # 就带着"已丢线 2 秒"的状态起跑，会立刻被降到最低速。
            self._lane_ok_t = now
            # 开环打舵，bias/误差没有意义：日志里必须显示 0，否则会被误读成"闭环在动"
            self.last_bias_total = 0.0
            self.last_err_ctrl = 0.0
            self.last_limit_px = 0.0

        # 2. 正常纯视觉巡线（经感知信任门）
        elif perc is not None and perc.lane.valid:
            lane = perc.lane
            dual = (lane.left_px > 0.0 and lane.right_px > 0.0)
            # 2026-11-17：双线宽度物理校验。16:05 run 里锥桶段出现 27px 宽的"车道"
            # （真值 188px），conf 还是 0.95，中线和限幅全按它算 → 车被假坐标带走。
            wpx = float(lane.right_px - lane.left_px) if dual else -1.0
            bogus_w = bool(dual and 0.0 < wpx < self._min_lane_w)
            dec = self.trust.update(
                err=lane.error_px, conf=lane.confidence,
                steer_deg=self.last_steer, dual_line=dual, now=now)
            # 偏置（=目标横向落点）先过几何限幅，再算误差。
            # 不走这一步的话，bias 大于车道半宽就等于命令车横移出边界
            # （2026-11-15 14:16 run：bias=-110、半宽 85px，绕桩冲出左边界）。
            # ⚠ 2026-11-17 实车修正：限幅只能作用在**任务下发的横移量**上，
            # 不能连 base/auto-zero 的恒偏一起算。恒偏是"相机装偏/发车摆位"造成的
            # 读数偏移（车摆在正中也会读到 +29），它不代表任何横向位移。
            # 15:32 run 实测：az=+28.8、锥桶 bias=55 → 合计 83.8 被压到 52，
            # 真实横移只剩 52-28.8≈23px（≈15cm，本该 34cm），锥桶一直没绕过，
            # 3s 靠超时退出；同时巡航段还在不停刷 "偏置 +29 -> +28" 的假告警。
            # ---- 2026-11-18 17:03 恒偏可信门 ----
            # 17:02 run：过红绿灯起步后（36s~40s）err 连续 4 帧精确 `+0.0`、
            # conf=0.35 LOW_LIGHT / PRED，而 auto-zero 恒偏是 +25.5。
            # `error = 0 - 25.5 = -25.5` -> PD 吃 -25px -> 一路右打 ->
            # 车真往右偏（恢复真线后 err=+29.5）。用户："过了红绿灯老是往右边偏"。
            # 判据：**|err| < 8 且 conf < 0.5** —— 这种 0 不是"车真的居中"
            # （车真居中时读数≈恒偏 +25），而是"线看不见/预测帧给的默认 0"，
            # 这时候减恒偏等于凭空虚构成 25px 误差，必须让它不参与。
            _az_trust = not (abs(float(lane.error_px)) < 8.0
                             and float(lane.confidence) < 0.5)
            if not _az_trust and (now - self._az_skip_t) > 1.0:
                self._az_skip_t = now
                log.info("【恒偏暂停】err=%+.1f conf=%.2f 为退化读数（看不见线），"
                         "本帧不计恒偏 %+.0fpx（否则会凭空右打）",
                         float(lane.error_px), float(lane.confidence), self._az_bias)
            # 2026-11-27 10:17：阶段 4 不叠加 auto-zero 恒偏（用户要求"只在 phase 4 生效"）。
            # 其余阶段保持原样，避免动到人行道/红绿灯段已经调好的行为。
            _p4_skip = (int(getattr(out, "phase", -1)) == 4)
            const_bias = self.base_bias_px + (
                self._az_bias if (_az_trust and not _p4_skip) else 0.0)
            state_name = getattr(out.state, "name", "") or str(out.state)
            # ---- 过红灯后收紧限幅（2026-11-19 17:00 用户要求）----
            # "过了红绿灯起步 3s 后面 err 严格限制（到）15"：红灯停完重新起步，
            # 3 秒之后把喂给 PD 的净误差上限从 25 收紧到 15（此后一直保持）。
            # 目的：过灯那一段视觉常带 30~50px 假偏（行人/影子/车道线重配），
            # 25px 的额度会打出 3° 以上的舵，车就"过完灯直接偏"。
            # 只在**真的停过 SIGNAL_STOP**后生效（--phase 4 直接测试不会被误触发）。
            if "SIGNAL" in state_name:
                self._in_signal = True
            elif self._in_signal:
                self._in_signal = False
                self._post_signal_t = now
                log.info("【过灯限幅】红绿灯停车结束，%.1fs 后 err 上限收紧到 %.0fpx",
                         self._post_signal_sec, self._post_signal_err)
            # 任何停车状态退出都算一次"起步"（人行道/红绿灯/发车前等待/急停）：
            # 起步头几秒冻结舵角=放弃修正，见下方【起步豁免】。
            _stopped_now = ("_STOP" in state_name) or state_name.startswith("WAIT_") \
                or state_name == "PARKED"
            if _stopped_now:
                self._was_stopped = True
            elif self._was_stopped:
                self._was_stopped = False
                self._stop_exit_t = now
                log.info("【起步豁免】离开停车状态（-> %s），%.1fs 内不冻结舵角（只限幅 %.0fpx）",
                         state_name, self._freeze_guard_sec, self._max_ctrl_err)
            limit = 0.0
            # 2026-11-18：泊车段也给硬上限（停车区没有可靠车道线，不用几何计算，
            # 只用固定安全值），保证"不管横移参数怎么调都不会顶出车道"。
            # 16:40 修正口径：上限 = **目标横移 +30px 余量**。原来直接拿 30px 当
            # 绝对上限，刚进 PARK_ALIGN 时 phys=55px（车还没开始横移、离目标 36cm）
            # 就被判"过冲"，日志每 1s 刷一次假告警，还会误导现场去查车道宽度。
            # 现在的语义：允许横移到目标点，再往外 30px 才算真出界。
            if self._guard_on and "PARK" in state_name and self._park_limit_px > 0.0:
                limit = self._park_limit_px + abs(float(out.steer_bias_px))
            elif self._guard_on and "PARK" not in state_name:
                if not bogus_w:
                    raw = lane_target_limit(
                        lane.left_px, lane.right_px, self._hw_fallback,
                        self._car_half_px, self._edge_margin_px,
                        self._limit_lo, self._limit_hi, lane.center_px)
                    # 中位数滤波：车道半宽单帧估计错（单线/贴边/补全异常）时，
                    # 上限不会跟着跳。16:05 run 的 50→28→47 就是这么来的。
                    self._limit_hist.append(raw)
                if self._limit_hist:
                    limit = sorted(self._limit_hist)[len(self._limit_hist) // 2]
                else:
                    # 2026-11-18 15:53：历史为空（刚发车 / 这一段全被判误配）时，
                    # 原来 limit 会留 0。0 在 bias_with_guard 里表示"不限幅"，
                    # 但日志会打 `【横向限幅】横移 -55 -> -0px（安全上限 0px）`，
                    # 看着像避障被清零，实车排查极容易被带偏。这里用配置半宽兜底算一个。
                    limit = lane_target_limit(
                        -1.0, -1.0, self._hw_fallback,
                        self._car_half_px, self._edge_margin_px,
                        self._limit_lo, self._limit_hi)
                # 绕锥段给物理下限：hw 估小的时候不能把避障量也一起砍掉
                if limit > 0.0 and "CONE" in state_name and self._cone_limit_floor > 0.0:
                    limit = max(limit, self._cone_limit_floor)
                if limit > 0.0 and abs(float(out.steer_bias_px)) > limit and (now - self._guard_warn_t) > 1.0:
                    self._guard_warn_t = now
                    log.warning(
                        "【横向限幅】横移 %+.0f -> %+.0fpx（安全上限 %.0fpx，防出跑道）",
                        float(out.steer_bias_px),
                        math.copysign(limit, float(out.steer_bias_px)), limit)
            if limit > 0.0:
                self._limit_mem = limit      # 2026-11-18：给 open 分支的车道保护用
            bias_total, _extra = bias_with_guard(out.steer_bias_px, const_bias, limit)
            error = lane.error_px - bias_total
            # 2026-11-18 发车稳定窗口：发车前 N 秒把 PD 吃的误差钳到 ±10px。
            # 真实的小偏差照常纠，假的大跳变（+59→+9）不会变成猛打舵；
            # last_err_ctrl 记的就是限幅后这个值（PD 真正吃的，与字段定义一致）。
            _elapsed = (now - self._launch_t) if self._launch_t >= 0.0 else -1.0
            _err_limited = limit_launch_error(
                error, _elapsed, self._launch_stab_sec, self._launch_max_err)
            if _err_limited != error:
                if (now - self._launch_warn_t) > 0.5:
                    self._launch_warn_t = now
                    log.info("【发车稳定】视觉误差 %+.0fpx -> 限幅 %+.0fpx（发车 %.1fs 内）",
                             error, _err_limited, _elapsed)
                error = _err_limited
            # 2026-11-18：全程兜底限幅。发车窗口更严(10)，这里 25 只在窗口外起作用。
            # 只钳送进 PD 的净误差；main 日志的 err= 仍是视觉真值，供复盘。
            # 连续超限计数：偶发单帧 -> 硬钳；连续超限 -> 半量放行
            # 2026-11-18：限幅上限 = 视觉上限 + |主动横移量|。
            # 用户要求"避障量直接累加到 err"，但绝不能用"先钳视觉误差再减偏置"
            # 那种写法——钳完视觉误差后反馈就断了，PD 会一直朝一边打（仿真冲出 135cm）。
            # 正确做法：误差里含偏置，限幅窗口跟着偏置一起平移放大，
            # 净误差超过"25 + |bias|"才算真的跑偏。
            _clamp_px = (self._max_ctrl_err + abs(_extra)) if self._max_ctrl_err > 0.0 else 0.0
            # 过红灯起步 3s 后：上限收紧到 post_signal_strict_err_px（默认 15）并一直保持；
            # 窗口仍随主动横移量平移，避障/泊车不受影响。
            _base_clamp = _clamp_px
            _clamp_px = post_signal_clamp(
                _clamp_px, now, self._post_signal_t, self._post_signal_sec,
                self._post_signal_err, abs(_extra))
            if _clamp_px < _base_clamp and not self._post_strict_on:
                self._post_strict_on = True
                log.info("【过灯限幅】已生效：err 上限 %.0fpx（原 %.0fpx）",
                         self._post_signal_err, self._max_ctrl_err)
            _hard_px = (self._ctrl_hard_cap + abs(_extra)) if self._ctrl_hard_cap > 0.0 else 0.0
            # 2026-11-28 12:13：锥桶段按 cone_ctrl_err_px 放开（只在 CONE_* 生效）。
            # 硬上限同步放大，否则 _hard_px=50 会把 80px 的绕锥目标又钳回去。
            if self._cone_ctrl_err > 0.0 and "CONE" in state_name:
                _clamp_px = max(_clamp_px, self._cone_ctrl_err)
                _hard_px = max(_hard_px, self._cone_ctrl_err * 2.0)
            # 2026-11-19 15:57 用户定案：**不分置信度，一律 25px**。
            # 曾试过"高置信双线放宽到 70px"，用户否决；这里不再有按 conf 放开的分支。
            # 想临时放开就把 config 的 max_ctrl_err_px / max_ctrl_err_hard_cap_px 改大。
            if _clamp_px > 0.0 and abs(error) > _clamp_px:
                self._ctrl_over_cnt += 1
            else:
                self._ctrl_over_cnt = 0
            _clamped = clamp_ctrl_error(
                error, _clamp_px, self._ctrl_over_cnt,
                self._ctrl_over_confirm, self._ctrl_over_ratio, _hard_px)
            if _clamped != error:
                if (now - self._ctrl_warn_t) > 1.0:
                    self._ctrl_warn_t = now
                    if self._ctrl_over_cnt >= self._ctrl_over_confirm:
                        log.warning("【误差限幅】净误差 %+.0fpx -> %+.0fpx"
                                    "（连续%d帧超限，超出半量放行, 上限 %.0fpx）",
                                    error, _clamped, self._ctrl_over_cnt, _clamp_px)
                    else:
                        log.info("【误差限幅】净误差 %+.0fpx -> %+.0fpx"
                                 "（上限 %.0fpx, conf=%.2f）",
                                 error, _clamped, _clamp_px,
                                 float(getattr(lane, "confidence", 0.0)))
                error = _clamped
            # ---- 横向过冲告警（2026-11-17）----
            # 车相对车道中心的**实际**偏移 = err - 恒偏。它超过几何上限，说明
            # 车道半宽被估大（hw 抖动）或视觉给了错线 —— 这是"冲出跑道"的唯一直前兆，
            # 比事后看录像早 1~2 秒。只在限幅启用时有意义。
            if limit > 0.0:
                # 同样只看"净偏移"：避障要求偏 55px 不是过冲
                phys = float(lane.error_px) - const_bias - _extra
                if abs(phys) > limit + self._overshoot_px and (now - self._over_warn_t) > 1.0:
                    self._over_warn_t = now
                    log.warning(
                        "【横向过冲】实际偏移 %+.0fpx 超上限 %.0fpx（多出 %.0fcm）"
                        "——查车道宽度估计/视觉是否给错线",
                        phys, limit, (abs(phys) - limit) * 0.66)
            self.last_bias_total = bias_total
            self.last_err_ctrl = error
            self.last_limit_px = limit
            # ---- 2026-11-18 大误差持续 -> 冻结舵角（不采纳）----
            # 日志证据：13:21 run 出界时 phys=-86px(30cm)，PD 被限幅到 -25 还在朝
            # 同一方向推，越推越出界。判据用 phys（已扣恒偏），双档：
            #   |phys| > 25 持续 1.0s  或  > 35 持续 0.5s  -> 冻结（保持舵角 + 降速）
            # 回到 <= 25 立即解冻；单次冻结超过 freeze_max_sec 强制解冻（防卡死）。
            # 2026-11-18：判据要用"净偏移" = 实际偏移 - 主动横移量。
            # 绕锥时车本来就要偏 30~37px，用 phys 直判会立刻触发"大误差回正"，
            # 14:09 run 就是这么把避障动作硬生生掐断的（-88px 时舵回中）。
            _phys = float(lane.error_px) - const_bias
            _pa = abs(_phys - _extra)
            _thr, _hold = freeze_threshold(
                _pa, self._freeze_px, self._freeze_sec,
                self._freeze_hard_px, self._freeze_hard_sec)
            # 2026-11-19 15:57 用户定案：冻结/回正阈值也不分置信度（曾有按 conf 放宽的分支，已删）
            # 2026-11-18 16:40：**泊车段整体豁免**。泊车动作本身就是"持续朝一侧
            # 打舵横移换格"，_pa 在刚进段时必然 = "起点偏差 + 目标横移"（实车
            # 16:37 run：_pa=55px），0.5s 就触发回正 —— 舵被掰回 111°+5.5°，
            # 横移中断 1.1s（日志 33.737 冻结 -> 34.836 解除），车最后斜着入库，
            # 用户看到的就是"往左打了一点但是没回正"。
            # 泊车不需要这个兜底：有 park_limit_px 兜出界、有挡板/胶带兜停车。
            _park_state = "PARK" in state_name
            # ---- 2026-11-19 17:20 用户要求 A：起步后 3s 内不"放弃修正" ----
            # 现场 17:16 run：人行道停完起步，err -18 → -22 → -34，ctl 被限幅在 -25，
            # 一到 -35 就触发【大误差回正】冻结舵角 —— 车带着 6~11cm 偏差直行，
            # 随后丢线走 PRED，看起来就是"过完人行道/红绿灯就偏"。
            # 起步头 3 秒里舵本来就在往正确方向打，此时冻结等于亲手放弃修正。
            # 只豁免这一段，3 秒后照旧生效（防真出界）。
            _launch_guard = launch_guard_active(
                now, (self._launch_t, self._stop_exit_t), self._freeze_guard_sec)
            if _launch_guard and not _park_state and "CONE" not in state_name:
                if self._frozen:
                    self._frozen = False
                self._big_err_since = None
                if _pa > _thr and (now - self._guard_log_t) > 1.0:
                    self._guard_log_t = now
                    log.info("【起步豁免】偏移 %+.0fpx 超过回正阈值 %.0fpx，"
                             "但起步保护期内不冻结舵角（继续修）", _phys, _thr)
            elif _park_state:
                if self._frozen:
                    self._frozen = False
                self._big_err_since = None
            elif _pa > _thr:
                if self._big_err_since is None:
                    self._big_err_since = now
                if (not self._frozen) and (now - self._big_err_since) >= _hold:
                    self._frozen = True
                    self._freeze_t = now
                    log.warning("【大误差回正】实际偏移 %+.0fpx 持续 %.1fs(>%.0fpx)，"
                                "舵角回正、不再追这个误差（保持原速）",
                                _phys, now - self._big_err_since, _thr)
            else:
                self._big_err_since = None
                if self._frozen:
                    self._frozen = False
                    log.info("【大误差回正】解除：实际偏移 %+.0fpx（回到 %.0fpx 内）",
                             _phys, self._freeze_px)
            if self._frozen and (now - self._freeze_t) > self._freeze_max_sec:
                self._frozen = False
                self._big_err_since = None
                log.warning("【大误差回正】已 %.1fs，强制交回 PD（防一直回正中直行）",
                            self._freeze_max_sec)

            if self._frozen:
                # 2026-11-18 回正 = 舵机朝**车道中心**反打一个小角度。
                # 纯回中（只把舵摆到 111°）不够：航向没变，车会沿已经偏掉的
                # 方向继续走（13:32 run 2s 到期时偏移还有 -22px，几乎没回来）。
                # 这里朝中心多打 freeze_recenter_deg(4°)，把车头真正摆回来；
                # 角度刻意给小，万一视觉是假线也不至于把车甩到另一侧。
                # 符号：error_px>0 = 车偏右 = 需要左打(舵角变大)，与 phys 同号。
                # 2026-11-18：角度按偏移量放大。固定 4° 修不动 28cm 的偏移
                # （13:40 run 回正 1 秒只追回 20px）。基准 4°，每多 10px 偏移加 1°，
                # 上限 10°：-85px -> 10°，-40px -> 5.5°，-25px -> 4°。
                _deg = self._freeze_recenter_deg
                if _pa > self._freeze_px:
                    _deg = min(self._freeze_recenter_max_deg,
                               _deg + (_pa - self._freeze_px) * 0.1)
                _rev = self.center_deg + math.copysign(_deg, _phys)
                self.last_steer = self.pd.hold(_rev, dt)
                speed_scale = min(speed_scale, self._freeze_speed_scale)
            elif dec.force_center:
                # 发散自救：回正 + 降速，让画面重新稳定（不是回中"停车"，仍在巡线）
                self.last_steer = self.pd.hold(self.center_deg, dt)
                speed_scale = dec.speed_scale
                self._lane_ok_t = now
            elif dec.kp_scale <= 1e-6:
                # 感知不可信：保持当前舵角。车已经在按这个舵角运动，
                # 保持是最小扰动；回中或继续追旧误差都会额外引入一次阶跃。
                # 不刷新 _lane_ok_t：低置信等于"看不清"，同样要降速。
                self.last_steer = self.pd.hold(self.last_steer, dt)
            else:
                # 误差按授权比例缩放 = kp 降权；bias 一起缩放（低信用时不该猛横移）
                # 2026-11-17：绕锥段对低置信更严。实车 16:05 run 里，车一开始横移
                # 车道估计就掉到 conf 0.12~0.45，err 从 +40 一路"回落"到 0 ——
                # 不是车回正了，是线估计跟着车头一起转。这种帧拿去算舵角会主动
                # 反打，把已经让出去的横移又收回来。这里改成"保持舵角，等线恢复"。
                if bogus_w:
                    # 车道宽度物理上不可能这么窄：这一帧的中线是假的，保持舵角。
                    self.last_steer = self.pd.hold(self.last_steer, dt)
                    if (now - self._bogus_warn_t) > 1.0:
                        self._bogus_warn_t = now
                        log.warning("【车道宽度异常】双线仅 %.0fpx（<%.0fpx 视为误配），"
                                    "本帧保持舵角不追线", wpx, self._min_lane_w)
                elif (state_name == "CONE_SLALOM" and self._cone_min_conf > 0.0
                        and float(lane.confidence) < self._cone_min_conf):
                    self.last_steer = self.pd.hold(self.last_steer, dt)
                    # 不算"看清线"：丢线降速继续生效，但也不刷新，避免误判为正常
                else:
                    self.last_steer = self.pd.update(error * dec.kp_scale, dt)
                    self._lane_ok_t = now

        # 3. 丢线保持（舵角不变，速度由下面的渐进降速接管）
        else:
            self.last_steer = self.pd.hold(self.last_steer, dt)
            self.last_bias_total = 0.0
            self.last_err_ctrl = 0.0
            self.last_limit_px = 0.0

        # ---- 丢线渐进降速 ----
        # 用"距最后一次看清线的时间"而不是帧数：视觉是 20fps、控制是 50Hz，
        # 用帧数会算快 2.5 倍；用时间则与帧率、与掉帧都无关。
        lost_sec = now - self._lane_ok_t
        if lost_sec <= self.lost_slow_sec:
            target_scale = 1.0
        else:
            span = max(1e-3, self.lost_deep_sec - self.lost_slow_sec)
            k = min(1.0, (lost_sec - self.lost_slow_sec) / span)
            target_scale = 1.0 - (1.0 - self.lost_speed_scale) * k
        # 一阶平滑：50Hz、alpha=0.15 时时间常数约 0.13s，PWM 不会一顿一顿
        self._lost_scale += self._lost_alpha * (target_scale - self._lost_scale)
        speed_scale *= self._lost_scale

        self.last_mode = int(out.mode)
        speed = float(out.speed_pwm)
        if speed_scale < 1.0:
            # PWM 是"相对 neutral 的油门量"，只能向 neutral 插值，不能直接乘
            # （12200 * 0.6 = 7320 会跑到刹车/反转区，见 control/pwm.py apply()）
            speed = self.neutral_pwm + (speed - self.neutral_pwm) * speed_scale
        # ---- 累计转向保护 ----
        yaw_rate, imu_ok = self._imu_yaw_rate(now)
        act = self.turn_guard.step(
            now, dt, self.last_steer, state_name, yaw_rate, imu_ok,
            active=(int(out.mode) == 1 and self.turn_guard.matches(state_name)))
        if act == "straight":
            # 强制回中 + 降到蠕行：先止住旋转，别让它继续画圈
            self.last_steer = self.pd.hold(self.center_deg, dt)
            # 注意：slalom/creep 的 PWM 本来就在中位以下，向中位插值会**加速**。
            # 只对中位以上的油门做缩放，中位以下原样保留。
            if speed > self.neutral_pwm:
                speed = self.neutral_pwm + (speed - self.neutral_pwm) * self.turn_guard.creep_scale
        elif act == "stop":
            # 累计转角已经超硬限：直接刹停，宁可停 1.2s 也别冲出赛道
            self.last_mode = 2
            self.last_steer = self.center_deg
            self.actuator.apply(self.center_deg, self.actuator.brake_pwm, 2)
            return

        self.actuator.apply(self.last_steer, speed, int(out.mode))

    def _imu_yaw_rate(self, now: float):
        """返回 (偏航角速度 °/s, 是否可信)。IMU 没连/频率低就用舵角估算。"""
        try:
            st, stamp, _ = self.imu_slot.get()
        except Exception:
            return 0.0, False
        if st is None or not bool(getattr(st, "ok", False)):
            return 0.0, False
        if float(getattr(st, "hz", 0.0) or 0.0) < 5.0:
            return 0.0, False
        if float(getattr(st, "last_rx", 0.0) or 0.0) > 0.0 and (now - float(st.last_rx)) > 0.5:
            return 0.0, False
        return float(getattr(st, "yaw_rate", 0.0) or 0.0), True

    def _brake(self) -> None:
        self.last_mode = 2
        self.actuator.apply(self.last_steer, self.actuator.brake_pwm, 2)
