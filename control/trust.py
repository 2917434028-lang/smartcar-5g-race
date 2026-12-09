"""感知信任门 + 闭环发散自救（2026-11-14）。

## 为什么需要这一层

视频回放是**开环**：每帧 err 是录制时的真值，你算出什么舵角都不会改变
下一帧输入。所以录制视频里"某一帧跑偏"只是曲线上的一个毛刺。

实车是**闭环**：err = f(车相对车道的位置)，而舵角会改变车的位置。于是

    一次误检 -> 打舵 -> 车头偏转 -> 画面里车道更偏 -> err 更大 -> 再打舵

形成正反馈。这正是"录的视频跑偏没事、实车一下输错就把车带跑"的原因。
`vision/pipeline.py` 里的阶跃门（+HOLD）只能压住**第一帧**；如果误检持续
或者车已经被打出角度，还需要控制侧按感知可信度收回权限。

## 两道门

1. **权限门（permission）**：把 `LaneInfo.confidence` 接到控制增益上。
   - conf >= conf_ok          : 全权（kp_scale=1）
   - conf_low <= conf < ok    : 线性降权（0~1）
   - conf <  conf_low         : 0 权限 —— 保持当前舵角（hold），不新增打舵
   单线（left_px/right_px 有一条为 -1）再乘 single_scale，因为单线补全
   的车道中心是"用半车道宽推出来的"，不是看到的。

2. **发散自救（rescue）**：只有"感知自己也可疑"时才允许判定发散 ——
   判据是「舵已经朝该方向打出去 ≥diverge_steer_deg，持续 ≥diverge_sec，
   而 |err| 比这轮起点还增大 ≥diverge_growth_px」。此时回正 + 降速
   rescue_sec，让画面重新稳定后再闭环。

   刻意**不**用"err 变大就自救"：真实弯道打舵不足时 err 也会变大，那时
   回正等于放弃转向。所以必须叠加感知可疑（低置信 / 单线）这个条件。

## 边界

本模块只做逻辑与时序，不含任何物理量。`steer_deg` 的方向语义沿用
`control/pd.py`：steer_deg > center_deg = 左打舵，err > 0 = 车偏右。
这两条是实车约定，仿真无法验证（见项目验收标准第 3 条）。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrustDecision:
    """一帧的控制授权结果。"""

    kp_scale: float = 1.0      # 误差缩放（等价于 kp 降权），0 = 完全不听视觉
    force_center: bool = False # 自救中：舵角回中位
    speed_scale: float = 1.0   # 速度缩放（向 neutral 插值，见 control/pwm.py）
    reason: str = "ok"         # ok / low_conf / single_line / rescue


class LaneTrustGate:
    def __init__(self, control_cfg: dict) -> None:
        c = control_cfg or {}
        self.conf_ok = float(c.get("trust_conf_ok", 0.55))
        self.conf_low = float(c.get("trust_conf_low", 0.30))
        self.single_scale = float(c.get("trust_single_scale", 0.5))
        self.center_deg = float(c.get("center_deg", 111.0))

        self.diverge_steer_deg = float(c.get("trust_diverge_steer_deg", 3.0))
        self.diverge_err_px = float(c.get("trust_diverge_err_px", 25.0))
        self.diverge_sec = float(c.get("trust_diverge_sec", 0.8))
        self.diverge_growth_px = float(c.get("trust_diverge_growth_px", 15.0))
        self.rescue_sec = float(c.get("trust_rescue_sec", 0.5))
        self.rescue_speed_scale = float(c.get("trust_rescue_speed_scale", 0.6))
        self.cooldown_sec = float(c.get("trust_cooldown_sec", 1.0))
        # 大误差超时降速：不判"谁的错"，对两种情况都安全 ——
        # 真大弯道该降速，持续误检也靠降速减少伤害（见 update 内注释）。
        self.large_err_px = float(c.get("trust_large_err_px", 50.0))
        self.large_err_sec = float(c.get("trust_large_err_sec", 1.0))
        self.large_err_speed_scale = float(c.get("trust_large_err_speed_scale", 0.7))
        self._large_t0: float | None = None

        self.rescue_count = 0
        self.last_reason = "ok"
        self._probe_t0: float | None = None
        self._probe_err0 = 0.0
        self._probe_dir = 0
        self.rescue_until = -1.0
        self.cooldown_until = -1.0
        self._large_t0 = None

    # ------------------------------------------------------------------ 状态
    def reset(self) -> None:
        self.rescue_count = 0
        self.last_reason = "ok"
        self._probe_t0 = None
        self._probe_err0 = 0.0
        self._probe_dir = 0
        self.rescue_until = -1.0
        self.cooldown_until = -1.0
        self._large_t0 = None

    # ------------------------------------------------------------------ 主逻辑
    def update(
        self,
        *,
        err: float,
        conf: float,
        steer_deg: float,
        dual_line: bool,
        now: float,
    ) -> TrustDecision:
        err = float(err)
        conf = float(conf)

        # ---- 1. 自救窗口优先（此时完全不听视觉，直接回中） ----
        if now < self.rescue_until:
            self.last_reason = "rescue"
            return TrustDecision(0.0, True, self.rescue_speed_scale, "rescue")

        # ---- 2. 权限门 ----
        if conf >= self.conf_ok:
            scale = 1.0
            reason = "ok"
        elif conf >= self.conf_low:
            span = max(1e-6, self.conf_ok - self.conf_low)
            scale = (conf - self.conf_low) / span
            reason = "low_conf"
        else:
            scale = 0.0
            reason = "low_conf"
        if not dual_line:
            scale *= self.single_scale
            reason = "single_line" if scale > 0.0 else reason

        # ---- 3. 发散探测：只在"感知可疑"时启用 ----
        applied = float(steer_deg) - self.center_deg
        doubt = (conf < self.conf_ok) or (not dual_line)
        same_dir = (err * applied) > 0.0
        engaged = (doubt and same_dir
                   and abs(applied) >= self.diverge_steer_deg
                   and abs(err) >= self.diverge_err_px)

        if engaged:
            direction = 1 if applied > 0 else -1
            if self._probe_t0 is None or self._probe_dir != direction:
                # 探测起点：记录开始"努力打舵"时的误差幅值
                self._probe_t0 = now
                self._probe_err0 = abs(err)
                self._probe_dir = direction
            elif (now - self._probe_t0) >= self.diverge_sec and \
                    abs(err) >= self._probe_err0 + self.diverge_growth_px:
                # 打了这么久，误差还在往同方向涨 -> 判定发散，自救
                self.rescue_count += 1
                self.rescue_until = now + self.rescue_sec
                self.cooldown_until = self.rescue_until + self.cooldown_sec
                self._probe_t0 = None
                self._probe_dir = 0
                self.last_reason = "rescue_trigger"
                return TrustDecision(0.0, True, self.rescue_speed_scale, "rescue_trigger")
        else:
            self._probe_t0 = None
            self._probe_dir = 0

        # ---- 4. 大误差超时降速（不判归因，两种情况都安全） ----
        # 闭环注入仿真里"持续 1.5s +55px"这一档，阶跃门和信任门都判不出来：
        # 误差一直同向、置信度还高，视觉上无法区分"真急弯"和"一直认错线"
        # （见 tools/closed_loop_fault_inject.py 的结论）。既然分不清，
        # 就别硬分：|err| 持续超阈值 -> 降速。真急弯该降速，认错线时降速
        # 也能把发散速度砍掉一半以上。
        speed_scale = 1.0
        if abs(err) >= self.large_err_px:
            if self._large_t0 is None:
                self._large_t0 = now
            elif (now - self._large_t0) >= self.large_err_sec:
                speed_scale = self.large_err_speed_scale
                if reason == "ok":
                    reason = "large_err"
        else:
            self._large_t0 = None

        self.last_reason = reason
        return TrustDecision(scale, False, speed_scale, reason)
