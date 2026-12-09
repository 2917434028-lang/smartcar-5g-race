"""横向 PID 控制（任务书 4.5）。

方向约定（实车 2026-11-14 确认）：
    steer_deg > center_deg  -> 左打舵
    error_px  > 0           -> 车偏右 -> 需要左打舵
    error_px = 画面中心 - 车道中心（见 common.LaneInfo）

2026-11-14 重写说明（旧版是运行时猴补丁 _install_pd_v2）：
  1. D 项按 dt 归一化：旧版 kd*(e-last_e) 在控制环频率变化时增益会整体漂移，
     而视觉 30Hz / 控制 50Hz，误差每 2~3 个控制周期才更新一次，D 会周期性猛踢。
  2. D 项低通可选（d_alpha，默认 1.0 = 不滤波）：误差已在视觉侧做过 EMA+限速，
     这里默认不二次滤波，避免"目标舵角先冲高再回落"造成的回打过冲。
  3. 积分门控 + 抗饱和，并且误差过零或符号翻转时清积分 —— 旧版积分在
     引擎切换/停车/绕锥后仍保留，会持续往旧方向推，是"跑一会打方向打过了"的根因。
  4. 状态切换可只清记忆而不动当前舵角（clear_memory），避免回中 jerk。
"""

from __future__ import annotations


class PDController:
    def __init__(
        self,
        kp: float = 0.14,
        kd: float = 0.10,
        center_deg: float = 111.0,
        error_limit_px: float = 260.0,
        steer_rate_deg_s: float = 240.0,
        steer_min_deg: float = 86.0,
        steer_max_deg: float = 130.0,
        ki: float = 0.0,
        dead_px: float = 0.0,
        i_gate_px: float = 45.0,
        i_lim_deg: float = 4.0,
        d_alpha: float = 1.0,
        dt_ref: float = 0.02,
        d_lim_deg: float = 3.0,
        kd_rate: float = 0.0,
        d_rate_alpha: float = 0.3,
        pure_pd: bool = False,
    ) -> None:
        self.kp = float(kp)
        self.kd = float(kd)
        self.ki = float(ki)
        # ---- 2026-11-19：1029 纯 PD 模式（control.algo=m1029 时启用）----
        # 与 _x1029/control/pd.py 逐行等价：
        #   raw = center + kp*e + kd*(e - last_e)   （D 项**不除 dt**、不做低通、不限幅）
        # 差异全部关掉：ki 积分（=0）、dead_px（=0）、dt 归一化、d_alpha、d_lim。
        # 为什么保留开关而不是直接删：老路径还要做 A/B，删了就没对照了。
        self.pure_pd = bool(pure_pd)
        self.center_deg = float(center_deg)
        self.error_limit_px = float(error_limit_px)
        self.steer_rate_deg_s = float(steer_rate_deg_s)
        self.steer_min_deg = float(steer_min_deg)
        self.steer_max_deg = float(steer_max_deg)
        self.dead_px = float(dead_px)
        self.i_gate_px = float(i_gate_px)
        self.i_lim_deg = float(i_lim_deg)
        self.d_alpha = min(1.0, max(0.05, float(d_alpha)))
        self.dt_ref = max(1e-3, float(dt_ref))
        # D 项限幅：hold() 之后 last_error 归零，恢复巡线的那一帧 e 会从 0 突变，
        # 未限幅时 kd*(e/dt) ≈ 0.13*e 度（e=50px -> 6.5°），等于一次隐藏的猛打舵。
        self.d_lim_deg = max(0.0, float(d_lim_deg))

        # ---- 真微分（2026-11-20 14:45，只作用于 pure_pd/m1029）----
        # 1029 原式 D = kd*(e-last_e) 是"每帧变化量"，30fps 下稳态摆动时
        # 每帧误差只变 1~2px -> D 只有 0.1~0.2°，等于**没有阻尼**。
        # 位置环因此欠阻尼：30px 误差打 3° 舵 -> 1 秒偏航 10°+ -> 冲过中心线
        # -> 误差反向 -> 反向再打，形成 2~4 秒周期的死亡摇摆（现场实测）。
        # 这里补一个按时间归一化的微分：D = kd_rate * de/dt（单位 度/(px/s)），
        # 先做一阶低通压视觉噪声，再限幅。kd_rate=0 = 完全回到 1029 原行为。
        self.kd_rate = max(0.0, float(kd_rate))
        self.d_rate_alpha = min(1.0, max(0.05, float(d_rate_alpha)))
        self._rate_filt = 0.0
        # 第一帧不吃微分：last_error 初值 0，err=40 会被算成 1200px/s 的假速率。
        # clear_memory/hold 会把 last_error 归零，必须同时把这里也打回 False。
        self._d_ready = False

        self.last_error = 0.0
        self.steer_deg = self.center_deg
        self._i = 0.0
        self._d_filt = 0.0

    # ------------------------------------------------------------------ 状态
    def reset(self, angle: float = None) -> float:
        """完全复位（遥控模式每帧调用）：积分/微分清零，舵角回到中位或给定值。"""
        self.clear_memory()
        target = self.center_deg if angle is None else float(angle)
        self.steer_deg = self._clamp_steer(target)
        return self.steer_deg

    def clear_memory(self) -> None:
        """只清积分与微分记忆，保留当前舵角（任务状态切换时用）。"""
        self._i = 0.0
        self._d_filt = 0.0
        self._rate_filt = 0.0
        self._d_ready = False
        self.last_error = 0.0

    def seed_error(self, error_px: float) -> None:
        """把 D 项的参考值预置成当前误差 —— 下一帧 D 贡献为 0。

        为什么需要（2026-11-19 用户指出）：
            hold() 每次都会把 last_error 清 0。停车回中 / 丢线保持 / 绕锥开环
            之后恢复循迹的第一帧，如果 err=50px，纯 PD 会算
                kd * (50 - 0) = 0.10 * 50 = 5°
            等于凭空踢一脚舵。车本来已经摆正，这一脚就是"过完红绿灯突然偏"。
            恢复前调用本方法把参考值设成当前 err，则第一帧退化成纯 P，
            第二帧起 D 项正常（那时 e-last_e 才是真实变化率）。
        """
        self.last_error = max(-self.error_limit_px,
                              min(self.error_limit_px, float(error_px)))
        # 真微分的低通也要清：否则 hold 期间的 0 会被当成"误差在快速收敛"
        self._rate_filt = 0.0
        self._d_ready = True        # 参考值已就位，下一帧起 D 项正常

    def _clamp_steer(self, deg: float) -> float:
        return max(self.steer_min_deg, min(self.steer_max_deg, float(deg)))

    # ------------------------------------------------------------------ 控制
    def update(self, error_px: float, dt: float) -> float:
        dt = max(1e-3, min(0.2, float(dt)))
        e = max(-self.error_limit_px, min(self.error_limit_px, float(error_px)))
        if self.pure_pd:
            # 1029 原版：D 项用"相邻帧误差差"，不除 dt（语义是"每帧变化量"，
            # 不是"每秒变化率"）。50Hz 下等价于 kd*0.02*de/dt，数值上接近
            # 老路径 dt=0.02 时的结果，但少了 d_lim 截断和一阶低通 ——
            # 大跳变会完整传给舵机，所以跳变保护必须在**误差侧**做（见 loop）。
            raw = self.center_deg + self.kp * e + self.kd * (e - self.last_error)
            # 2026-11-20 14:45：补一个**按时间归一化**的微分（kd_rate>0 才生效）。
            # 符号：err>0（车偏右）且正在变小（de/dt<0）-> D<0 -> 少打左舵，
            # 提前回舵，这正是欠阻尼系统缺的那部分阻尼。
            if self.kd_rate > 0.0 and not self._d_ready:
                self._d_ready = True                       # 首帧只播种，不算微分
            elif self.kd_rate > 0.0:
                rate = (e - self.last_error) / dt          # px/s
                self._rate_filt += self.d_rate_alpha * (rate - self._rate_filt)
                d_rate = self.kd_rate * self._rate_filt
                if self.d_lim_deg > 0.0:
                    d_rate = max(-self.d_lim_deg, min(self.d_lim_deg, d_rate))
                raw += d_rate
            self.last_error = e
            target = self._clamp_steer(raw)
            max_step = self.steer_rate_deg_s * dt
            delta = max(-max_step, min(max_step, target - self.steer_deg))
            self.steer_deg += delta
            return self.steer_deg
        if abs(e) < self.dead_px:
            e = 0.0

        # 误差过零 / 符号翻转：说明换引擎或刚绕过障碍，旧积分方向已失效。
        if e * self.last_error < 0.0:
            self._i = 0.0
            self._d_filt = 0.0

        # D 项：按 dt 归一化，kd 不再随控制环频率漂移；可选一阶低通。
        d_raw = (e - self.last_error) / dt
        self._d_filt += self.d_alpha * (d_raw - self._d_filt)
        d_term = self.kd * self.dt_ref * self._d_filt
        if self.d_lim_deg > 0.0:
            d_term = max(-self.d_lim_deg, min(self.d_lim_deg, d_term))

        # I 项：只在小误差区间累积，大误差时快速衰减，避免绕锥/弯道积分饱和。
        if abs(e) <= self.i_gate_px:
            self._i += e * dt
            cap = self.i_lim_deg / max(1e-6, self.ki) if self.ki > 0 else 0.0
            self._i = max(-cap, min(cap, self._i))
        else:
            self._i *= 0.90
        i_term = self.ki * self._i

        raw = self.center_deg + self.kp * e + d_term + i_term
        # 抗饱和：已经顶到机械限位且误差还在往限位方向推，不再继续攒积分。
        if (raw > self.steer_max_deg and e > 0.0) or (raw < self.steer_min_deg and e < 0.0):
            self._i *= 0.98
        self.last_error = e

        target = self._clamp_steer(raw)
        max_step = self.steer_rate_deg_s * dt
        delta = max(-max_step, min(max_step, target - self.steer_deg))
        self.steer_deg += delta
        return self.steer_deg

    def hold(self, angle_deg: float, dt: float) -> float:
        """按斜率限幅直接逼近目标角（固定舵角/摆正/丢线保持用）。"""
        dt = max(1e-3, min(0.2, float(dt)))
        target = self._clamp_steer(angle_deg)
        max_step = self.steer_rate_deg_s * dt
        delta = max(-max_step, min(max_step, target - self.steer_deg))
        self.steer_deg += delta
        self.last_error = 0.0
        self._d_filt = 0.0
        self._i *= 0.95
        self._rate_filt = 0.0
        self._d_ready = False       # hold 把 last_error 清 0，恢复首帧不许算微分
        return self.steer_deg
