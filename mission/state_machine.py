"""任务状态机（2026-11-15 调整版：锥桶更近触发 + 45s 后才开泊车 + 红绿灯稍晚停）。

[变更记录]
- 2026-11-14：锥桶改闭环偏置避障（steer_bias_px），泊车按挡板横向偏移闭环横移，
  人行道停车、红绿灯、发车挡板逻辑不动。
- 2026-11-15（本版）：
  · 锥桶触发距离收紧：cone_trigger_dist 1.2→0.8，cone_trigger_cy 0.46→0.52，
    更贴近锥桶才启动避障。
  · 新增 park_enable_after_sec=45.0：**发车满 45s 才允许进入泊车流程**。
    门控函数 _park_gate_open()，并在两处调用点接上：
      a) _st_cruise 阶段 4 -> 阶段 5 的判据；
      b) _st_cone_slalom 里提前跳 PARK_APPROACH 的判据。
    未满 45s 时一律继续巡航。
  · 人行道停车时长保持 10.0s 不变。
  · 红绿灯停止略微推后：signal_slow_w 0.08→0.10，signal_stop_w 0.22→0.28，
    灯画面占比更大（车更近）才触发急停。

方向约定（实车 2026-11-14 确认）：steer_deg > center_deg = 左打舵；
control.loop 里 error = lane.error_px - steer_bias_px，
所以 **bias>0 -> 车向右移，bias<0 -> 车向左移**。
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, fields as dataclass_fields
from enum import Enum
from typing import Dict, Optional

from common import MODE_ESTOP, MODE_REMOTE, Detection, MissionOutput, Perception

log = logging.getLogger("mission")

VERSION = "2026-11-17-turnguard"

# ---------------------------------------------------------------------------
# 阶段白名单：每个阶段只把"该阶段关心的检测"喂给状态机，其余一律过滤掉。
# ---------------------------------------------------------------------------
PHASE_ALLOW = {
    0: ("barrier",),                        # 发车：只认蓝色挡板
    1: ("crosswalk",),                      # 人行道：只认斑马线
    3: ("signal_red", "signal_green"),      # 红绿灯：只认灯
    # 2026-11-17：阶段 4 也要放行 barrier。_st_cone_slalom 会直接把状态切到
    # PARK_APPROACH 而**不改 phase**，此时若白名单里没有 barrier，接近段根本
    # 看不到挡板，选位只能拿到 UNKNOWN → 最后直行撞挡板（+100s）。
    4: ("cone", "park_tape", "barrier"),    # 锥桶阶段额外保留 park_tape 推进 + barrier 选位
    5: ("park_tape", "barrier"),            # 泊车区：黄线 + 挡板
}


class State(str, Enum):
    INIT = "INIT"
    WAIT_BARRIER_SEEN = "WAIT_BARRIER_SEEN"
    WAIT_BARRIER_GONE = "WAIT_BARRIER_GONE"
    CRUISE = "CRUISE"
    CROSSWALK_STOP = "CROSSWALK_STOP"
    SIGNAL_STOP = "SIGNAL_STOP"
    CONE_SLALOM = "CONE_SLALOM"
    CONE_RECOVER = "CONE_RECOVER"   # 绕过后渐变收 bias（决策层写死方向，控制层闭环收）
    # 2026-11-26 20:38 用户方案：简单时间序列 bias 避障（±A × leg），
    # 只把循迹 err 的目标点平移一段时间，不建航向、不反打、不回正。
    CONE_SEQ = "CONE_SEQ"
    # 2026-11-26 15:55：过红绿灯 2s 后的开环 S 弯（先左后右，约 10m）。
    # 锥桶避障关闭后用它替代锥桶段，不依赖视觉（XWF 会掉线）。
    S_CURVE = "S_CURVE"
    PARK_APPROACH = "PARK_APPROACH"
    PARK_SELECT = "PARK_SELECT"
    PARK_ALIGN = "PARK_ALIGN"
    PARK_CREEP = "PARK_CREEP"
    PARKED = "PARKED"
    ESTOP = "ESTOP"


_STATIONARY_GUARD = {
    State.CROSSWALK_STOP, State.SIGNAL_STOP,
    State.PARK_APPROACH, State.PARK_SELECT, State.PARK_ALIGN, State.PARK_CREEP
}


class NullAudio:
    busy = False

    def speak(self, text: str) -> None:
        pass


@dataclass
class MissionParams:
    # 发车等待
    barrier_seen_sec: float = 0.35
    barrier_gone_sec: float = 0.45
    barrier_seen_timeout_sec: float = 3.0
    barrier_gone_timeout_sec: float = 15.0

    # 斑马线
    # 2026-11-15：保持 10.0s 不变（本版未修改）。
    crosswalk_stop_sec: float = 10.0
    # 人行道播报最多比停车时长多等这么久（秒）。**0 = 关闭**（默认，
    # 行为是"等音频播完再走"）；>0 才启用上限，防止播放器卡住拖到 max_stationary_sec。
    announce_wait_max_sec: float = 0.0
    crosswalk_normal_sec: float = 1.5  # 已废弃，代码不再使用
    launch_ignore_cw_sec: float = 2.0
    # 人行道停完起步后，锁正中位直行多久（秒）。
    crosswalk_straight_sec: float = 1.0

    # 红绿灯
    signal_skip_sec: float = 20.0
    # 2026-11-18：停车提前 0.6m。slow_w 0.10 -> 0.075，stop_w 0.28 -> 0.20。
    #   这两个键已提升到 config.yaml，改那里才生效（原来只在 dataclass 里，改 config 无效）。
    signal_slow_w: float = 0.075
    signal_stop_w: float = 0.20
    signal_red_conf: float = 0.80
    signal_green_conf: float = 0.70
    signal_green_confirm_sec: float = 0.45
    # 2026-11-18 19:59：红绿灯停车时长/刹车脉冲时长提升为参数（原来硬编码在
    # _st_signal_stop，config 改不了）。真值以 config.yaml 的 mission 段为准。
    signal_max_stop_sec: float = 8.0        # 红灯停满这么久强制起步（原硬编码 8.0）
    signal_brake_pulse_sec: float = 0.8     # 进停止状态先硬刹这么久（原硬编码 0.8）
    # 2026-11-19：红绿灯起步锁直时长（同人行道 crosswalk_straight_sec）。
    # 停车期间车头压停止线，视觉会把停止线当车道线（conf 0.95、宽度正常），
    # 起步瞬间直接拿去 PD 会猛打舵冲出去（10:34 run err=+47.7 -> 舵 114）。
    signal_straight_sec: float = 1.2
    # 2026-11-18：时间只做兜底（识别是主判据）。
    signal_min_after_cw_sec: float = 4.0   # 人行道起步后最少走这么久才允许红灯停
    # ⚠ 死键（2026-11-18）："超过这么久还没停 -> 强制停"逻辑已删除，改它无效。
    #   停车时长请改上面的 signal_max_stop_sec。
    signal_force_stop_sec: float = 7.0
    # 2026-11-18 恢复"看红绿灯盒子"的判据（signal_red 检测框本身的 cy/w）。
    # 为什么不用 distance_m：signal.py 里它硬编码 -1.0（无效）。
    # ⚠ 方向（用户 2026-11-18 现场纠正）：**灯挂在高处，越靠上=越近**，
    #   所以 cy 是"越小越近"，判据用 <=。别再按斑马线那套"越大越近"写。
    signal_box_cy: float = 0.22            # 盒子中心 y <= 该值 -> 够近，刹停
    signal_box_w: float = 0.25             # 盒子宽占比 >= 该值 -> 够近（宽是越大越近）
    signal_box_slow_cy: float = 0.38       # 盒子到 0.38 就先降速（creep）
    # 人行道停完重新起步后，忽略斑马线的秒数（防刚起步又白停）
    cw_done_ignore_sec: float = 2.0
    # ---- 2026-11-21 07:45 用户要求：视觉漏检时的**时间兜底** ----
    # 规则要求人行道停满 10s 并播报、红灯必须停，漏一次直接扣分；
    # 而这条跑道上视觉的检出窗口很窄（11-19 版实测只有 2~14 帧）。
    # 时间到了还没停，宁可白停也不能漏。
    cw_force_stop_sec: float = 7.0      # 进阶段 1 后这么久还没触发人行道 -> 强制停
    signal_force_stop_sec: float = 7.0  # 进阶段 3 后这么久还没识别到灯   -> 强制停
    # 2026-11-18 斑马线提前触发（由 config 同名键注入）
    # 2026-11-18：真正决定"什么时候刹"的闸门（视觉层只管检出）。
    # 11:48 现场标定：人行道 1m 处 cy=0.706/w=0.762 -> 阈值取 0.68/0.72。
    launch_boost_pwm: float = 0.0        # 起步弹射油门（px 无关，pwm 值）；0=关
    launch_boost_sec: float = 0.0        # 弹射持续时长（秒）；0=关
    # 2026-12-02 12:05 用户："识别人行道先关闭"（和红绿灯一样，纯靠时间兜底）。
    # false = 完全忽略视觉 crosswalk 检出，只由 cw_force_stop_sec 到点强制停车。
    # 好处：停车点完全由"进阶段 1 起 N 秒"决定，不受检测时早时晚影响；
    # 代价：N 秒是时间换距离，电池电压/地面阻力一变落点就飘，只能靠现场调 N。
    crosswalk_enable: bool = True
    crosswalk_trigger_cy: float = 0.68
    crosswalk_trigger_w: float = 0.72
    crosswalk_confirm_frames: int = 4
    # 2026-11-18 16:54：确认改成"时间窗内命中 N 次"。检测器远处是断续输出
    # （透视压扁凑不够 cw_need 块就整帧返回 []），原来"连续 4 帧"永远攒不满。
    crosswalk_confirm_window_sec: float = 0.8
    # 2026-11-20 12:56：确认后**延迟**这么久再刹。原因：本场人行道检出的
    # cy/w/dist 一旦命中就饱和成常数（0.63/1.00/0.12），调阈值改不了停车点，
    # 只能在状态机侧加"再往前跑一小段"。0 = 立即停（原行为）。
    crosswalk_stop_delay_sec: float = 0.0
    # 2026-11-18 18:39：红绿灯/人行道起步后"等一帧可信线"的超时兜底。
    # 看到 conf>=0.6 且双线宽>=min_lane_width_px 的帧就提前放行；一直看不到
    # （停车区本来没线）就等这么久后照常走，避免卡死。
    launch_trust_sec: float = 3.0

    # 锥桶与泊车
    # 2026-11-15：cone_trigger_dist 1.2 -> 0.8（更近才触发），
    #             cone_trigger_cy   0.46 -> 0.52（主判据同步推后）。
    cone_trigger_dist: float = 1.2         # ALIAS: config 里的 cone_trigger_m（次要判据）
    cone_trigger_h: float = 0.043          # 主判据：锥桶框高度（归一化）。0.043*240=10.3px≈2.3m（24px/m）
    cone_h_cal_m_px: float = 24.0          # 2026-11-18 统一标尺：1m 处框高 24px（覆盖旧 18px 标定）
    cone_fallback_cy: float = 0.75         # 兜底：锥桶中心到画面该高度
    cone_trigger_cy: float = 0.52          # 保留兼容；距离有效时不参与判定
    cone_gone_cy: float = 0.62             # 锥桶 cy 曾到过该值才算"已出画"
    cone_min_avoid_sec: float = 0.6        # 单次避障至少横移这么久，漏检也不许提前退出
    cone_release_m: float = 0.9            # 进入该距离后横向偏置开始收，防回打过冲
    cone_exit_m: float = 1.2               # 本次避障必须真的靠近到该距离，才允许判定"已绕过"
    cone_avoid_px: float = 110.0           # 闭环横向偏置量（不是固定舵角）
    # 2026-11-18 参考 RoboMaster/Arduino 避障写法："目标点 = 障碍物横向位置 + 余量"，
    # 而不是固定 55px。锥在车道中间附近时不该白横移 55px，锥贴边时才需要满量。
    cone_avoid_margin_px: float = 25.0     # 目标量 = |锥相对车道中心偏移| + 该余量
    cone_avoid_min_px: float = 30.0        # 目标量下限（再小推不动车）
    cone_done_after: int = 2               # 规则：赛道共 2 个锥桶
    # 2026-11-26 16:47 用户："从红绿灯起步 7s 后就关闭锥桶避障"。
    # 进阶段 4 超过这么久就不再触发**新的**避障（正在绕的让它走完），防停车区
    # 黄线/蓝色挡板被当成锥桶再横移一次。0 = 不按时间关（整段都认锥桶）。
    cone_disable_after_phase_sec: float = 7.0
    # ---- 2026-11-26 20:38 用户："避障在循迹的基础上打上适当 err"----
    # 识别到锥桶（默认 1.5m）后，只在 err 上叠加一段横移偏置，PD 全程在线：
    #   0~leg   : bias = ±A   （把目标点拉到一侧，车跟着横移）
    #   leg~2leg: bias = ∓A   （拉到另一侧）
    #   之后    : 结束，bias=0 自然回中线
    # 这是"骗 err"，不是打舵角，所以车速/车道线变化都影响不到横移量。
    cone_seq_enable: bool = True
    # 2026-11-27 10:39 用户："恢复简单开环，遇到锥桶 2° 0.3s 打舵机，回来多打一点点"。
    cone_seq_mode: str = "open"           # open=固定舵角开环(当前) / bias=平移目标点(PD 在线)
    cone_seq_deg: float = 2.0             # open：去程打舵角度（相对中位 111）
    cone_seq_back_deg: float = 2.5        # open：回程反打角度（"多打一点点"）
    cone_seq_bias_px: float = 12.0        # bias 模式偏置量（px，≈6cm）
    # 2026-11-27 11:30 用户："过第二个锥桶角度大一点点"；11:45 "再加一点点"。
    # 第 2 个锥单独用这个偏置（0 = 不启用，退回 cone_seq_bias_px）。
    cone_seq_bias_px2: float = 30.0
    cone_seq_leg_sec: float = 0.3         # 每段时长（第 1 个锥）
    # 2026-12-05 15:37 用户："第一个锥桶开始打方向延迟加 0.3s"。
    #   触发后先**直行**这么久再打舵（只作用于第 1 锥，第 2 锥仍立即打）。
    #   ⚠ 它会挤占后面的动作时间：force_next_sec 必须 >= delay + 2*leg_sec，
    #   否则第 1 锥的回程会被提前截断。
    cone_seq_start_delay_sec: float = 0.0
    # 2026-12-05 15:46 用户："触发第一个锥桶之后来一个 1.5° 的方向，0.5s，直接加到舵机"。
    #   bias 模式下，第 1 锥**去程**改用固定舵角（fixed_steer，绕过 PD/D 项），
    #   0 = 关闭（仍走 bias）。回程不受影响，仍按 back_ratio 走。
    cone_seq_first_deg: float = 0.0
    # 2026-11-28 13:53 用户："第二个锥桶打方向时间长一点"。
    # 只影响第 2 个锥；0 = 跟第 1 个一样（回退只需改 0）。
    cone_seq_leg_sec2: float = 0.0
    # 2026-11-28 13:54 用户："还是过了第一个锥桶 3s 直接就开打"。
    # 第 1 锥动作完成满 N 秒 -> 无条件执行第 2 锥（不看视觉）；等待期屏蔽视觉触发。
    # 0 = 关闭（只等视觉自然触发）。
    cone_seq_force_next_sec: float = 3.0
    # ==== 2026-11-28 14:14 边缘定距行驶测试（用户："专门沿着右边跑道走"）====
    # >0 往右偏、<0 往左偏，0 = 关闭。开启后巡航段只做"循迹 + 固定横向偏置"，
    # 锥桶/泊车/红绿灯全部跳过（纯能力测试，不是比赛模式）。
    edge_drive_px: float = 0.0
    edge_drive_speed: float = 0.0        # 0 = 用 speed.cruise
    # 2026-11-28 14:26：偏置**渐入**（阶跃会把车甩过头）。
    # 现场 -40px 实测：0 -> -19（1s）-> -69（2.1s，冲过头 14cm）-> -9 -> -30 来回摆。
    # 按这个秒数把 bias 从 0 线性拉到目标，PD 有反馈时间，不会先冲后回。
    edge_drive_ramp_sec: float = 1.5
    cone_seq_trigger_h: float = 0.0667    # 触发框高 = 24/1.5/240 ≈ 1.5m
    cone_seq_dir_first: str = "left"      # 固定方向（cone_seq_dir_auto=false 时用）
    # 2026-11-27 10:50 现场：两个锥都往左避，第 1 个锥在左 -> 直接朝它打；
    # 第 2 个锥 0.67m 才触发 -> 0.3s 只横移 8cm，来不及绕开就撞了。
    # 改成按"锥桶相对车道中心偏移"自动判侧：锥在右 -> 往左，锥在左 -> 往右。
    cone_seq_dir_auto: bool = True
    # 第二段"回正"只回第一段的这个比例（1.0=完全对称回另一侧，0=完全不动）。
    # 用户 2026-11-27："记得反向回正一点点" -> 0.4，回一点就交回循迹自然回中。
    cone_seq_back_ratio: float = 0.4
    # 2026-12-01：第 2 锥单独的反打比例（0 = 沿用 cone_seq_back_ratio）。
    # 回正过头（往反方向偏）就调小，反打不足（还朝锥桶歪）就调大。
    cone_seq_back_ratio2: float = 0.0
    # 2026-11-18 16:47 用户要求"先把锥桶避障关了" -> 总开关，config 里置 false。
    # false = 完全不进 CONE_SLALOM，阶段 4 视为已绕完直接推进阶段 5（直行穿锥桶区）。
    # ⚠ 直行会撞锥桶（+20s / 拖行 >2m 失败），只用于专测循迹/泊车时临时关，比完改回 true。
    # ========================================================================
    # ========================================================================
    # 2026-11-26 S 弯（过红绿灯 2s 后，先左后右）
    # 16:12 用户："S 弯不能盲打，看循迹要不要接入" -> **默认改成 bias 模式**：
    #   不再用 fixed_steer 硬打舵，而是把"目标点"横向平移（bias），PD 全程在线，
    #   由视觉车道线自己把车带过去。好处：
    #     · 不盲打——车道线丢了/歪了，PD 会按实际 err 收敛，不会照时间表硬甩
    #     · 横移量由 bias 像素值决定（可换算成厘米），不再靠"打舵时间×偏航率"积分
    #     · 与绕锥的 hybrid 思路一致，控制目标只有一个（追平移后的目标点）
    #   段序（bias 语义：>0 = 目标右移，<0 = 目标左移）：
    #     bias=-A (左)  ->  bias=+A (右)  ->  bias=0 (回中)  -> 回巡线
    #   s_curve_mode="open" 保留旧的开环 fixed_steer 行为（只作对比/兜底用）。
    # ========================================================================
    s_curve_enable: bool = True
    s_curve_delay_sec: float = 2.0         # 进阶段 4（红绿灯过完/绿灯放行）后多久开始
    s_curve_mode: str = "bias"             # bias=循迹接入(默认) / open=固定舵角盲打
    s_curve_bias_px: float = 20.0          # bias 模式横向目标（px）。≈10cm（16:19 用户要 2°）
    s_curve_deg: float = 2.0               # open 模式打舵角度（仅 mode=open 用）
    s_curve_leg_sec: float = 1.5           # 单边时长；总 4×1.5=6.0s ≈ 11m
    cone_enable: bool = True
    cone_confirm_frames: int = 2           # 窗口内命中几次即确认
    cone_confirm_window: int = 6           # 滑动窗口帧数
    cone_avoid_timeout_sec: float = 4.5    # 单次避障最长时长
    # ---- 2026-11-17：避障执行方式（bias=闭环偏置 / open=固定舵角+定时回正）----
    cone_hold_sec: float = 1.8             # 触发后最少保持避让方向的时长（防检测丢失早退）
    cone_open_hold_sec: float = 0.9         # open: 建好航向后的"保持航向"段（直行舵）
    cone_open_pass_m: float = 0.40          # open: 锥桶已到车头就立刻开始反打
    cone_exit_cy: float = 0.55              # 提前收尾要求"锥已到车头"(cy>=该值)，防距离抖动误判
    cone_exit_m_close: float = 0.60         # 与 cone_exit_cy 联合判"锥已到车头"
    cone_open_extend_sec: float = 1.0       # open: 建航向段没横移到位时最长延到该秒数
    cone_open_max_sec: float = 3.2          # open: 整个动作硬上限，超了立刻反打
    cone_open_reach_ratio: float = 0.5      # open: err 走到 (cone_avoid_px-8)*该比例 就反打
    cone_open_recenter_px: float = 30.0     # 旧参数：固定反向偏置（2026-11-18 起改用比例回正，仅保留兼容）
    cone_recenter_gain: float = 0.55        # 回正偏置 = |err| × 该比例（反方向），把车拉回中线
    cone_recenter_min_px: float = 8.0       # 回正偏置下限（太小推不动车）
    cone_recenter_max_px: float = 45.0      # 回正偏置上限（防一把横移过多）
    cone_recenter_done_px: float = 10.0     # |err| 到该值就认为回正完成，立刻交回巡线
    cone_reach_confirm_frames: int = 2      # 位置达标需连续几帧（防锥桶段 err 单帧跳变早反打）
    cone_rule_strict: bool = True           # 规则方向优先：视觉判侧只记日志，不改避让方向
    cone_open_recenter_sec: float = 0.6     # open: 回正偏置保持时长
    cone_recenter_min_conf: float = 0.60    # 车道置信度低于此值就不做闭环回正（防追噪声）
    cone_trigger_cy_max: float = 0.88      # 锥桶中心已到画面该高度=已在车头旁，不再当新锥触发
    cone_vision_override_px: float = 40.0  # 锥桶偏离车道中心超过该值：一律往反方向避（压过规则）
    cone_no_toward_px: float = 5.0         # 绝不朝锥打：锥落在已定避让方向同侧超此值就强制反向
    cone_never_into_px: float = 25.0       # 规则优先模式下也生效的底线：同侧超过该值就反向避
    # 2026-11-18 15:18 用户确认摆位：第 1 个在右、第 2 个在左、间距 3m。
    # 绕完第 1 个之后车正好停在"第 2 个锥那一条线"上，只剩 ~3.3s 拉回来。
    # 万一第 2 个锥没被检出（现场多次发生），这里给一段**不依赖识别**的兜底：
    # 第 1 个锥绕完后，主动把目标点压到"远离第 2 个锥"的一侧一小段，先让开车道。
    cone2_guard_px: float = 20.0           # 兜底偏置（正=往右，因为第 2 个锥在左）
    cone2_guard_sec: float = 4.5           # 兜底持续时间（3m / ~0.7m/s ≈ 4.3s）
    cone_wide_min_px: float = 120.0       # 车道可信的最低双线全宽。
                                          #   2026-11-18 15:53 视频实测：本赛道真跨度
                                          #   136~168px，设 175 会把真实帧全否掉。
    # 2026-11-18 15:58 用户："优先保证循迹不出跑道，哪怕撞锥桶"。
    # 本赛道半宽约 78px、车半宽 22px、边距 10px -> 车中心安全边界约 46px。
    # 绕锥时实际偏移顶到这条线就放弃避障、交回巡线（撞锥 +20s，出界可能整场失败）。
    cone_abort_err_px: float = 56.0
    cone_abort_confirm: int = 2           # 连续 N 帧到界才放弃（防单帧跳变误退）
    cone_steer_mode: str = "hybrid"     # hybrid=循迹在线+避障量叠加到err / open=纯开环 / bias=老闭环
    cone_bias_min_conf: float = 0.35    # hybrid: 车道置信度低于此值就退化成 open 开环（保底）
    cone_bias_min_width_px: float = 120.0  # hybrid: 双线宽度小于此值视为误配，同样退化
    cone_bias_ramp_sec: float = 0.35    # hybrid: 目标点推进的斜坡时长（阶跃会把车甩出去）
    # 2026-11-18 用户："避障的角度加大一点"。
    # 闭环里舵角≈kp×|bias|，想大只能加大 bias（横移就更多），所以开头给一小段
    # **开环起手**（只 0.25s），把车头先带出一个角度，之后立刻交回循迹闭环。
    cone_bias_kick_deg: float = 6.0     # 起手舵角（相对中心，朝避让侧）
    cone_bias_kick_sec: float = 0.45    # 起手时长
    cone_bias_release_sec: float = 0.9  # hybrid: 回中段（闭环）最长时长
    cone_mode_drop_frames: int = 3      # hybrid 连续多少帧车道不可信才降级开环（单向）
    cone_release_ramp_sec: float = 0.25 # hybrid: 回中目标从"当前偏移"过渡到反打目标的时长
    cone_release_target_px: float = 18.0  # hybrid: 反打目标（中线另一侧多少 px），给 PD 造误差
    cone_open_deg: float = 9.0             # open 模式主段舵角（相对中心，>0=朝避让侧）
    cone_open_sec: float = 1.6             # 主段持续时间
    cone_open_return_deg: float = 10.0     # 回正段反向舵角：2026-11-18 7°→10°，与 cone_open_deg 对称
    cone_open_return_sec: float = 0.8      # 回正段持续时间
    cone_cooldown_sec: float = 1.5         # 两次避障之间的冷却
    # 2026-11-16：避障途中"看不清线"超过该秒数，立刻回正+降速退出横移。
    # 车被顶到边界时近处那条线会出画（单线/丢线），继续朝外保持舵角就是
    # "抓不住线斜着冲出跑道"的那条路。0.25s ≈ 5 帧，正常单帧抖动不触发。
    cone_lane_lost_abort_sec: float = 0.25
    # 2026-11-16：规则写死方向（决策层）+ 视觉闭环触发/回正（控制层）。
    # 细则：两锥“先上后下”，距上下边界 40cm。按现场映射 上=左/下=右，
    # 第 1 个（上/左）一律往右避 bias>0，第 2 个（下/右）一律往左避 bias<0。
    # 关掉则退回“按车道中心判侧”的视觉方案。
    cone_rule_dir: bool = True
    # 2026-11-30：锥桶左右对调（`python main.py --s5c2` 会置 true）。
    # false=常规（第 1 锥在右、往左避）；true=对调（第 1 锥在左、往右避）。
    cone_dir_flip: bool = False
    # 2026-12-01：第 2 锥回正用线性渐变（慢慢回正）；第 1 锥始终硬切。
    cone_back_smooth: bool = True
    # 2026-12-01：强制停车方向（"LEFT"/"RIGHT"）。非空时跳过视觉判侧，
    # 由 `python main.py --p1`（停左）/ `--p2`（停右）设置。
    park_force_side: str = ""
    cone_ignore_outside_lane: bool = True   # 只认本车道内锥桶，忽略旁边跑道的无效锥
    cone_lane_offset_max_px: float = 115.0  # 相对车道中心的最大偏移（320 坐标）
    cone_recover_sec: float = 0.45     # 绕过后 bias 收 0 的时长（回正"猛"）
    cone_recover_overshoot_px: float = 12.0  # 回正终点反向偏置：主动反打一把把头拉回来

    # 2026-11-15 新增：发车满该秒数后才允许进入泊车流程。
    start_phase: int = 0                   # 测试用：直接从某个阶段开始（4=锥桶/泊车）
    park_enable_after_sec: float = 45.0

    park_sign_area: float = 0.05
    park_align_sec: float = 3.6            # 最长横移时间（到位会提前结束）
    # 2026-11-18 16:07：进 PARK_ALIGN 时胶带常常已经在 0.2m（PARK_APPROACH 走太远），
    # `_park_tape_near` 一帧就把对齐段打断 -> 48px 横移完全没执行，全部挤到蠕行段，
    # 车斜着进格。这里保证至少横移这么久再允许"胶带到位"结束对齐段。
    park_align_min_sec: float = 0.40
    # 2026-11-30：胶带贴到车头时"提前进蠕行"前，至少要回正这么久（秒）。
    # 0 = 旧行为（回正被整段跳过，车会斜着停，现场 15:53 踩过）。
    park_align_back_min_sec: float = 0.14
    # 2026-11-30：泊车段专用的反向脉冲时长（其它段用 brake_pulse_sec）。
    # 0 = 与全局相同。泊车格只有 1.5m，强反转会把车推回去。
    # 2026-12-02 09:58：**这两个字段之前漏声明**，导致 config 里的
    #   brake_pulse_sec(3.5) / brake_pulse_pwm(6000) 在构造 sp 时被丢掉，
    #   getattr 恒返回 0 -> 全局反向脉冲从来没生效过（只有下面两个 *_park / *_cw 生效）。
    brake_pulse_sec: float = 1.75       # 全局反向脉冲时长（秒）
    brake_pulse_pwm: float = 6000.0     # 反向脉冲油门（< neutral 12000 = 反转）
    brake_pulse_sec_park: float = 1.5
    # 2026-12-02：人行道专用的反向脉冲时长（0 = 用全局 brake_pulse_sec）。
    # 人行道是减速接近，用全局 3.5s 会把人行道停成"退回去"，显得不够贴。
    brake_pulse_sec_cw: float = 2.8
    # 2026-12-02：泊车/人行道专用的脉冲强度；0 = 用全局 brake_pulse_pwm。
    brake_pulse_pwm_park: float = 0.0
    brake_pulse_pwm_cw: float = 0.0
    # 2026-12-01：挡板距离闭环停车 —— 挡板 ≤ 该值就刹（0=关闭，只用时间预算）。
    # 时间预算是开环的，车速一变落点就飘；这个是闭环，可重复。
    park_stop_dist_m: float = 0.0
    # 2026-11-18 16:24：横移"到位"判据。换格 27px 按实测 21px/s 要 1.3s，
    # 原来 park_align_sec=0.8 只走完一半就前进 -> 车停在两格之间偏一侧：
    # 挡板在右就贴左边界，挡板在左就撞挡板。
    park_align_done_px: float = 12.0       # 横移量差 <= 该值视为到位
    # 2026-11-18 16:40：到位后再走这么久才交棒蠕行，让 PD 把 error 收 0（航向回正）。
    # 16:37 run：2.6s 超时在 err=-7（目标 -27）就切蠕行，车头还是斜的。
    park_align_recenter_sec: float = 0.30
    # 2026-11-18 16:40：蠕行段横移越界容差。err 比目标落点还偏出这么多，
    # 就撤掉偏置（不再往里顶），防止车缘压到停车区边界。
    park_creep_overshoot_px: float = 5.0
    # 2026-11-28 14:38 用户："停车点就改成黄线 2m"。
    # 为什么要用 2m 而不是 0.6m：`lane_crop_ratio 0.75` 裁掉了画面底部 25%，
    # 而 park_tape 的 ROI 只扫裁后 y0.35~1.0 —— 实测黄线在 3.05m 能看到，
    # 但到 2.5m 以内就被裁出画面了。所以"贴到 0.6m 再判"永远等不到。
    park_select_tape_m: float = 2.0
    # 蠕行段兜底：从进入 PARK_CREEP 起走这么久还没认到近线就刹停。
    # （原来 park_creep_sec 只是配置里的死键；不接上的话会走 park_nochange_max_sec
    #   8s 兜底 -> 退出巡航，等于永远停不进去。）
    park_creep_sec: float = 6.0
    park_align_deg: float = 15.0           # 兼容旧脚本，闭环版不再使用固定舵角
    # 2026-11-20 16:36 用户现场定案：泊车横移改**开环一次打舵 + 定时回正**。
    #   理由："打一次方向就回正就行了，保证不出界限，视觉只能循迹识别到一根线"。
    #   停车区贴到胶带后画面只剩单侧线，闭环追 bias 会越追越偏
    #   （16:29 run：目标 22px 实际走 70px，越过半格）。
    park_open_deg: float = 4.0             # 一次性打舵幅度（°，从中位算）
    park_open_sec: float = 0.85            # 打舵保持时长（s），之后回中
    park_barrier_mem_sec: float = 1.5
    park_change_bias_px: float = 27.0      # 换格横移偏置。
    # 2026-11-28 15:16：接近段提前横移量（px，闭环偏置，自限幅）。
    # 0 = 关闭（旧行为，横移全交给 PARK_ALIGN 的 0.85s 开环打舵）。
    park_pre_bias_px: float = 0.0
    # 2026-11-28 15:21：蠕行段保留的修正偏置（px）。0=直行入位（默认）。
    park_creep_bias_px: float = 0.0
    # 2026-11-28 15:43：接近段->选位的胶带 cy 门限（比停车门限更早）。
    # 0 = 沿用 park_tape_cy_near。cy 每 -0.01 ≈ 提前 15cm（远处段）。
    park_select_cy_near: float = 0.0
    # 2026-11-28 15:48：判侧/居中死区（cx 归一化像素口径，0.02≈6px）。
    park_cx_deadband: float = 0.02
    # 2026-11-28 15:50：XWF 相机里"车轴"对应的 cx（现场标定 0.475/0.514 的中位）。
    park_barrier_ref_cx: float = 0.461
    # 2026-11-28 16:02：往左停（挡板在右）单独用的接近段横移量；0=与右侧相同。
    park_pre_bias_px_left: float = 0.0
    # 2026-11-28 15:28：回正段反打角度（°）。0=只回中（旧行为）；
    #   1.0~1.5 能把车身残留的偏航角速度主动拉回来，避免出格。
    park_align_back_deg: float = 1.2
                                           #   2026-11-18 16:29：43 -> 27（18cm）。
                                           #   本赛道半宽仅 54cm，车宽 30cm，
                                           #   43px(28cm) 会让车左缘离边界只剩 10cm。
    park_change_dir: str = "AUTO"          # AUTO=按挡板在左/右动态决定；也可写死 LEFT/RIGHT
    # 2026-11-17：挡板彻底拿不到（没检出/太远/贴中线）时的最后兜底方向。
    # 之前是"直行"，但挡板偏中线 28cm、车半宽约 15cm，沿中线直行车缘会压进
    # 挡板 6~7cm——撞挡板/停错格 +100s。直行比选错边更差，所以这里必须给方向。
    # AUTO = 不猜，仍直行并告警（仅用于现场肉眼确认挡板在哪边时）。
    park_fallback_dir: str = "RIGHT"
    # 泊车段丢线冻结进度的上限。停车区可能本来就没有车道线，无限冻结会把车
    # 卡死在横移段（赛道内静止 >20s 直接判本场失败），所以只挡短暂阴影丢线。
    park_lane_lost_max_sec: float = 1.5
    park_barrier_w_m: float = 0.40         # 挡板实际宽度（细则：长40cm高50cm）
    park_lat_deadband_m: float = 0.10      # |横向偏移|小于该值视为挡板居中
    park_tape_near_m: float = 0.60         # 胶带进该距离算到位（近处 d 会饱和，见 _park_tape_near）
    # 2026-11-27 11:57 现场："停车晚了 1m 左右"。
    # cy 门限原来是硬编码 0.62，现在抽出来方便按现场微调（调小 = 提前停）。
    # cy 每减小 0.01 ≈ 提前 0.15m（按 d=0.28/(y-0.26) 反推，320x240、胶带宽 155px）。
    # 2026-11-28 14:50 现场："停车晚了半米" -> 0.58 -> 0.55（≈提前 0.45m）。
    park_tape_cy_near: float = 0.65
    # 2026-12-05 17:30 用户："进入状态5之后速度不还是12280吗，保持这个速度3s，
    #   之后变成12200"。阶段 5 进段前 N 秒沿用巡航速度（不减速），之后才切 approach。
    #   只作用于 APPROACH/SELECT/ALIGN；PARK_CREEP 是刹停段，仍用 creep 速度。
    park_speed_hold_sec: float = 3.0
    # 2026-11-28 15:05：进 PARK_ALIGN 起 N 秒刹停（0=关闭，只用胶带判据）。
    # 近处胶带判据不可靠时的定量兜底，现场按 0.1s≈15cm 调。
    park_stop_from_align_sec: float = 0.90
    # 0.5 -> 0.15：认到胶带后只补 15cm 左右。0.5s 在 11800 油门下实际走 0.7~1.0m，
    # 这就是"停晚 1m"的主因（注释里 0.35m/s 是估的，实际 creep 比 mid 只低 4%）。
    park_tape_stop_sec: float = 0.15
                                           #   2026-11-18：2.8 -> 1.9 -> 1.0 -> 0.5（用户要求）
    park_tape_stop_sec_nochange: float = 0.5
    park_approach_dist_m: float = 5.0      # 挡板在该距离内即可提前进入接近段
    # 2026-11-28 13:49 用户："进入 4 满 8s 进入 5"（这条不是避障，恢复绕锥时保留）。
    # 8s 内不认停车区特征（锥桶区尾段那条 10m 黄标识带会被 tape_very_near 命中）；
    # 满 N 秒后锥桶绕满/黄线贴底即进 5。0 = 关闭这道时间门。
    # 2026-11-28 14:47 用户："泊车进入的有点晚，早一点点" -> 8.0 -> 7.0（≈早 0.7m）。
    #   日志证据：14:11 run `进段 8.0s（门槛 8.0s），锥桶 2/2` —— cones_done 早就满足，
    #   完全是时间门在卡，进 5 时黄线还在 5.7m，选位再耗 2.7s，对齐段起点只剩 0.64m。
    park_after_phase4_sec: float = 7.0
    park_select_dist_m: float = 1.0        # 胶带/挡板进入该距离即开始选位
    # 2026-12-02 11:32 用户："停车区刹车还是晚，给我强制提前 1m"。
    # `park_select_dist_m` 已经顶到 2.9 的安全上限（3.0 会让远处挡板误进 SELECT，
    # 自检 check_park_false_alarm 当场红），所以不给距离、给**时间**：
    # 进 PARK_APPROACH 后最多等这么久就交棒选位（前提是方向已有结论，绝不盲跳）。
    # 11:21 run 实测：APPROACH 40.628 进 -> SELECT 41.428（等了 0.80s，挡板 3.1m 才触发）。
    #   车速可交叉验证 ≈3.1m/s：挡板 d 0.65/0.2s、胶带 cy 0.01≈3cm 两路一致。
    #   0.80 -> 0.50 省 0.30s ≈ 0.9m，加上 park_tape_stop_sec 0.15->0.05 的 0.3m，
    #   合计约提前 1.2m。0 = 关闭（旧行为：只等距离/胶带）。
    park_approach_max_sec: float = 0.0
    park_approach_timeout_sec: float = 14.0
    park_nochange_max_sec: float = 8.0     # 黄胶带始终没认到时的兜底
    park_select_confirm_sec: float = 0.25  # 选位决策稳定时长
    park_decide_max_m: float = 4.0         # 超过该距离的挡板样本不参与决策
    # 2026-11-28 14:29：泊车进入/选位都要求挡板**可信**（现场 5m 就进泊车，
    # 实际是画面最右边缘的假挡板 cx=0.944 / d=0.20m 反推出 1.55m 横向偏移）。
    park_entry_min_m: float = 0.30         # 距离下限：<该值基本是贴边/近景误检
    park_lat_max_m: float = 0.75           # 横向偏移上限（真挡板离中线 28cm，留余量）
    park_entry_confirm: int = 2            # 连续 N 帧可信才进 PARK_APPROACH
    # 2026-11-28 14:45 用户："发车保留大规模豁免，进入阶段 5 就放弃"。
    # 检测器照旧放行"占满画面"的蓝块（发车握手要用），但阶段 5 里挡板必须**紧凑**：
    # 现场 14:40 那个假框是 w=1.000（整幅宽），真挡板任何距离都 <=0.5 画幅宽。
    park_entry_max_w: float = 0.60
    park_lat_off_m: float = 0.28           # 挡板横向偏移超过半格 -> 在隔壁格
    camera_fov_h_deg: float = 60.0         # 水平视场角，cx -> 米
    park_same_confirm_sec: float = 0.30

    # 兜底
    lane_lost_stop_sec: float = 8.0
    lane_lost_retry_sec: float = 5.0
    max_stationary_sec: float = 8.0
    announcement: str = "我是XX队的智能车，请为我加油！"
    announce_on_launch: bool = False       # 发车时也播报（默认关：规则只要求人行道播报）


class MissionStateMachine:
    # dataclass 字段名 -> config 里的键名（只列不一致的）
    ALIAS = {
        "cone_trigger_dist": "cone_trigger_m",
    }

    @classmethod
    def _load_params(cls, m: dict) -> MissionParams:
        """从 config.mission 读取全部参数。"""
        kw = {}
        for f in dataclass_fields(MissionParams):
            key = cls.ALIAS.get(f.name, f.name)
            if key not in m:
                continue
            raw = m[key]
            cur = f.default
            try:
                if isinstance(cur, bool):
                    kw[f.name] = bool(raw)
                elif isinstance(cur, int):
                    kw[f.name] = int(float(raw))
                elif isinstance(cur, float):
                    kw[f.name] = float(raw)
                else:
                    kw[f.name] = str(raw)
            except (TypeError, ValueError):
                log.warning(f"配置 mission.{key}={raw!r} 解析失败，用默认 {cur!r}")
        return MissionParams(**kw)

    def __init__(self, cfg: dict, audio=None) -> None:
        self.brake_pwm = float(cfg["vehicle"]["brake_pwm"])
        m = cfg.get("mission", {})
        s = cfg.get("speed", {})

        self.sp = self._load_params(m)
        log.info(f"mission 参数: 斑马线停{self.sp.crosswalk_stop_sec:.1f}s "
                 f"静止上限{self.sp.max_stationary_sec:.1f}s "
                 f"丢线停车{self.sp.lane_lost_stop_sec:.1f}s "
                 f"锥桶{self.sp.cone_trigger_dist:.1f}m/cy{self.sp.cone_trigger_cy:.2f} "
                 f"泊车门槛{self.sp.park_enable_after_sec:.1f}s "
                 f"灯stop_w{self.sp.signal_stop_w:.2f}")

        self.speed_cruise = float(s.get("cruise", 13200))
        self.speed_creep = float(s.get("creep", 12350))
        self.speed_approach = float(s.get("approach", 12700))
        # 2026-11-16：接通 config speed.slalom（原来是死配置）——绕桩避障专用降速
        self.speed_slalom = float(s.get("slalom", self.speed_approach))
        # 避障判侧用的处理帧宽度：pipeline 内部把画面缩到 camera.width(320)，
        # lane.center_px / Detection.cx 都在这套坐标里（2026-11-16）。
        self._proc_w = float(cfg.get("camera", {}).get("width", 320) or 320)
        # 2026-11-18 18:39：起步"等可信线"用的双线宽度下限，与控制层同源
        # （control.min_lane_width_px，判定"双线宽度物理上不可能这么窄"的那个值）
        self._min_lane_w = float(
            (cfg.get("control", {}) or {}).get("min_lane_width_px", 120.0))
        # ---- 生效参数快照（2026-11-17）----
        # 起因：config 写 cone_trigger_cy 0.46、dataclass 默认 0.52，光看代码无法判断
        # 到底哪个生效。启动时把判决相关参数一次性打出来，日志里就能直接核对，
        # 不用再去猜"改的这个键到底有没有被读进去"。
        log.info(
            "生效参数 锥桶: [%s] 模式=%s 避让%.0fpx 触发高%.0fpx(≈%.1fm) cy%.2f 已绕需近到%.2fm "
            "至少避%.1fs 确认%d/%d帧 规则方向=%s 车道过滤=%s(%.0fpx) 回正%.1fs 丢线上限%.2fs",
            "开启" if bool(self.sp.cone_enable) else "已关闭(直行穿锥桶区)",
            ("简单序列(bias %.0fpx->%.0fpx×%.2fs,锥2 %.2fs,写死%.1fs,回%.0f%%)" % (
                self.sp.cone_seq_bias_px,
                float(getattr(self.sp, "cone_seq_bias_px2", 0.0) or self.sp.cone_seq_bias_px),
                self.sp.cone_seq_leg_sec,
                float(getattr(self.sp, "cone_seq_leg_sec2", 0.0) or self.sp.cone_seq_leg_sec),
                float(getattr(self.sp, "cone_seq_force_next_sec", 0.0)),
                self.sp.cone_seq_back_ratio * 100.0))
            if bool(getattr(self.sp, "cone_seq_enable", False)) else str(self.sp.cone_steer_mode),
            self.sp.cone_avoid_px,
            (float(self.sp.cone_seq_trigger_h) if bool(getattr(self.sp, "cone_seq_enable", False))
             else self.sp.cone_trigger_h) * 240.0,
            self.sp.cone_h_cal_m_px / max(
                1e-6,
                (float(self.sp.cone_seq_trigger_h) if bool(getattr(self.sp, "cone_seq_enable", False))
                 else self.sp.cone_trigger_h) * 240.0),
            self.sp.cone_fallback_cy,
            self.sp.cone_exit_m, self.sp.cone_min_avoid_sec,
            self.sp.cone_confirm_frames, self.sp.cone_confirm_window,
            "是" if self.sp.cone_rule_dir else "否(视觉判侧)",
            "是" if self.sp.cone_ignore_outside_lane else "否",
            self.sp.cone_lane_offset_max_px, self.sp.cone_recover_sec,
            self.sp.cone_lane_lost_abort_sec)
        log.info(
            "生效参数 泊车: 横移%.0fpx 兜底=%s 挡板记忆%.1fs 居中死区%.2fm 决策距离<=%.1fm "
            "丢线上限%.1fs 胶带近%.2fm 蠕行%.1fs 入位超时%.1fs | 速 cruise=%.0f slalom=%.0f creep=%.0f",
            self.sp.park_change_bias_px, self.sp.park_fallback_dir,
            self.sp.park_barrier_mem_sec, self.sp.park_lat_deadband_m,
            self.sp.park_decide_max_m, self.sp.park_lane_lost_max_sec,
            self.sp.park_tape_near_m, self.sp.park_tape_stop_sec,
            self.sp.park_nochange_max_sec,
            self.speed_cruise, self.speed_slalom, self.speed_creep)

        if abs(float(getattr(self.sp, "edge_drive_px", 0.0))) > 0.5:
            log.warning("【边缘测试】开启：固定横向偏置 %+.0fpx（%+.0fcm），"
                        "锥桶/泊车/红绿灯全部跳过；Ctrl-C 停车",
                        float(self.sp.edge_drive_px), float(self.sp.edge_drive_px) * 0.5)

        self.center_deg = float(cfg.get("control", {}).get("center_deg", 111.0))
        self.audio = audio if audio is not None else NullAudio()

        self.state = State.INIT
        self.phase = 0
        self._active = False
        self._xwf_signal = None
        self._last_step: Optional[float] = None

        # 内部计时器
        self._t_state = 0.0
        self._t_phase = 0.0
        self._t_launch_start = 0.0
        self._t_signal_launch = 0.0
        self._t_straight_until = 0.0
        self._t_green: Optional[float] = None
        self._t_barrier_last = -100.0

        # 状态变量
        self._board_w_hold = 0.0
        self._announced = False
        self._seen_dur = 0.0
        self._absent_dur = 0.0

        # 泊车状态变量
        self._park_dir = "RIGHT"
        self._park_confirm = 0.0
        self._park_bias = 0.0
        self._barrier_side: Optional[str] = None
        self._cone_passes = 0
        self._sel_side: Optional[str] = None
        self._cone_win_closed_logged = False   # 阶段4 超时关闭避障只打一次日志
        self._seq_left_first = True            # 本次序列先往左？触发时按锥桶位置定
        # 2026-11-26：开环 S 弯（过红绿灯 2s 后，先左后右）是否已走完
        self._s_curve_done = False
        self._lane_lost_since: Optional[float] = None
        self._lane_retry_t = -100.0

        # 极简开环避障状态机变量（保留字段兼容旧脚本）
        self._avoid_state = "INIT"
        self._avoid_t = 0.0
        self._avoid_dir = 0
        self._cone_cooldown_until = 0.0
        self._init_cone_park_vars()

    def _init_cone_park_vars(self) -> None:
        """锥桶 / 泊车闭环状态，__init__ 与 reset 共用。"""
        self._cone_seen = 0
        self._cone_hits: list[int] = []
        self._cone_max_cy = 0.0
        self._cone_release_cnt = 0
        self._cone_min_dist = 99.0
        self._cone_avoid_bias = 0.0
        self._cone_avoid_dyn = 0.0      # 本次避障的"目标横移量"（几何化，见触发处）
        # hybrid（循迹在线 + 避障量叠加到 err）用的相位：approach -> release
        self._cone_bias_ph = "approach"
        self._cone_bias_t = 0.0
        self._cone_bias_el = 0.5
        self._cone_release_from = 0.0
        # 2026-11-18：单次避障的"模式锁"（None=未定），防止 hybrid/open 逐帧乱切
        self._cone_mode_locked = None
        self._cone_bad_lane = 0
        self._cone_edge_cnt = 0        # 连续"顶到车道边界"的帧数（安全优先）
        self._t_cone2_guard = 0.0      # 第 1 个锥绕完后"避开第 2 个锥"的兜底计时
        # ---- 2026-11-18：open 绕锥改成"位置闭环"用的状态 ----
        # _open_ph: build(建航向) -> hold(直行保持) -> return(反打) -> recenter(闭环回正)
        self._open_ph = "build"
        self._open_ph_t = 0.0
        self._open_build_el = 0.6      # 本次建航向实际用了多久（反打按等比时长抵消航向）
        self._cone_idx = 0             # 第几个锥（方向按它算，不再用"真绕过数"）
        self._seq_force_t = -1e9        # >0 = 已排定"写死触发第2锥"的时刻（monotonic）
        self._edge_t0 = -1.0            # 边缘测试：偏置渐入起点（<0 = 未开始）
        self._bar_near_cnt = 0          # 连续"可信挡板在 5m 内"的帧数（进泊车用）
        self._bar_rej_t = -1e9          # 挡板被拒日志限频
        self._reach_cnt = 0            # 位置达标连续帧计数（防单帧 err 跳变）
        self._last_cone_passed = False  # 上一个锥是否**真的**绕过去了（严格判据）
        self._avoid_lost_sec = 0.0      # 避障期间连续看不清线的时长
        self._avoid_lost_warned = False
        self._cone_recover_from = 0.0   # 进入 CONE_RECOVER 时的 bias 起点
        self._park_tape_near_t: Optional[float] = None
        # 2026-12-02 11:32：接近段"是否真的在靠近挡板"的检测（给 park_approach_max_sec 兜底用）。
        # 只看时间会被**静止的假挡板**骗：自检里挡板在 3.0m 定住不动，靠时间到点就会
        # 一路进 SELECT/ALIGN/CREEP 在赛道中间刹停。所以必须"距离在连续缩小"才认。
        self._park_bd_prev: Optional[float] = None
        self._park_bd_close_n = 0
        self._park_bd_max: Optional[float] = None   # 进段以来最远的挡板距离（累进判据）
        # 2026-11-28 16:34：本次"要停"的起始时刻（反向脉冲刹车计时）
        self._brake_since: Optional[float] = None
        # 2026-11-28 15:05：进 PARK_ALIGN 的时刻，停车刹停按"对齐段起算 N 秒"兜底
        self._park_t_align: Optional[float] = None
        self._park_need_change = False
        self._park_bias = 0.0
        self._park_decision_key = ""
        self._park_decision_cnt = 0
        self._park_decision_t = 0.0
        self._park_decision_side = ""
        self._park_decision_tag = "-"
        self._park_abort_until = 0.0
        self._park_freeze_tot = 0.0     # 泊车段累计丢线冻结时长（单调，含上限）
        self._cw_hits: list[float] = []  # 人行道确认窗口内的命中时刻（见 _st_cruise）
        self._cw_hold_t = None           # 延迟刹车计时起点（crosswalk_stop_delay_sec）
        # 2026-11-18 18:39：起步后"等可信线"的状态（红绿灯/人行道起步都会置位）
        self._launch_need_trust = False
        self._launch_trust_t = 0.0
        # 2026-11-18 16:40：横移"到位"改用横移量判据（见 _st_park_align）
        self._park_err0: Optional[float] = None    # 进 PARK_ALIGN 时的 err 快照
        self._park_done_t: Optional[float] = None  # 横移到位的时刻（回正窗口起点）
        self._trace_t = 0.0             # 关键段 5Hz 轨迹日志的上次打印时刻
        self._trace_period = 0.2

    def reset(self, now: float) -> None:
        self._edge_t0 = -1.0
        self.state = State.INIT
        # 测试用：start_phase=4 直接从锥桶段开始（跳过人行道/红绿灯）
        self.phase = max(0, min(5, int(getattr(self.sp, "start_phase", 0) or 0)))
        self._active = True
        self._xwf_signal = None
        self._last_step = now
        self._t_state = now
        self._t_phase = now
        self._t_launch_start = 0.0
        self._t_signal_launch = 0.0
        self._t_straight_until = 0.0
        self._t_green = None
        self._board_w_hold = 0.0
        self._announced = False
        self._seen_dur = 0.0
        self._absent_dur = 0.0
        self._park_dir = "RIGHT"
        self._park_confirm = 0.0
        self._park_bias = 0.0
        self._barrier_side = None
        self._t_barrier_last = -100.0
        self._sel_side = None
        self._cone_passes = 0
        self._cone_win_closed_logged = False
        self._seq_left_first = True
        self._lane_lost_since = None
        self._s_curve_done = False        # 2026-11-26：每次 run 重新走一次 S 弯
        self._lane_retry_t = -100.0
        # 2026-11-18 16:54：人行道确认从"连续帧"改成"时间窗内命中次数"，
        # 因为检测器在远处断续输出（连断 1 帧就清零 -> 永远攒不满 -> 白不停车）。
        self._cw_hits: list[float] = []
        self._cw_hold_t = None
        self._vwarn_t = -100.0
        self._t_cw_done = None
        self._sig_forced = False          # 红绿灯兜底是否已触发（每个阶段 3 重置）
        self._side_warn_t = -100.0   # 「车已在避让侧」日志节流   # 2026-11-18 人行道停完起步的时刻（时间兜底/忽略窗口用）

        self._avoid_state = "INIT"
        self._avoid_t = 0.0
        self._avoid_dir = 0
        self._cone_cooldown_until = 0.0
        self._init_cone_park_vars()

        self._enter(State.WAIT_BARRIER_SEEN, now)

    def deactivate(self) -> None:
        self._active = False
        self.state = State.INIT

    def _filter_dets(self, dets: Dict[str, Detection]) -> Dict[str, Detection]:
        """按当前阶段的白名单过滤检测结果（返回新 dict，不改传入的那个）。"""
        allow = PHASE_ALLOW.get(self.phase)
        if not allow or not dets:
            return dets
        return {k: v for k, v in dets.items() if k.startswith(allow)}

    # ------------------------------------------------------------------
    # 2026-11-15 新增：发车满 park_enable_after_sec 秒后才允许进入泊车流程。
    # 以发车时刻 _t_launch_start 为基准；未发车（_t_launch_start<=0）一律返回 False。
    # 调用点（必须两处都调，否则 45s 门控会被旁路）：
    #   ① _st_cruise 阶段 4 -> 阶段 5 的判据
    #   ② _st_cone_slalom 里提前跳 PARK_APPROACH 的判据
    # ------------------------------------------------------------------
    def _park_gate_open(self, now: float) -> bool:
        if self._t_launch_start <= 0.0:
            return False
        # 2026-11-16：绕满 cone_done_after 个锥桶同样开门。
        # 只看时间会把"干净快跑"（不到 45s 就到停车区）直接放过去——
        # 车会冲过停车线再也找不到胶带。时间门槛只防"锥桶漏检就提前泊车"。
        if self._cone_passes >= self.sp.cone_done_after:
            return True
        # 测试模式 --phase 5（只测停车区）：锥桶段整段跳过，不能等 45s 门槛，
        # 否则车会沿赛道一直巡航（甚至冲过停车区）。
        if int(getattr(self.sp, "start_phase", 0) or 0) >= 5:
            return True
        return (now - self._t_launch_start) >= self.sp.park_enable_after_sec

    def _lane_center_norm(self, perce) -> Optional[float]:
        """车道中心在画面里的归一化 x（0~1）；拿不到车道线时返回 None。

        避障判侧要相对车道中心而不是画面中心。center_px 是 320 坐标系
        （pipeline 内部固定缩放到 camera.width），上游只填 error_px 时
        用它反推：error = 画面中心 - 车道中心。
        """
        lane = getattr(perce, "lane", None) if perce is not None else None
        if lane is None or not float(getattr(lane, "valid", 0.0)):
            return None
        c = float(getattr(lane, "center_px", -1.0) or -1.0)
        if c <= 0.0:
            c = 0.5 * self._proc_w - float(getattr(lane, "error_px", 0.0) or 0.0)
        return max(0.0, min(1.0, c / self._proc_w))

    def step(self, now: float, mode: str, perce: Optional[Perception]) -> MissionOutput:
        if mode == MODE_ESTOP:
            self._enter(State.ESTOP, now)
            self._active = False
            return self._brake_out(now, "ESTOP")
        if mode == MODE_REMOTE:
            if self._active:
                self.deactivate()
            return self._brake_out(now, "REMOTE")
        if not self._active:
            self.reset(now)

        dt = 0.0 if self._last_step is None else max(0.0, min(0.2, now - self._last_step))
        self._last_step = now

        healthy = (perce is not None and perce.healthy
                   and (now - float(getattr(perce, "stamp", now))) <= 0.5)
        dets = perce.detections if perce is not None else {}
        dets = self._filter_dets(dets)
        lane_valid = bool(perce is not None and perce.lane.valid)

        handler = getattr(self, f"_st_{self.state.name.lower()}")
        out = handler(now, dt, healthy, dets, lane_valid, perce)
        out = self._stationary_guard(now, out)
        # 把当前阶段号带出去：视觉线程据此跳过本阶段用不到的检测器（2026-11-19）。
        out.phase = int(self.phase)
        try:
            self._trace(now, out, dets, perce)
        except Exception:       # 日志绝不能影响控制链路
            log.debug("trace 失败（忽略）", exc_info=True)
        return out

    def _st_init(self, now, dt, healthy, dets, lane_valid, perce):
        self._enter(State.WAIT_BARRIER_SEEN, now)
        return self._brake_out(now)

    def _st_wait_barrier_seen(self, now, dt, healthy, dets, lane_valid, perce):
        present = (not healthy) or ("barrier" in dets)
        self._seen_dur = self._seen_dur + dt if present else 0.0
        if self._seen_dur >= self.sp.barrier_seen_sec:
            self._enter(State.WAIT_BARRIER_GONE, now)
            return self._brake_out(now, "barrier_confirmed")
        if (now - self._t_state) >= self.sp.barrier_seen_timeout_sec:
            self._enter(State.WAIT_BARRIER_GONE, now)
            return self._brake_out(now, "barrier_confirm_timeout")
        return self._brake_out(now)

    def _st_wait_barrier_gone(self, now, dt, healthy, dets, lane_valid, perce):
        absent = healthy and ("barrier" not in dets)
        self._absent_dur = self._absent_dur + dt if absent else 0.0
        gone = self._absent_dur >= self.sp.barrier_gone_sec
        # 2026-11-20 16:54：`--phase 5` 单独测停车区时，挡板就是**要停的那块**，
        # 它一直在车前，永远等不到"移走/断流" —— 车卡在 WAIT_BARRIER_GONE 15s，
        # 现场表现为"检测到了但就是不进泊车"。测试模式把超时压到 2s。
        _tmo = (2.0 if int(getattr(self.sp, "start_phase", 0) or 0) >= 5
                else self.sp.barrier_gone_timeout_sec)
        forced = (now - self._t_state) >= _tmo
        no_vision_timeout = (now - self._t_state) > 3.0 and not healthy

        if gone or forced or no_vision_timeout:
            # 2026-11-17：测试模式（start_phase=4）发车时不能被打回阶段 1。
            # 之前这里硬写 1，17:09 run 日志出现"阶段切换: 4 -> 1"，阶段 1 的
            # 白名单只放 crosswalk，锥桶全被 _filter_dets 丢掉 → 整趟没有一次
            # CONE_SLALOM（用户看到的"第一个勉强过、第二个压过去"就是这个）。
            # ⚠ 2026-11-18 16:14：上限原来是 4，`--phase 5`（只测停车区）会被截断成 4，
            #   发车后直接去跑锥桶 —— 日志表现为 `阶段切换: 5 -> 4`，
            #   用户明明只点了停车区却看到锥桶触发。上限改 5。
            p1 = max(1, min(5, int(getattr(self.sp, "start_phase", 0) or 0)))
            # 2026-11-17：规则只要求"人行道停满 10s 并播报"，所以默认发车不播。
            # 测试时想验证音响/录音，把 mission.announce_on_launch 设 true 即可。
            if bool(getattr(self.sp, "announce_on_launch", False)):
                try:
                    self.audio.speak(self.sp.announcement)
                except Exception:
                    log.warning("发车播报失败（忽略）")
            self._set_phase(p1, now)
            self._t_launch_start = now
            self._enter(State.CRUISE, now)
            log.info("挡板移走/断流，发车！阶段 0 -> %d（泊车门槛 %.0fs 后开放）",
                     p1, self.sp.park_enable_after_sec)
            return self._out(now, 1, self.speed_cruise, note="launch")
        return self._brake_out(now)

    def _arm_launch_trust(self, now: float) -> None:
        """起步后置位：先等一帧可信线再解除限速（判据见 _st_cruise 开头）。

        2026-11-18 18:39 现场："好几次在过了红绿灯的地方出界"。
        红绿灯停 8 秒期间车头压停止线，视觉退化成 PRED/LOW_LIGHT，
        一放行就按全速冲，假误差 + 恒偏直接送出边线。
        """
        self._launch_need_trust = True
        self._launch_trust_t = now

    def _launch_speed(self, now: float, base: float) -> float:
        """起步弹射（2026-11-29 用户要求：起步瞬间给大油门）。

        停车 -> 起步后的 `launch_boost_sec` 秒内用一个更大的 pwm（launch_boost_pwm），
        之后回到正常速度。三个起步时刻取最新那个：初始发车(_t_launch_start)、
        人行道起步(_t_cw_done)、红绿灯起步(_t_signal_launch)。
        0 = 关闭（默认），行为与以前完全一致。
        """
        b = float(getattr(self.sp, "launch_boost_pwm", 0.0))
        sec = float(getattr(self.sp, "launch_boost_sec", 0.0))
        if b <= 0.0 or sec <= 0.0:
            return base
        t0 = max(float(self._t_launch_start or 0.0),
                 float(self._t_cw_done or 0.0),
                 float(self._t_signal_launch or 0.0))
        if t0 <= 0.0 or (now - t0) >= sec:
            return base
        return max(base, b)

    def _st_cruise(self, now, dt, healthy, dets, lane_valid, perce):
        # 2026-11-28 14:14：边缘定距测试（`main.py --edge-px N`）。
        # 只输出一个固定横向偏置，PD 会把车拉到"车道中心 + N px"的位置并保持。
        # 不走锥桶/泊车/红绿灯任何逻辑，丢线也不影响（控制层有自己的丢线保护）。
        _edge = float(getattr(self.sp, "edge_drive_px", 0.0))
        if abs(_edge) > 0.5:
            _spd = float(getattr(self.sp, "edge_drive_speed", 0.0)) or self.speed_cruise
            # 2026-11-28 14:26：渐入，避免阶跃过冲（现场 -40px 冲到 -69，来回摆）
            _ramp = max(0.0, float(getattr(self.sp, "edge_drive_ramp_sec", 0.0)))
            if self._edge_t0 < 0.0:
                self._edge_t0 = now
                log.info("【边缘测试】偏置 %.0fpx 开始渐入（%.1fs 到满量）", _edge, _ramp)
            _k = 1.0 if _ramp <= 0.0 else min(1.0, max(0.0, (now - self._edge_t0) / _ramp))
            return self._out(now, 1, _spd, bias=_edge * _k, note="edge_drive")
        # ---- 2026-11-18 18:39：起步后"等一帧可信线"再放速度 ----
        # 现场反馈："好几次在过了红绿灯的地方出界"。10:38 / 17:02 两次日志能对上：
        #   红灯停车 8 秒里车头压着停止线，视觉退化成 PRED / LOW_LIGHT
        #   （10:38:34 err=+57.2 conf=0.10 PRED+PRED；17:02:36~39 连续 4 帧 err=+0.0
        #   conf 0.10~0.45），绿灯一放行就按全速 cruise 冲出去 —— 假误差 + 高速度
        #   + 恒偏补偿，2 秒就能偏 40px 以上，直接把车送出边线。
        # 这里改成：起步后先以 creep 走，直到看见第一帧"可信双线"
        #   （conf>=0.6 且双线宽>=min_lane_width_px），或者超时 launch_trust_sec
        #   兜底放行（防停车区本来就无线时卡死）。
        # 2026-11-19 11:45：【顺序修正】**锁直提到"等可信线"之前**。
        # 原来顺序是"先等可信线（launch_wait_trust）→ 再锁直"，后果：
        # 起步时视觉若是退化的（停车期间压着停止线，常态），`launch_wait_trust`
        # 会抢先返回，用**上一次的舵角**（停车时可能已被拧到 105~110°）去 creep，
        # 锁直 3 秒完全没用上。11:43 run 起步后舵角 105°（右打 6°）就是这么来的。
        # 锁直用中位舵角，比"保持停车时的歪舵角"安全得多，所以必须排第一。
        if self._t_straight_until > now:
            return self._out(now, 1, self._launch_speed(now, self.speed_creep),
                             fixed_steer=self.center_deg, note="launch_straight")
        self._t_straight_until = 0.0

        if self._launch_need_trust:
            _ln = getattr(perce, "lane", None) if perce is not None else None
            _c = float(getattr(_ln, "confidence", 0.0) or 0.0) if _ln is not None else 0.0
            _l = float(getattr(_ln, "left_px", -1.0) or -1.0) if _ln is not None else -1.0
            _r = float(getattr(_ln, "right_px", -1.0) or -1.0) if _ln is not None else -1.0
            _w = (_r - _l) if (_l > 0.0 and _r > 0.0) else -1.0
            # 判据：conf 够高就算可信；有双线宽度时再要求它不小于物理下限
            # （w<0 = 单线/未给双线信息，交给 conf 把关；w>=0 但过窄 = 误配，不放行）
            _ok = bool(_ln is not None and getattr(_ln, "valid", False)
                       and _c >= 0.6
                       and (_w < 0.0 or _w >= self._min_lane_w))
            if _ok or (now - self._launch_trust_t) >= float(self.sp.launch_trust_sec):
                self._launch_need_trust = False
                log.info("起步放行：%s（conf=%.2f 双线宽=%.0f 等待%.1fs）",
                         "拿到可信线" if _ok else "超时兜底", _c, _w,
                         now - self._launch_trust_t)
            else:
                return self._out(now, 1, self._launch_speed(now, self.speed_creep),
                                 note="launch_wait_trust")


        # 红绿灯起步保护：前 2 秒无视丢线
        if self._t_signal_launch > 0:
            if (now - self._t_signal_launch) < 2.0:
                return self._out(now, 1, self._launch_speed(now, self.speed_cruise),
                                 note="signal_launch_boost")
            else:
                self._t_signal_launch = 0.0

        phase_elapsed = now - self._t_phase
        if self.phase == 1 and phase_elapsed > 30.0:
            self._set_phase(3, now)
        elif self.phase == 3 and phase_elapsed > self.sp.signal_skip_sec:
            self._set_phase(4, now)

        # [阶段 1]：斑马线
        if self.phase == 1:
            if (now - self._t_launch_start) < self.sp.launch_ignore_cw_sec:
                return self._out(now, 1, self._launch_speed(now, self.speed_cruise),
                                 note="launch_ignore_cw")
            # 2026-11-18：人行道停完重新起步后的 N 秒内不再触发白停。
            # 刚起步车头还压在斑马线上，识别必然还在，不挡就会出现"走两步又停"。
            if (self._t_cw_done is not None
                    and (now - self._t_cw_done) < self.sp.cw_done_ignore_sec):
                return self._out(now, 1, self.speed_cruise, note="cw_done_ignore")
            # 2026-11-21 07:55：加 `_t_cw_done is None` —— 人行道**整场只停一次**。
            # 原来只挡 cw_done_ignore_sec(2s)，停完 2 秒后如果斑马线还在画面里
            # （车头就压在上面），会立刻再停 10 秒，反复卡死。
            if (bool(getattr(self.sp, "crosswalk_enable", True))
                    and "crosswalk" in dets and self._t_cw_done is None):
                cw = dets["crosswalk"]
                # ⚠ 2026-11-18 重要认知：真正的检出闸门在 vision/crosswalk.py
                #   （cw_cy_min/cw_span/cw_emit_m），检测器只输出 cy>=0.28 的框，
                #   所以这里 cy>0.22 曾经**恒真**——调它根本没用。现在两处对齐：
                #   视觉层 0.28/0.36，这里留 0.01 余量防止边界浮点漏判。
                #   要改停车早晚，改 config 的 vision.cw_*，不是这里。
                # 2026-11-18：触发再提前——cy 0.32->0.22（画面更靠上就触发），
                #   确认帧 6->4；三个阈值都由 config 同名键注入，现场不用改代码。
                _cw_cy = float(getattr(cw, "cy", 0.0) or 0.0)
                _cw_w = float(getattr(cw, "w", 0.0) or 0.0)
                _cw_d = float(getattr(cw, "distance_m", 0.0) or 0.0)
                # 2026-11-20 17:42：**触发门去掉**（用户现场要求）。
                # 理由：11-19 版的 bbox 只覆盖人行道远侧几条，cy 上限 0.52、
                # w 在 8m 外就到 1.00 —— 两个判据都跟距离脱钩，设任何阈值都
                # 只会在"永远不触发"和"很远就触发"之间二选一。
                # 现在的策略是：**检出即算命中**，靠 crosswalk_confirm_frames
                # (0.8s 内 3 次) 过滤偶发误报。cy/w 仍然打日志便于现场诊断。
                _hit = True
                # ---- 2026-11-18 16:54 现场："人行道怎么不停车了" ----
                # 16:54 run 整段只有零星几帧 `识别: crosswalk`，状态机一次都没触发。
                # 根因是确认机制要求**连续** crosswalk_confirm_frames 帧，而检测器在
                # 远处是断续输出（透视压扁凑不够 cw_need 块就整帧返回 []）。
                # 连断 1 帧就把计数清零 -> 永远攒不满 -> 白不停车。
                # 改成**时间窗内计数**（crosswalk_confirm_window_sec 内命中 N 次），
                # 断续检出也能确认，同时仍然挡住单帧偶发误报。
                # 另外把"看见但没到阈值"打出来（2Hz），现场一眼分清是
                # "没检出" / "检出太远(cy/w 不够)" / "确认没攒够"。
                if _hit:
                    self._cw_hits.append(now)
                _win = float(self.sp.crosswalk_confirm_window_sec)
                self._cw_hits = [tt for tt in self._cw_hits if now - tt <= _win]
                if not _hit:
                    _tn = time.monotonic()
                    if (_tn - getattr(self, "_cw_nohit_t", -100.0)) > 0.5:
                        self._cw_nohit_t = _tn
                        log.info("【人行道未触发】cy=%.2f(阈%.2f) w=%.2f(阈%.2f) dist=%.2fm"
                                 " 窗口命中 %d/%d（%.1fs 内）",
                                 _cw_cy, self.sp.crosswalk_trigger_cy,
                                 _cw_w, self.sp.crosswalk_trigger_w, _cw_d,
                                 len(self._cw_hits), self.sp.crosswalk_confirm_frames, _win)
                # 窗口内命中 N 次即确认，单帧误报不会触发白停
                if len(self._cw_hits) >= self.sp.crosswalk_confirm_frames:
                    self._cw_hits = []
                    # 延迟刹车：确认后继续按巡航速度往前走 delay 秒再停
                    _delay = float(getattr(self.sp, "crosswalk_stop_delay_sec", 0.0))
                    if _delay > 0.0:
                        if self._cw_hold_t is None:
                            self._cw_hold_t = now
                        if (now - self._cw_hold_t) < _delay:
                            return self._out(now, 1, self.speed_cruise,
                                             note="crosswalk_delay")
                        self._cw_hold_t = None
                    # 2026-11-18：打出检出时的 cy/w，现场才知道是"检出晚"还是"阈值严"。
                    # 11:30 run 就是只有 det 行、没有 cy，误判成状态机阈值太严。
                    log.info("【人行道】触发: cy=%.2f w=%.2f dist=%.2fm（阈值 cy>%.2f/w>%.2f，%d帧/%.1fs）",
                             _cw_cy, _cw_w, _cw_d,
                             self.sp.crosswalk_trigger_cy, self.sp.crosswalk_trigger_w,
                             self.sp.crosswalk_confirm_frames, _win)
                    self._enter(State.CROSSWALK_STOP, now)
                    return self._brake_out(now, "crosswalk_stop")
            # 注意：**不要**在这里 `else: self._cw_hits = []`。
            # 检测器是断续输出的，"无 crosswalk 帧"是常态；窗口计数靠时间戳
            # 自然过期（上面每次有帧就按窗口过滤一遍），照样不会被单帧误报骗到。

            # ---- 2026-11-21 07:45 兜底：进段 7s 还没触发人行道 -> 强制停 ----
            # _t_cw_done 非空表示已经停过，绝不再来第二次（避免白停两遍）。
            if (self._t_cw_done is None
                    and (now - self._t_phase) >= float(self.sp.cw_force_stop_sec)):
                log.warning("【人行道兜底】进段 %.1fs 未识别到人行道，强制停 %.1fs",
                            now - self._t_phase, float(self.sp.crosswalk_stop_sec))
                self._enter(State.CROSSWALK_STOP, now)
                return self._brake_out(now, "crosswalk_force_stop")

        # [阶段 3]：红绿灯
        elif self.phase == 3:
            vis_green = (perce is not None and getattr(perce.signal, "state", "") == "green") or ("signal_green" in dets)
            if vis_green:
                # 2026-11-16：绿灯确认 0.5s 后才起步。原逻辑单帧绿灯立即起步，
                # 14:48 run 实测在传感器灯=红时出现过绿+红同帧的误报并直接起步，
                # 有闯红灯风险。0.5s 内绿丢失则重新计时。
                if self._t_green is None:
                    self._t_green = now
                elif now - self._t_green >= self.sp.signal_green_confirm_sec:
                    self._t_green = None
                    self._set_phase(4, now)
                    self._enter(State.CRUISE, now)
                    # 2026-11-19：绿灯起步同样锁直（同红灯/人行道）
                    self._t_signal_launch = now
                    self._t_straight_until = now + float(self.sp.signal_straight_sec)
                    return self._out(now, 1, self.speed_cruise, note="green_instant_launch")
            else:
                self._t_green = None

            # 2026-11-21 08:49：**人行道起步后 4s 内不许红灯停**（用户要求）。
            # 11-18 曾把这条"4s 下限"删掉，现在按用户要求加回来：
            # 车头刚离开斑马线时，画面里的斑马线/停止线会被板宽测距当成红灯，
            # 导致"停完 10s 起步 1 秒又停 8 秒"。signal_min_after_cw_sec 之前
            # 只在 dataclass 里定义、代码里没有任何使用点（死参数），现在接上。
            # 降速不受此限（不改变停车结果）；6s 兜底也不受此限。
            _since_cw = None if self._t_cw_done is None else (now - self._t_cw_done)
            _cw_guard = (_since_cw is not None
                         and _since_cw < float(self.sp.signal_min_after_cw_sec))

            vision_w = self._vision_dist_w(perce, dets)
            if vision_w >= self.sp.signal_stop_w and not _cw_guard:
                self._enter(State.SIGNAL_STOP, now)
                return self._brake_out(now, "vision_ratio_stop")
            elif vision_w >= self.sp.signal_slow_w:
                return self._out(now, 1, self.speed_creep, note="vision_ratio_slow")

            vdet = dets.get("signal_red")
            if (vdet and getattr(vdet, "confidence", 0.0) >= self.sp.signal_red_conf
                    and not _cw_guard):
                self._enter(State.SIGNAL_STOP, now)
                return self._brake_out(now, "high_conf_red_stop")

            # ---- 2026-11-21 07:45 兜底：进段 7s 还没识别到灯 -> 强制停一次 ----
            # 停在 SIGNAL_STOP 里，靠它自己的 signal_max_stop_sec(8s) 强制起步，
            # 所以不会卡死；_sig_forced 保证一个阶段只触发一次。
            if (not self._sig_forced
                    and (now - self._t_phase) >= float(self.sp.signal_force_stop_sec)):
                self._sig_forced = True
                log.warning("【红绿灯兜底】进段 %.1fs 未识别到灯，强制停 %.1fs",
                            now - self._t_phase, float(self.sp.signal_max_stop_sec))
                self._enter(State.SIGNAL_STOP, now)
                return self._brake_out(now, "signal_force_stop")

        # [阶段 4]：S 弯 + 锥桶（白名单只放 cone 和 park_tape）
        elif self.phase == 4:
            # 2026-11-26 15:55 用户要求："过了红绿灯 2s 后就走一个 S 弯，先往左再往右，
            # 大概延伸 10m，锥桶避障关闭"。
            # ⚠ 必须在推进阶段 5 **之前**处理：锥桶关掉后 `cones_done` 恒真，
            #   45s 门控一开就会直接跳泊车，S 弯根本没机会执行。
            if bool(getattr(self.sp, "s_curve_enable", True)) and not self._s_curve_done:
                if (now - self._t_phase) >= float(self.sp.s_curve_delay_sec):
                    _mode = str(getattr(self.sp, "s_curve_mode", "bias")).lower()
                    _leg = float(self.sp.s_curve_leg_sec)
                    if _mode == "open":
                        _desc = (f"开环盲打：左 {self.sp.s_curve_deg:.0f}°×{_leg:.1f}s -> "
                                 f"右 {self.sp.s_curve_deg:.0f}°×{2*_leg:.1f}s -> 回正 {_leg:.1f}s")
                    else:
                        _desc = (f"循迹 bias（PD 在线）：左 {self.sp.s_curve_bias_px:.0f}px×{_leg:.1f}s -> "
                                 f"右 {self.sp.s_curve_bias_px:.0f}px×{2*_leg:.1f}s -> 回中 {_leg:.1f}s")
                    log.info("【S 弯】过红绿灯 %.1fs，开始 %s", now - self._t_phase, _desc)
                    self._enter(State.S_CURVE, now)
                    return self._st_s_curve(now, dt, healthy, dets, lane_valid, perce)
                return self._out(now, 1, self.speed_cruise, note="s_curve_delay")
            tape = dets.get("park_tape")
            # 2026-11-18 16:47 用户要求"先把锥桶避障关了"。
            # cone_enable=false 时本阶段视为"已绕完"，车直行穿锥桶区、直接推进阶段 5，
            # 只保留循迹 + 泊车。⚠ 直行 = 会撞锥桶（撞锥 +20s / 拖行 >2m 失败），
            # 只在专门验证别的模块时关；比完记得改回 true。
            cones_done = ((not bool(getattr(self.sp, "cone_enable", True)))
                          or self._cone_passes >= self.sp.cone_done_after)
            # 黄胶带贴到画面底部 + 落在中线附近：只可能是停车区入口那条
            # （赛道每 10m 的标识带不会贴底；画面边缘的黄色反光会贴底但 cx 极端）。
            # 它在这里的作用**只是**把阶段推进到 5，不直接触发泊车。
            tape_very_near = (tape is not None and tape.cy > 0.88
                              and 0.25 <= float(tape.cx) <= 0.75)
            # 2026-11-28：阶段 4 满 park_after_phase4_sec(7s) 才认停车区特征。
            _p4_sec = now - self._t_phase
            _p4_need = float(getattr(self.sp, "park_after_phase4_sec", 0.0))
            _p4_ok = (_p4_need <= 0.0) or (_p4_sec >= _p4_need)
            # 2026-11-15：进阶段 5 的判据都过 45s 门控；未满 45s 继续巡航。
            if _p4_ok and (cones_done or tape_very_near) and self._park_gate_open(now):
                # 规则：锥桶绕完（正常）或看到停车区入口黄线（兜底）才进阶段 5。
                # 不设"阶段超时强制泊车"——车在赛道中间静止 >20s 直接判比赛失败。
                log.info("阶段 4 -> 5：进段 %.1fs（门槛 %.1fs），锥桶 %d/%d，黄线贴底=%s",
                         _p4_sec, _p4_need, self._cone_passes,
                         int(self.sp.cone_done_after), "是" if tape_very_near else "否")
                self._set_phase(5, now)
                # 本帧不继续判定，下一帧走阶段 5（最多晚 1 帧 = 33ms）
                return self._out(now, 1, self.speed_cruise, note="enter_park_phase")
            elif cones_done or tape_very_near:
                # 已识别到该进泊车，但还没满 park_enable_after_sec 且锥桶未绕满：
                # 继续巡航。2026-11-16 修：这里原来偷偷 _set_phase(5) 把 45s 门控
                # 旁路掉了（14:12 run 锥桶计数 0 就泊车、14:18 计数 1 就泊车，
                # 全是这个分支干的），现在与注释一致——不切阶段。
                return self._out(now, 1, self.speed_cruise,
                                 note=("park_phase4_wait" if not _p4_ok else "park_gate_wait"))

            cone = None
            # 2026-11-18 16:47：锥桶避障总开关（默认 true）。关掉后整段不触发，
            # 连【锥桶未触发】诊断日志也不会刷屏。
            # 2026-11-26 16:47：进阶段 4 满 N 秒后关闭"新避障触发"（用户要求）。
            # 只关入口，不改 cones_done 与正在进行的 slalom —— 半路截断会让车歪着走。
            _cone_win = float(getattr(self.sp, "cone_disable_after_phase_sec", 0.0))
            _cone_win_open = (_cone_win <= 0.0) or ((now - self._t_phase) < _cone_win)
            if (not _cone_win_open) and not getattr(self, "_cone_win_closed_logged", False):
                self._cone_win_closed_logged = True
                log.info("【锥桶】阶段4 已过 %.1fs（阈值 %.1fs），关闭锥桶避障",
                         now - self._t_phase, _cone_win)
            # 2026-11-29 11:38：写死触发（第2锥）**不受冷却时间限制**。
            # 冷却本来是防"同一个锥被当成新锥二次触发"，而写死触发是显式排定的，
            # 让冷却挡住它就等于把"从触发时刻算"变成"从冷却结束算"，截断也就白做了。
            _ft_pre = float(getattr(self, "_seq_force_t", -1e9))
            if (_ft_pre > 0.0 and now >= _ft_pre and int(getattr(self, "_seq_idx", 0)) == 0
                    and bool(getattr(self.sp, "cone_enable", True)) and _cone_win_open):
                self._cone_cooldown_until = 0.0
            if (bool(getattr(self.sp, "cone_enable", True)) and _cone_win_open
                    and now >= self._cone_cooldown_until):
                cone = self._nearest_cone(dets, perce)
                # 刚绕过去那个锥桶还在画面最底部（cy 很大、框更高），它不是"新锥"。
                # 不加这层，缩短冷却后会被同一个锥桶二次触发，白横移一次。
                if (cone is not None
                        and float(getattr(cone, "cy", 0.0) or 0.0) > self.sp.cone_trigger_cy_max):
                    cone = None

            # 触发判据（2026-11-17 现场校准后改）：
            #   ⚠ 这台车配的距离模型（cy→m，y0=0.3667/a=0.125）在现场是错的：
            #     画面里那个 17px 高的锥桶被算成 0.33m，按几何推算其实在 4~6m 外。
            #     拿它当"米"用，会把触发点提前好几米。
            #   所以主判据改为**锥桶框高度**（与标定无关，越近越大）：
            #     h >= cone_trigger_h(0.05=12px) ≈ 2m（24px/m 标尺），给足横移时间。
            #   cy 只作兜底（框高度受抖动影响时的那一帧也能触发）。
            hit = False
            hon = 0.0
            d_cal = -1.0
            if cone is not None:
                cy = float(getattr(cone, "cy", 0.0) or 0.0)
                hon = float(getattr(cone, "h", 0.0) or 0.0)
                h_px = max(1.0, hon * 240.0)
                d_cal = self.sp.cone_h_cal_m_px / h_px   # 按 1m=24px 统一标尺换算的真实距离
                if bool(getattr(self.sp, "cone_seq_enable", False)):
                    # 2026-11-26：简单序列模式用独立触发距离（用户："1.5m 的时候加上 -20"）
                    hit = hon >= float(self.sp.cone_seq_trigger_h)
                    # 2026-11-27 11:25：**同锥防重复触发**。
                    # 现场：11:20:44.5 触发 -> 0.25s 结束 -> 11:20:45.6 又触发一次，
                    # 两次都是 12~13px≈1.5m，1.1s 车根本走不到第 2 个锥（间距 3m），
                    # 所以第二次就是**同一个锥**。而 cone_cooldown_sec 只有 0.3s，挡不住。
                    # 后果：同一次避障被记成 2 次通过（通过数直接 2/2 提前进泊车），
                    # 且方向可能翻转把车推歪。这里用时间锁：一次避障后 N 秒内不再触发。
                    _lt = float(getattr(self, "_seq_lock_t", -1e9))
                    if hit and (now - _lt) < float(getattr(self.sp, "cone_seq_relock_sec", 1.2)):
                        hit = False
                else:
                    hit = (hon >= self.sp.cone_trigger_h) or (cy >= self.sp.cone_fallback_cy)
            # 2026-11-18 15:12 现场：第 1 个锥整趟没触发（车开到第 2 个锥才第一次触发），
            # 结果 _cone_idx 还是 0 -> 套用了"第 1 个"的方向。到底是被漏检、框太小、
            # 还是过了 cy 上限，光看日志看不出来。这里把"看见了但没到阈值"打出来（2Hz）。
            if cone is not None and not hit:
                _tn2 = time.monotonic()
                if (_tn2 - getattr(self, "_cone_nohit_t", -100.0)) > 0.5:
                    self._cone_nohit_t = _tn2
                    _thr_h = (float(self.sp.cone_seq_trigger_h)
                              if bool(getattr(self.sp, "cone_seq_enable", False))
                              else self.sp.cone_trigger_h)
                    log.info("【锥桶未触发】cx=%.2f 框高=%.0fpx(阈%.0f) 实距≈%.2fm cy=%.2f",
                             float(getattr(cone, "cx", 0.0)), hon * 240.0,
                             _thr_h * 240.0, d_cal,
                             float(getattr(cone, "cy", 0.0)))
            # 2026-11-28 13:54：第 1 锥完成后 3s 写死第 2 锥（用户要的"直接就开打"）。
            # 等待期内屏蔽视觉触发：车速只有 0.72m/s，两锥 3m 要 4.2s，
            # 1.2s 的 relock 挡不住"同一个锥被当成第 2 个"（框高 12->22px）。
            _ft = float(getattr(self, "_seq_force_t", -1e9))
            if _ft > 0.0:
                if now >= _ft:
                    self._seq_force_t = -1e9
                    # 2026-11-28 16:22 用户："撞到锥桶了，后面又在错误位置开始避障"。
                    # 写死触发原来**不受** cone_disable_after_phase_sec 约束，到点就开打，
                    # 哪怕车早就压过锥桶了。现在和视觉触发同一条门：窗口关了就不许再避障。
                    if _cone_win_open and bool(getattr(self.sp, "cone_enable", True)):
                        self._cone_hits = [1] * max(1, int(self.sp.cone_confirm_frames))
                        log.warning("【锥桶】第2锥写死触发（第1锥后 %.1fs，不看视觉）",
                                    float(getattr(self.sp, "cone_seq_force_next_sec", 0.0)))
                    else:
                        log.warning("【锥桶】第2锥写死时刻已过，但避障窗口已关闭"
                                    "（阶段4 已 %.1fs >= %.1fs），放弃这次避障",
                                    now - self._t_phase,
                                    float(getattr(self.sp, "cone_disable_after_phase_sec", 0.0)))
                elif hit:
                    hit = False
            self._cone_hits.append(1 if hit else 0)
            self._cone_hits = self._cone_hits[-self.sp.cone_confirm_window:]

            if sum(self._cone_hits) >= self.sp.cone_confirm_frames:
                self._cone_hits = []
                # 2026-11-26 20:38 用户方案：简单序列（骗 err），跳过建航向/反打/回正那一套。
                if bool(getattr(self.sp, "cone_seq_enable", False)):
                    # 方向：默认按锥桶相对**车道中心**的偏移自动判侧（不能用画面中心，
                    # 车本身偏一侧时会判反）。锥在右 -> 往左避；锥在左 -> 往右避。
                    # 2026-11-27 11:18 现场：连续 3 次"锥偏 +69~+180px"，全判成右侧 -> 全往左避
                    # -> 车一次次左偏，最后冲出左边界。而触发时日志是 `conf=0.60 CENTROID_SINGLE`
                    # —— 车道中心是**单线补全外推**的，`cx - center` 根本不可信。
                    # 规则：**只在双线且 conf>=0.8 时才用视觉判侧**；否则退回按"第几个锥"
                    # 写死方向（第 1 个在左 -> 往右避；第 2 个在右 -> 往左避）。
                    # 2026-11-27 11:25：**seq 方向只用"第几个锥"，不再看视觉**。
                    # 现场 5 次跑的证据：
                    #   · 走视觉判侧（双线 conf>=0.8）的两次：+24 -> 往左、-44 -> 往右，正确
                    #   · 退回规则兜底的两次：代码写的是 idx%2==1，第 1 个锥算出"往右"，
                    #     与 slalom 规则（第 1 个在右 -> 往左，`_cone_avoid_bias=-px if idx%2==0`）
                    #     **正好相反**，车往锥桶那侧打 -> 出跑道
                    # 而且同一锥 1.0s 内会被二次触发（冷却只有 0.3s），
                    # 视觉判侧两次结果一正一反时方向就翻转 -> 车左右摇摆。
                    # 结论：方向必须**只由 idx 决定**，同一锥重复触发也永远同向。
                    _idx2 = int(self._cone_idx)
                    # 2026-11-30 16:28：`--s5c2` 时锥桶左右对调（cone_dir_flip=true），
                    # 这里整体取反即可，下游都用 _seq_left_first 算 bias 符号，改一处就够。
                    _flip = bool(getattr(self.sp, "cone_dir_flip", False))
                    _first_left = ((_idx2 % 2 == 0) != _flip)   # idx0=第1个 -> 往左；idx1 -> 往右
                    _off_px = 0.0
                    log.info("【锥桶】方向按规则：第%d个 -> 往%s（不看视觉）",
                             _idx2 + 1, "左" if _first_left else "右")
                    self._seq_left_first = _first_left
                    self._seq_idx = _idx2       # 本次是第几个锥（0=第1个）
                    # 2026-11-27 11:30：**seq 分支原来从不递增 _cone_idx**。
                    # 之前的交替方向其实是"视觉判侧"凑出来的；现在视觉关了，
                    # 不递增的话两个锥都会判成"第 1 个 -> 往左"，第 2 个锥直接朝它打。
                    self._cone_idx = min(_idx2 + 1,
                                         max(1, int(self.sp.cone_done_after) - 1))
                    self._seq_lock_t = now      # 同锥防重复触发锁（见上）
                    # 2026-11-29 11:38 用户要求：力计时改成**从第1锥触发时刻算起**
                    # （原来从第1锥动作结束算）。小于整个动作时长(0.24s)时，
                    # 第2锥会在第1锥动作中间启动，第1锥的回正被截断 —— 用户已确认接受。
                    if _idx2 == 0:
                        _f0 = float(getattr(self.sp, "cone_seq_force_next_sec", 0.0))
                        if _f0 > 0.0:
                            self._seq_force_t = now + _f0
                            log.info("【锥桶】第1锥触发，%.2fs 后（从**触发时刻**算）"
                                     "写死启动第2锥（动作总长 %.2fs）",
                                     _f0, 2.0 * float(self.sp.cone_seq_leg_sec))
                    log.info("【锥桶】简单序列触发（框高 %.0fpx≈%.2fm，锥偏%+.0fpx）："
                             "先%s %.1f°×%.2fs -> 回 %.1f°×%.2fs",
                             hon * 240.0, d_cal, _off_px,
                             "左" if _first_left else "右",
                             self.sp.cone_seq_deg, self.sp.cone_seq_leg_sec,
                             self.sp.cone_seq_back_deg, self.sp.cone_seq_leg_sec)
                    self._enter(State.CONE_SEQ, now)
                    return self._out(now, 1, self.speed_cruise, bias=0.0, note="cone_seq_start")
                self._cone_seen = 0
                self._cone_release_cnt = 0
                # ⚠ 不能用 cone.distance_m 当种子：那套 cy→m 模型会把 1m 的锥报成 0.33m，
                # 而 0.33 <= cone_open_pass_m(0.40) 会让开环序列**第一帧就跳进反打**，
                # 保持段被整段跳过（实测 open 段只剩 5 帧、反打却拖了 24 帧）。
                # 这里一律从 99 起算，由 _cone_dist_cal（框高换算）在 slalom 里更新。
                self._cone_min_dist = 99.0
                self._cone_max_cy = float(getattr(cone, "cy", 0.0) or 0.0) if cone is not None else 0.0
                # 判侧必须以**车道中心**为基准，不能用画面中心：
                # 车偏在道左时，左边那个锥桶可能落在画面中心右侧，按画面中心
                # 会误判成"锥桶在右 -> 往左避"，正好把车推出左边界
                # （2026-11-16 现场场景）。车道中心不可用时才退回画面中心兜底。
                px = float(self.sp.cone_avoid_px)
                lane_c = self._lane_center_norm(perce)
                off = 0.0
                # 方向由"这是第几个锥"决定（2026-11-18）：原来用 _cone_passes，
                # 一旦某个锥没被确认"真绕过"，计数不涨，第 2 个锥会退回第 1 个的方向。
                # 放在分支外，cone_rule_dir=false 时日志也要用。
                idx = min(int(self._cone_idx), max(1, int(self.sp.cone_done_after) - 1))
                if self.sp.cone_rule_dir:
                    # 规则写死方向（决策层）——2026-11-18 用户现场确认：
                    #   **第 1 个锥在右 -> 往左避（bias<0）**
                    #   **第 2 个锥在左 -> 往右避（bias>0）**
                    # 触发时机与退出仍由视觉闭环负责，这里只定"往哪边"。
                    # 用户 2026-11-18 现场确认：**第 1 个锥桶在车道右侧 -> 往左避（bias<0）；
                    # 第 2 个在左侧 -> 往右避（bias>0）**。
                    # （14:58 我按录像红线判过一次反，但那段 hw=73 而真值 115，
                    #   车道中心本身估歪了，录像判侧不可靠 —— 以用户现场为准。）
                    self._cone_avoid_bias = -px if idx % 2 == 0 else px
                    # 2026-11-17 实车：16:57 run 锥桶其实在**左**（cx=0.33，中心0.50），
                    # 规则说"第1个往左" → 车直接朝锥桶打过去、拐出跑道。
                    # 所以加一条硬保护：只要锥桶明显偏在一侧（>=40px），一律往反方向避，
                    # 规则只在"锥桶就在中间、看不清哪边"时才决定方向。
                    #
                    # ⚠ 2026-11-18 14:09 现场：用户再次确认方向是**第 1 个往左、第 2 个往右**，
                    # 而这条保护在锥桶段把第 2 个锥又翻回往左（"锥在右 32px"），
                    # 车直接奔着左边车道线去。锥桶段的车道中心本来不可信
                    # （hw 68~101、conf 会崩到 0.3），所以规则优先：
                    # cone_rule_strict=true 时视觉判侧**只记日志、不改方向**。
                    if lane_c is not None and cone is not None:
                        _off = (float(cone.cx) - lane_c) * self._proc_w
                        _want = (-math.copysign(px, _off)
                                 if abs(_off) >= self.sp.cone_vision_override_px else 0.0)
                        if bool(getattr(self.sp, "cone_rule_strict", True)):
                            if _want != 0.0 and (_want > 0.0) != (self._cone_avoid_bias > 0.0):
                                log.info("【绕锥】视觉想往%s避（锥偏%+.0fpx），规则优先："
                                         "第%d个固定往%s",
                                         "左" if _want < 0 else "右", _off, idx + 1,
                                         "左" if self._cone_avoid_bias < 0 else "右")
                            # ---- 2026-11-18 15:12 硬底线：规则优先，但**绝不朝锥打** ----
                            # 录像实测两趟摆位不同：15:06 锥在红线右侧、15:12 锥在左侧
                            # （x=400 vs 中线 540，左右白线中点 555 —— 车道中心没算错）。
                            # 固定规则不可能两种情况都对，所以只要锥明显落在**避让方向同侧**
                            # 且距离够近，就按"远离锥桶"的方向避，不让车对着锥冲。
                            if (abs(_off) >= max(float(self.sp.cone_no_toward_px),
                                                 float(self.sp.cone_never_into_px))
                                    and (_off * self._cone_avoid_bias) > 0.0):
                                self._cone_avoid_bias = -math.copysign(px, _off)
                                log.warning("【绕锥】规则会让车朝锥打（锥偏%+.0fpx 在避让侧）"
                                            " -> 改为往%s避", _off,
                                            "左" if self._cone_avoid_bias < 0 else "右")
                        else:
                            if _want != 0.0:
                                self._cone_avoid_bias = _want
                                log.warning("【绕锥】规则(第%d个往%s)与视觉(锥在%s %.0fpx)冲突，"
                                            "按视觉往%s避",
                                            idx + 1, "左" if idx % 2 == 0 else "右",
                                            "左" if _off < 0 else "右", abs(_off),
                                            "左" if _want < 0 else "右")
                            # 2026-11-18 绝不朝锥打（比 40px 覆盖更早介入）：
                            # 锥落在**已定避让方向的同侧**（off*bias>0）就是朝锥打。
                            # 10:46 run 锥只偏左 7px，没到 40px，规则 bias=-55 直接撞上去。
                            # 这里只比 |off|（乘积量纲是 px²，不能拿 px 阈值直接比）；
                            # 5px 死区避开锥贴中线时的 cx 抖动。
                            if (abs(_off) >= self.sp.cone_no_toward_px
                                    and _off * self._cone_avoid_bias > 0.0):
                                self._cone_avoid_bias = -math.copysign(px, _off)
                                log.warning("【绕锥】绝不朝锥打：锥在%s %.0fpx，规则方向相反 -> "
                                            "强制往%s避",
                                            "左" if _off < 0 else "右", abs(_off),
                                            "左" if self._cone_avoid_bias < 0 else "右")
                    # 2026-11-16 补：车若已经在这一侧、且已经接近/超过目标落点，
                    # 就不再额外要求横移。bias 是"目标横向落点"，不是"继续往这
                    # 边打舵"；否则车贴右边界时还被命令往右顶，白送压线风险。
                    err_now = float(getattr(getattr(perce, "lane", None), "error_px", 0.0) or 0.0)
                    # 注意必须用"偏置方向的投影"判断，不能乘 bias 幅值：
                    # 10px * 55px = 550 会误判成"已经在避让侧"，把 55px 缩成 10px。
                    side = 1.0 if self._cone_avoid_bias > 0.0 else -1.0
                    if err_now * side >= max(0.0, px - 8.0):
                        self._cone_avoid_bias = math.copysign(
                            min(abs(err_now), px), self._cone_avoid_bias)
                    why = "rule%d" % (idx + 1)
                    if lane_c is not None and cone is not None:
                        off = (float(cone.cx) - lane_c) * self._proc_w  # 仅供日志对照
                elif lane_c is None or cone is None:
                    side = 1.0 if cone is not None and cone.cx > 0.5 else -1.0
                    self._cone_avoid_bias = -side * px
                    why = "img"
                else:
                    off = (float(cone.cx) - lane_c) * self._proc_w
                    if abs(off) <= 8.0:
                        # 锥桶就压在车道中线上：往"空间更大"的那侧避，
                        # 即远离车当前偏移方向（车在左就往右避，反之亦然）
                        sign = 1.0 if float(perce.lane.error_px) >= 0.0 else -1.0
                        self._cone_avoid_bias = -sign * px
                        why = "room"
                    else:
                        self._cone_avoid_bias = -math.copysign(px, off)
                        why = "lane"
                # 2026-11-18：目标横移量按障碍物实际偏移给（参考 Control_avoid 的
                # `error2 -= (len1 + offset)` 思路：偏多少避多少 + 固定余量），
                # 再夹在 [min, cone_avoid_px] 里。锥贴边(50~65px)时仍取满量 55，
                # 锥就在中线附近(<=10px)时只避 30~35px，不再"白横移一大把"。
                _off_abs = (abs(off) if (lane_c is not None and cone is not None) else px)
                self._cone_avoid_dyn = min(
                    float(px),
                    max(float(self.sp.cone_avoid_min_px),
                        float(_off_abs) + float(self.sp.cone_avoid_margin_px)))
                self._avoid_lost_sec = 0.0
                # 本次 open 动作从"建航向"重新开始（位置闭环用）
                self._open_ph = "build"
                self._open_ph_t = now
                self._open_build_el = float(self.sp.cone_open_sec)
                self._reach_cnt = 0
                self._cone_bias_ph = "approach"
                self._cone_bias_t = now
                self._cone_release_from = 0.0
                self._cone_mode_locked = None
                self._cone_bad_lane = 0
                self._cone_edge_cnt = 0
                self._t_cone2_guard = 0.0     # 新锥开始避障，兜底失效
                self._cone_idx = min(int(idx) + 1,
                                     max(1, int(self.sp.cone_done_after) - 1))
                self._enter(State.CONE_SLALOM, now)
                log.info("锥桶触发: 框高=%.0fpx(阈%.0f) 实距≈%.2fm cx=%.2f 车道中心=%.2f "
                         "横向偏移=%+.0fpx(%s) -> bias=%.0fpx",
                         float(getattr(cone, "h", 0.0) or 0.0) * 240.0,
                         self.sp.cone_trigger_h * 240.0,
                         self.sp.cone_h_cal_m_px / max(1.0, float(getattr(cone, "h", 0.0) or 0.0) * 240.0),
                         cone.cx if cone is not None else -1,
                         lane_c if lane_c is not None else -1.0, off, why,
                         self._cone_avoid_bias)
                if self._cone_open_mode():
                    # open 模式：触发帧也给固定舵角，不给 bias。
                    # 否则控制层会走"PD+bias"闭环 1 帧，和随后的开环固定舵角抢舵，
                    # 就是用户说的"两个控制目标同时生效"。
                    _sg0 = 1.0 if self._cone_avoid_bias >= 0.0 else -1.0
                    return self._out(now, 1, self.speed_slalom,
                                     fixed_steer=self.center_deg - _sg0 * self.sp.cone_open_deg,
                                     note="cone_enter_open")
                return self._out(now, 1, self.speed_slalom,
                                 bias=self._cone_avoid_bias, note="cone_avoid")

        # [阶段 5]：泊车区（白名单只放 park_tape 和 barrier）
        elif self.phase == 5:
            tape = dets.get("park_tape")
            barrier = dets.get("barrier")
            # 2026-11-28 14:38：黄线统一用 park_select_tape_m(2m) 触发，
            # 不再用 park_select_dist_m(1.8) —— 后者是给"挡板进 1.8m 交棒选位"用的。
            tape_near = tape is not None and (
                0.25 <= float(getattr(tape, "cx", 0.5)) <= 0.75) and (
                tape.cy > 0.62
                or (0 < tape.distance_m <= float(getattr(self.sp, "park_select_tape_m", 2.0))))
            # 2026-11-28 14:29：进入泊车必须"可信挡板"：
            #   · cx 在画面中部（0.15~0.85）——贴边的近景块不是停车区挡板
            #   · 距离在 [park_entry_min_m, park_approach_dist_m] —— 排除 d=0.2m 的假框
            #   · 连续 park_entry_confirm 帧都满足，才进（单帧噪声不算）
            _bd = float(getattr(barrier, "distance_m", -1.0) or -1.0) if barrier is not None else -1.0
            _bcx = float(getattr(barrier, "cx", 0.5) or 0.5) if barrier is not None else -1.0
            _bw = float(getattr(barrier, "w", 1.0) or 1.0) if barrier is not None else 1.0
            _bar_ok = (barrier is not None and 0.15 <= _bcx <= 0.85
                       and self.sp.park_entry_min_m <= _bd <= self.sp.park_approach_dist_m
                       and _bw <= float(self.sp.park_entry_max_w))
            self._bar_near_cnt = (self._bar_near_cnt + 1) if _bar_ok else 0
            barrier_near = _bar_ok and self._bar_near_cnt >= max(1, int(self.sp.park_entry_confirm))
            if (barrier is not None and not _bar_ok
                    and (now - self._bar_rej_t) > 1.0):
                self._bar_rej_t = now
                log.info("【泊车·进入判据】挡板样本被拒：cx=%.2f w=%.2f d=%.2fm"
                         "（要求 cx 0.15~0.85，d %.2f~%.1fm，w<=%.2f）",
                         _bcx, _bw, _bd, self.sp.park_entry_min_m,
                         self.sp.park_approach_dist_m, self.sp.park_entry_max_w)
            tape_very_near = (tape is not None and tape.cy > 0.88
                              and 0.25 <= float(tape.cx) <= 0.75)
            # 2026-11-16：这里也统一过 45s 门控（防御性双保险）——阶段 5 只应
            # 从门控放行的入口进来，否则门控会被任何旁路绕开。
            if (now >= self._park_abort_until and (tape_near or barrier_near or tape_very_near)
                    and self._park_gate_open(now)):
                self._enter(State.PARK_APPROACH, now)
                return self._out(now, 1, self.speed_creep, note="park_approach")

        if lane_valid:
            self._lane_lost_since = None
            # 第 1 个锥绕完后的兜底：把目标点压到远离第 2 个锥的一侧，
            # 即使第 2 个锥没被检出，车也不会贴着它那侧开过去（3m 只够 ~4s）。
            # 只有车道可信时兜底才有意义：车道估计崩了(hw 44~70、conf 0.1)
            # 再加偏置只会让 PD 在噪声上摆得更厉害（15:22 run err ±60 就是这样）。
            _ln = getattr(perce, "lane", None) if perce is not None else None
            _lw = -1.0
            if _ln is not None:
                _L = float(getattr(_ln, "left_px", -1.0) or -1.0)
                _R = float(getattr(_ln, "right_px", -1.0) or -1.0)
                if _L > -1e6 and _R > _L:
                    _lw = _R - _L
            # 2026-11-18 15:38：宽度也要可信。锥桶段锁错线后 hw 会塌到 71（全宽 142），
            # 这时 err 的零点本身是错的，再叠 +20 的兜底偏置只会把车推得更偏
            # （15:38 run 过完第 1 个锥 err 从 -34 一路到 -71 就是这个）。
            _lane_trust = bool(_ln is not None and getattr(_ln, "valid", False)
                               and float(getattr(_ln, "confidence", 0.0) or 0.0) >= 0.5
                               and _lw >= float(self.sp.cone_wide_min_px))
            # ⚠ 2026-11-18 16:13 现场：车已经偏到 +46px，这个 +20 还在继续往右推，
            # `ctl` 被抵消成 -2（PD 完全没在纠偏），车一路顶着右边界走 —— 正是
            # 用户"优先不出跑道"要禁止的。所以：**车已经在目标侧、且偏离够多时不再推**，
            # 把控制权交回巡线让它自己回中线。
            _g = float(self.sp.cone2_guard_px)
            _e_now = float(getattr(_ln, "error_px", 0.0) or 0.0) if _ln is not None else 0.0
            _already_there = (_g != 0.0 and (_e_now * _g) > 0.0
                              and abs(_e_now) >= abs(_g) * 0.8)
            # 2026-11-27 11:11：**简单序列模式禁用 cone2_guard**。
            # 该兜底是给老 slalom 设计的（注释写"第 2 个锥在左，所以往右 +20"），
            # 与现在"第 1 锥在左、第 2 锥在右"的规则相反 —— 它会主动把车推向第 2 个锥。
            # 现场日志：seq 完成后突然 `偏置: 20.0`，把 err=-11.8 直接顶成 ctl=-31，
            # 车被横推一把冲出去。seq 模式自己会判侧，不需要这个兜底。
            if (not bool(getattr(self.sp, "cone_seq_enable", False))
                    and _lane_trust and not _already_there and self._t_cone2_guard > 0.0
                    and (now - self._t_cone2_guard) < float(self.sp.cone2_guard_sec)
                    and _g != 0.0):
                return self._out(now, 1, self.speed_cruise,
                                 bias=_g, note="cone2_guard")
            return self._out(now, 1, self.speed_cruise, note="cruise")

        if self._lane_lost_since is None:
            self._lane_lost_since = now

        lost = now - self._lane_lost_since
        if lost < self.sp.lane_lost_stop_sec:
            return self._out(now, 1, self.speed_creep, note="lane_lost_creep")

        if (now - self._lane_retry_t) >= self.sp.lane_lost_retry_sec:
            self._lane_retry_t = now
            return self._out(now, 1, self.speed_creep, note="lane_lost_retry")

        return self._brake_out(now, "lane_lost_stop")

    def _st_crosswalk_stop(self, now, dt, healthy, dets, lane_valid, perce):
        if not self._announced:
            self._announced = True
            self.audio.speak(self.sp.announcement)
        elapsed = now - self._t_state
        audio_done = not getattr(self.audio, "busy", False)
        # 2026-12-02 10:48 用户："播报超时…直接放行 去掉"。
        #   原来这里在停够 crosswalk_stop_sec 后又硬等 announce_wait_max_sec，
        #   会把正常播报截断。现在默认 **0 = 关闭**，行为回到"等音频播完再走"
        #   （仅当显式配 >0 时才启用上限）。
        _wait_max = float(getattr(self.sp, "announce_wait_max_sec", 0.0))
        if (_wait_max > 0.0 and not audio_done
                and elapsed >= self.sp.crosswalk_stop_sec + _wait_max):
            audio_done = True
            log.warning("【人行道】播报超时（播放器卡住 %.1fs），不等音频直接放行",
                        elapsed - self.sp.crosswalk_stop_sec)
        if (elapsed >= self.sp.crosswalk_stop_sec and audio_done) or elapsed >= self.sp.max_stationary_sec:
            self._enter(State.CRUISE, now)
            self._set_phase(3, now)  # 直接切入阶段3，关闭斑马线识别
            self._t_cw_done = now    # 2026-11-18：起步时刻，供时间兜底与忽略窗口
            # 起步先锁直一小段：此刻车头还压在斑马线上，交回巡线容易被误判带偏
            self._t_straight_until = now + self.sp.crosswalk_straight_sec
            # 2026-11-18 18:39：锁直结束后同样要等一帧可信线再放全速
            # （10:38 run：停车期间 err 从 -14 漂到 -63，起步后一路偏到 -85px 出界）
            self._arm_launch_trust(now)
            return self._out(now, 1, self.speed_creep, note="crosswalk_done")
        return self._brake_out(now, "crosswalk_stop")

    def _st_signal_stop(self, now, dt, healthy, dets, lane_valid, perce):
        elapsed = now - self._t_state
        # 2026-11-28 16:34：硬编码脉冲段去掉，统一由 _brake_out 的 brake_pulse_sec 负责

        # 2026-11-16：强制起步 7s -> 8s（比赛规则按红灯最长等待时间调整）
        # 2026-11-18 19:59：8.0 -> 参数（config mission.signal_max_stop_sec）
        # 2026-11-19：红绿灯起步也锁直一小段（原来只有人行道有，红绿灯没有）。
        # 现场证据（10:34 run）：停车 8s 期间车头压在停止线上，视觉把停止线
        # 当车道线（conf=0.95、双线宽=174，看起来完全正常），起步瞬间
        # launch_trust 一击即放，PD 按 err=+47.7 打舵 114°、油门 12200 -> 冲出去。
        # 锁直期间用中位舵角直走，让车先离开停止线、画面恢复干净再交回巡线。
        if elapsed >= float(self.sp.signal_max_stop_sec):
            self._set_phase(4, now)
            self._enter(State.CRUISE, now)
            self._t_signal_launch = now
            # 2026-11-19：锁直（同人行道起步）。此刻车头还压在停止线上，
            # 视觉给的 err 极可能是"停止线/斑马线"的假线，不能直接拿去 PD。
            self._t_straight_until = now + float(self.sp.signal_straight_sec)
            # 2026-11-18 18:39：停车 8 秒期间视觉已退化（PRED/low_light），
            # 起步先等一帧可信线再放全速，否则假误差直接带出边线。
            self._arm_launch_trust(now)
            log.info("停车满%.1f秒，起步！阶段 3 -> 4", float(self.sp.signal_max_stop_sec))
            return self._out(now, 1, self.speed_cruise, note="stop_8s_passed")

        gdet = dets.get("signal_green")
        conf = float(getattr(gdet, "confidence", 0.0)) if gdet is not None else 0.0
        if conf >= self.sp.signal_green_conf:
            if self._t_green is None:
                self._t_green = now
            elif now - self._t_green >= self.sp.signal_green_confirm_sec:
                self._set_phase(4, now)
                self._enter(State.CRUISE, now)
                self._t_green = None
                self._t_signal_launch = now
                # 2026-11-19：绿灯起步同样锁直
                self._t_straight_until = now + float(self.sp.signal_straight_sec)
                self._arm_launch_trust(now)
                return self._out(now, 1, self.speed_cruise, note="green_launch")
        else:
            self._t_green = None

        return self._brake_out(now, "signal_wait")

    def _finish_avoid(self, now: float, count_pass: bool = True):
        """结束一次避障；count_pass=False 用于"根本没靠近就丢失"的误触发。

        2026-11-18：额外记录 `_last_cone_passed`（严格判据：框到过车头高度或
        真靠近到 cone_open_pass_m）。它只用于"车已在避让侧就跳过建航向"这道闸门
        ——第 2 个锥必须**先确认第 1 个真的被绕过**，否则不许凭 err 就省掉避障动作。
        通过数仍按原口径记，避免影响 cone_done_after / 泊车门槛。
        """
        self._last_cone_passed = self._cone_was_passed()
        self._avoid_state = "INIT"
        if count_pass:
            self._cone_passes += 1
        # 第 1 个锥绕完、且赛道上还有第 2 个 -> 起一段"避开第 2 个锥"的兜底
        if self._cone_passes == 1 and int(self.sp.cone_done_after) >= 2:
            self._t_cone2_guard = now
        self._cone_cooldown_until = now + self.sp.cone_cooldown_sec
        self._cone_seen = 0
        self._cone_hits = []
        self._cone_max_cy = 0.0
        self._cone_release_cnt = 0
        self._cone_min_dist = 99.0
        self._cone_avoid_bias = 0.0
        self._cone_avoid_dyn = 0.0
        self._cone_bias_ph = "approach"
        self._cone_release_from = 0.0
        self._cone_mode_locked = None
        self._cone_bad_lane = 0
        self._cone_edge_cnt = 0        # 连续"顶到车道边界"的帧数（安全优先）
        self._open_ph = "build"
        self._reach_cnt = 0
        self._avoid_lost_sec = 0.0
        self._avoid_lost_warned = False
        self._enter(State.CRUISE, now)

    def _cone_was_passed(self) -> bool:
        """本次避障是否**真的**把锥桶让过去了（严格判据，用于第 2 个锥的闸门）。

        13:55 run：第 1 个锥 cy 最大只到 0.46、最近 1.07m，程序却把它记成"绕过"，
        于是第 2 个锥一进来就判"车已在避让侧"，一帧舵没打。这里要求
        框到过车头高度(cy>=cone_exit_cy) 或 真靠近到 cone_open_pass_m。
        """
        if self._cone_max_cy >= float(self.sp.cone_exit_cy):
            return True
        return 0.0 < self._cone_min_dist <= float(self.sp.cone_open_pass_m)

    def _cone_bias_follow(self, now, dt, dets, perce):
        """hybrid 避障：循迹 PD 全程在线，避障量**直接叠加到 err**（平移目标落点）。

        对应参考代码 `error2 -= (len1 + avoid_offset)` 然后 PD + 角度限幅：
        避障不是"接管方向盘"，而是"把车道中心挪一个位置让 PD 去追"。
        好处：横移过程中循迹一直在纠正，车不会像纯开环那样跑偏。
        做法：
          approach —— 目标点从 0 斜坡推到 dyn（cone_avoid_dyn，几何化目标量）
          release  —— 锥桶到车头/已到位后，目标点斜坡收回 0
        """
        side = 1.0 if self._cone_avoid_bias >= 0.0 else -1.0
        dyn = float(self._cone_avoid_dyn or self.sp.cone_avoid_px)
        cone = self._nearest_cone(dets, perce)
        d_now = self._cone_dist_cal(cone)
        cy_now = float(getattr(cone, "cy", 0.0) or 0.0) if cone is not None else -1.0
        if 0 < d_now < self._cone_min_dist:
            self._cone_min_dist = d_now
        if cy_now > self._cone_max_cy:
            self._cone_max_cy = cy_now
        # 锥已到车头：距离到 0.4m，或"距离<=0.6m 且框高到 cy"
        at_head = ((0.0 < d_now <= float(self.sp.cone_open_pass_m))
                   or (0.0 < d_now <= float(self.sp.cone_exit_m_close)
                       and cy_now >= float(self.sp.cone_exit_cy)))
        timeout = (now - self._t_state) > float(self.sp.cone_avoid_timeout_sec)
        err_now = float(getattr(perce.lane, "error_px", 0.0) or 0.0)

        # ---- 2026-11-18 14:58：区分"正在绕的锥"和"下一个锥" ----
        # 两锥纵向只隔 3m。绕第 1 个时，_nearest_cone 会很快锁上第 2 个（它更近更大），
        # 于是 at_head 被"下一个锥"触发 -> 第 1 个还没绕完就收尾，接着第 2 个因为
        # 已经太近(cy 过了触发上限)而不再触发 -> 直接撞上去。
        # 判据：锥出现在**正在避让的那一侧**（off*side>0）就是下一个锥，本次立即收尾，
        # 交给巡航重新触发它。
        _lane_c_now = self._lane_center_norm(perce)
        _off_now = 0.0
        if cone is not None and _lane_c_now is not None:
            _off_now = (float(cone.cx) - _lane_c_now) * self._proc_w
        _next_cone = (cone is not None
                      and (_off_now * side) > 0.0
                      and abs(_off_now) >= float(self.sp.cone_vision_override_px)
                      and 0.0 < d_now <= float(self.sp.cone_exit_m_close)
                      and (now - self._t_state) >= float(self.sp.cone_min_avoid_sec))
        if _next_cone:
            self._finish_avoid(now, count_pass=self._cone_was_passed())
            log.info("【循迹避障】画面里已是下一个锥（在避让侧 %+.0fpx，d=%.2fm）-> "
                     "收尾交给巡航重新触发", _off_now, d_now)
            return self._out(now, 1, self.speed_cruise, note="cone_bias_next")

        if self._cone_bias_ph == "approach":
            t = now - self._t_state
            _kick_s = max(0.0, float(self.sp.cone_bias_kick_sec))
            _kick_d = float(self.sp.cone_bias_kick_deg)
            # 起手：短促开环打一把（0.2~0.3s），让车头先转出来，避免"不敢绕"
            if _kick_s > 0.0 and _kick_d > 0.0 and t < _kick_s:
                return self._out(now, 1, self.speed_slalom,
                                 fixed_steer=self.center_deg - side * _kick_d,
                                 note="cone_bias_kick")
            ramp = min(1.0, max(0.0, t - _kick_s) / max(1e-3, float(self.sp.cone_bias_ramp_sec)))
            bias = side * dyn * ramp
            # 和 open 一样只走到"目标的一半"就交棒给反打：
            # 反打段车头还没回正，车会继续朝同侧平移，两段加起来才是完整落点。
            # （走到 47px 再反打 = 已经偏过头，仿真里冲到 42cm）
            _reach_h = max(12.0, (dyn - 8.0) * float(self.sp.cone_open_reach_ratio))
            reached = (err_now * side) >= _reach_h
            # 退出判据：锥到车头 / **已横移到目标落点**(位置闭环) / 锥消失 / 70% 超时
            # ⚠ 不要要求"锥还必须靠近到 cone_release_m"：锥桶一丢（d=-1）就永远不满足，
            #   会一路打满舵到超时（仿真里冲出 61cm）。
            if (at_head or reached
                    or (cone is None and t >= float(self.sp.cone_min_avoid_sec))
                    or t >= 0.7 * float(self.sp.cone_avoid_timeout_sec)):
                self._cone_bias_ph = "release"
                self._cone_bias_t = now
                # ⚠ 从"**实际已经横移到的位置**"开始收，不是从命令值 dyn 开始：
                # 建航向只走到目标一半就交棒，命令值还是 -55，而车只到 -24。
                # 从 -55 开始收会继续把车往左推（仿真里冲到头 52cm）。
                self._cone_release_from = err_now
                self._cone_bias_el = max(0.05, t)
                log.info("【循迹避障】横移到位收偏置：bias=%+.0fpx err=%+.0fpx "
                         "锥 d=%.2fm cy=%.2f 用时 %.2fs",
                         bias, err_now, d_now, cy_now, t)
            return self._out(now, 1, self.speed_slalom, bias=bias, note="cone_bias")

        # ---- release：循迹闭环回中（2026-11-18 用户："提高避障时循迹的优先级"）----
        # 这一段仍然是**闭环**：把目标落点直接定到"中线另一侧"一点（cone_release_target_px），
        # PD 为了让 err 收敛到那个目标，自然会给出一把反向舵把车头拉回来。
        # 为什么不写成"目标回到 0"：PD 舵角≈kp×误差，误差又被 ±25 限幅管着，
        # 只给 3° 反打，从偏 25cm 的地方根本刹不住（仿真峰值冲到 43cm）。
        # 目标放到另一侧后等效误差 = |err|+target，限幅窗口也跟着放大 -> 反打有力，
        # 而且车道线一直在参与（车提前回正了，误差自然变小，不会过冲）。
        el = now - self._cone_bias_t
        rel_sec = max(0.3, float(self.sp.cone_bias_release_sec))
        _ramp = min(1.0, el / max(1e-3, float(self.sp.cone_release_ramp_sec)))
        _tgt = -side * float(self.sp.cone_release_target_px)   # 中线另一侧，反打目标
        bias = self._cone_release_from * (1.0 - _ramp) + _tgt * _ramp
        if timeout or (el >= rel_sec and abs(err_now) <= float(self.sp.cone_recenter_done_px)):
            passed = self._cone_was_passed()
            self._finish_avoid(now, count_pass=self._cone_min_dist < 90.0)
            if not passed:
                log.warning("【循迹避障】结束，但锥桶没真到过车头（cy=%.2f d=%.2f），"
                            "本次不算绕过一个", self._cone_max_cy, self._cone_min_dist)
            return self._out(now, 1, self.speed_cruise, note="cone_bias_done")
        return self._out(now, 1, self.speed_slalom, bias=bias, note="cone_bias_release")

    def _cone_open_mode(self) -> bool:
        """是否走"三段式"开环绕锥（2026-11-19 用户定稿）。

        三段式 = 识别确认 -> 固定方向固定小角度绕行 -> 到车头/超时立即回中 + 普通循迹。
        它只有一个控制目标（绕开锥桶），不与"回车道中心"的 PD 抢舵。

        hybrid/bias 两种模式保留但**不要打开**：它们会同时存在两个控制目标
        （绕锥 + 回中心），而锥桶附近的车道估计本来就容易失真，闭环 bias 会把
        错误的车道误差放大——这正是之前反复调参调不稳、最后只能关掉的原因。
        """
        return str(self.sp.cone_steer_mode).lower() == "open"

    def _st_s_curve(self, now, dt, healthy, dets, lane_valid, perce):
        """过红绿灯 2s 后的 S 弯（先左后右）。

        默认 **bias 模式 = 循迹接入**（2026-11-26 16:12 用户要求"不能盲打"）：
        不硬打舵，而是把 PD 的目标点横向平移，PD 全程在线，靠车道线自己把车带过去。
          bias=-A（目标左移） -> bias=+A（目标右移） -> bias=0（回中） -> 回 CRUISE
        好处：车道线在就按真实 err 收敛，丢了也走丢线保护（保持航向+降速），
        不会像开环那样"按时间表硬甩"；横移量由像素决定，与车速/偏航率无关。

        open 模式（s_curve_mode="open"）保留旧行为：fixed_steer 定时打舵，纯开环。
        """
        t = now - self._t_state
        leg = max(0.3, float(self.sp.s_curve_leg_sec))
        mode = str(getattr(self.sp, "s_curve_mode", "bias")).lower()

        # 结束判断放最前，避免第三段与结束边界重叠
        if t >= 4.0 * leg:
            self._s_curve_done = True
            log.info("【S 弯】完成（%.1fs ≈ %.1fm，%s 模式）", t, t * 1.9, mode)
            self._enter(State.CRUISE, now)
            return self._out(now, 1, self.speed_cruise, note="s_curve_done")

        if mode == "open":
            deg = float(self.sp.s_curve_deg)
            c = self.center_deg
            if t < leg:
                return self._out(now, 1, self.speed_cruise, fixed_steer=c + deg, note="s_curve_left")
            if t < 3.0 * leg:
                return self._out(now, 1, self.speed_cruise, fixed_steer=c - deg, note="s_curve_right")
            return self._out(now, 1, self.speed_cruise, fixed_steer=c + deg, note="s_curve_left2")

        # ---- bias 模式：目标点平移，PD 全程在线（不盲打）----
        a = float(self.sp.s_curve_bias_px)
        if t < leg:
            return self._out(now, 1, self.speed_cruise, bias=-a, note="s_curve_left")
        if t < 3.0 * leg:
            return self._out(now, 1, self.speed_cruise, bias=+a, note="s_curve_right")
        return self._out(now, 1, self.speed_cruise, bias=0.0, note="s_curve_recenter")

    def _st_cone_seq(self, now, dt, healthy, dets, lane_valid, perce):
        # 2026-11-29 11:38：第 1 锥动作**进行中**就到点 -> 截断它，立刻交回 CRUISE。
        # CRUISE 里 _seq_force_t 仍是"过去时刻"，下一帧立刻启动第 2 锥。
        # 这样第 2 锥就在第 1 锥动作中间启动（用户明确要求，接受"回正被截断、持续偏向一侧"）。
        if int(getattr(self, "_seq_idx", 0)) == 0:
            _ft0 = float(getattr(self, "_seq_force_t", -1e9))
            if _ft0 > 0.0 and now >= _ft0:
                _el = now - self._t_state
                log.warning("【锥桶】第1锥动作被截断（进行 %.2fs，写死时刻已到），立刻启动第2锥",
                            _el)
                self._finish_avoid(now, count_pass=True)
                self._enter(State.CRUISE, now)
                return self._out(now, 1, self.speed_cruise, bias=0.0,
                                 note="cone_seq_cut_early")
        """简单的"骗 err"避障（2026-11-26 20:38 用户方案）。

        识别到锥桶（默认 1.5m）后不搞建航向/反打/回正，只在循迹的 err 上
        叠加一段横移偏置：
          0 ~ leg      : bias = +A/-A（把目标点拉到一侧，PD 把车带过去）
          leg ~ 2*leg  : bias 反向   （再拉到另一侧）
          2*leg 之后    : 结束，bias=0 交回巡航（PD 自然回中线）

        PD 全程在线，所以"骗"的是目标点不是舵角：横移量由 err 收敛保证，
        车速变了也不会像开环那样甩过头。
        """
        t = now - self._t_state
        leg = float(self.sp.cone_seq_leg_sec)
        # 2026-11-28 13:53：第 2 个锥单独用更长的时长（用户："时间长一点"）。
        if int(getattr(self, "_seq_idx", 0)) >= 1:
            _l2 = float(getattr(self.sp, "cone_seq_leg_sec2", 0.0) or 0.0)
            if _l2 > 0.0:
                leg = _l2
        leg = max(0.1, leg)
        mode = str(getattr(self.sp, "cone_seq_mode", "open")).lower()
        # 方向在触发那一刻由"锥在车道中心哪一侧"决定（见触发处），这里直接用
        _left_first = bool(getattr(self, "_seq_left_first", True))

        if mode == "open":
            # 2026-11-27 10:39 用户要的形态：开环打舵 2°×0.3s，回程反打稍大（2.5°）。
            # fixed_steer 绕过 PD；控制层仍有车道保护（偏移超限回中）和 TurnGuard 兜底。
            c = self.center_deg
            deg = float(self.sp.cone_seq_deg)
            back = float(self.sp.cone_seq_back_deg)
            if t < leg:
                return self._out(now, 1, self.speed_cruise,
                                 fixed_steer=c + (deg if _left_first else -deg),
                                 note="cone_seq_first")
            if t < 2.0 * leg:
                return self._out(now, 1, self.speed_cruise,
                                 fixed_steer=c - (back if _left_first else -back),
                                 note="cone_seq_back")
        else:
            # 2026-11-27 11:30：第 2 个锥偏置单独放大一点点（用户："角度大一点点"）。
            a = float(self.sp.cone_seq_bias_px)
            if int(getattr(self, "_seq_idx", 0)) >= 1:
                _a2 = float(getattr(self.sp, "cone_seq_bias_px2", 0.0) or 0.0)
                if _a2 > 0.0:
                    a = _a2
            # 2026-12-01 15:30 用户："第二锥通过完回正有一点点过了"（往反方向偏）。
            #   第 2 锥单独配反打比例，不动第 1 锥（第 1 锥没抱怨过）。
            ratio = float(getattr(self.sp, "cone_seq_back_ratio", 1.0))
            if int(getattr(self, "_seq_idx", 0)) >= 1:
                _r2 = float(getattr(self.sp, "cone_seq_back_ratio2", 0.0) or 0.0)
                if _r2 > 0.0:
                    ratio = _r2
            ratio = min(1.0, max(0.0, ratio))
            first = -a if _left_first else a
            # 2026-12-05 15:37：第 1 锥"触发后延迟 N 秒再打方向"（用户现场要求）。
            #   延迟段 bias=0（直行），之后去程/回程的计时整体后移 _delay。
            _delay = 0.0
            if int(getattr(self, "_seq_idx", 0)) == 0:
                _delay = float(getattr(self.sp, "cone_seq_start_delay_sec", 0.0) or 0.0)
            if _delay > 0.0 and t < _delay:
                return self._out(now, 1, self.speed_cruise, bias=0.0,
                                 note="cone_seq_delay")
            _t2 = t - _delay
            if _t2 < leg:
                # 2026-12-05：第 1 锥去程可选"固定舵角直接给舵机"（绕过 PD）。
                _direct = 0.0
                if int(getattr(self, "_seq_idx", 0)) == 0:
                    _direct = float(getattr(self.sp, "cone_seq_first_deg", 0.0) or 0.0)
                if _direct > 0.0:
                    _c = self.center_deg
                    return self._out(now, 1, self.speed_cruise,
                                     fixed_steer=_c + (_direct if _left_first else -_direct),
                                     note="cone_seq_direct")
                return self._out(now, 1, self.speed_cruise, bias=first, note="cone_seq_first")
            if _t2 < 2.0 * leg:
                # 2026-12-01 16:06 用户："过完第二个锥桶的回正角度改小、时间晚一点，慢慢回正"。
                #   第 2 锥（_seq_idx>=1）用**线性渐变**：回正段内 bias 从 +a 平滑滑到 -a*ratio，
                #   不再一帧跳变（跳变会让车头瞬间反向、甩出去压线）。
                #   第 1 锥保持硬切（它只 0.12s，渐变没有意义，也不去动已经调好的行为）。
                _smooth = (bool(getattr(self.sp, "cone_back_smooth", True))
                           and int(getattr(self, "_seq_idx", 0)) >= 1)
                if _smooth:
                    _frac = min(1.0, max(0.0, (_t2 - leg) / max(1e-6, leg)))
                    return self._out(now, 1, self.speed_cruise,
                                     bias=first * (1.0 - _frac * (1.0 + ratio)),
                                     note="cone_seq_back")
                return self._out(now, 1, self.speed_cruise,
                                 bias=(-first) * ratio, note="cone_seq_back")
        self._finish_avoid(now, count_pass=True)
        self._enter(State.CRUISE, now)
        # 2026-11-29 11:38：写死计时已改到"第1锥**触发**时刻"排定（见 _st_cruise），
        # 这里不再重复设置 —— 否则会把时刻又往后推一次。
        log.info("【锥桶】简单序列完成（%.2fs），通过数 %d/%d",
                 t, self._cone_passes, int(self.sp.cone_done_after))
        return self._out(now, 1, self.speed_cruise, bias=0.0, note="cone_seq_done")

    def _st_cone_slalom(self, now, dt, healthy, dets, lane_valid, perce):
        """避障执行段。

        cone_steer_mode:
          bias（默认）—— 闭环偏置，巡线 PD 全程在线，只把目标横向平移
          open        —— 固定舵角一段 + 反向回正一段（现场对比用）
        2026-11-17 实车：横移时车道估计会崩（conf 0.12~0.45、err 从 +40 跳回 0），
        闭环在这个窗口里基本在追噪声。open 模式不依赖车道线，但也失去横向反馈，
        所以只做成"限时 + 反向回正"，绝不允许一直打死。
        """
        timeout = (now - self._t_state) > self.sp.cone_avoid_timeout_sec

        # ---- 2026-11-18 15:58 安全优先：宁可撞锥，也不许出跑道 ----
        # 用户明确："优先保证循迹不出跑道，哪怕撞锥桶"。
        # 所以绕锥段每帧都盯**实际偏移**（不是净偏移）：一旦顶到车道安全边界，
        # 立刻放弃这次避障、交回巡线。锥撞了只是 +20s，出跑道/压线可能整场失败。
        _ln0 = getattr(perce, "lane", None)
        if _ln0 is not None and bool(getattr(_ln0, "valid", False)):
            _e0 = float(getattr(_ln0, "error_px", 0.0) or 0.0)
            if abs(_e0) >= float(self.sp.cone_abort_err_px):
                self._cone_edge_cnt += 1
            else:
                self._cone_edge_cnt = 0
            if self._cone_edge_cnt >= max(1, int(self.sp.cone_abort_confirm)):
                self._cone_edge_cnt = 0
                self._finish_avoid(now, count_pass=self._cone_min_dist < 90.0)
                log.warning("【绕锥·安全优先】实际偏移 %+.0fpx 已顶到边界 %.0fpx"
                            "（连续 %d 帧）-> 放弃避障，交回巡线保车道",
                            _e0, float(self.sp.cone_abort_err_px),
                            int(self.sp.cone_abort_confirm))
                return self._out(now, 1, self.speed_cruise, note="cone_abort_edge")

        # ---- 2026-11-18 用户要求：避障时"循迹也接入，防止跑偏" ----
        # cone_steer_mode:
        #   hybrid（默认）—— 循迹 PD 全程在线，把避障量**直接叠加到 err**（平移目标点），
        #                    就是参考 Control_avoid 的 `error2 -= (len1 + offset)`；
        #                    车道不可信时自动退化成下面的 open 相位机（保底）。
        #   open          —— 纯开环固定舵角 + 反打（不依赖车道线，但会跑偏）。
        #   bias          —— 老闭环（固定 55px 偏置 + 距离收偏置）。
        _mode = str(self.sp.cone_steer_mode).lower()
        _lane_now = getattr(perce, "lane", None)
        _lane_valid = bool(_lane_now is not None and getattr(_lane_now, "valid", False))
        _lane_conf = float(getattr(_lane_now, "confidence", 0.0) or 0.0) if _lane_valid else 0.0
        _left = float(getattr(_lane_now, "left_px", -1.0) or -1.0) if _lane_valid else -1.0
        _right = float(getattr(_lane_now, "right_px", -1.0) or -1.0) if _lane_valid else -1.0
        _dual = _left > 0.0 and _right > _left
        _wpx = (_right - _left) if _dual else -1.0
        _bogus_w = bool(_dual and 0.0 < _wpx < float(self.sp.cone_bias_min_width_px))
        _lane_ok = (_lane_valid and not _bogus_w
                    and _lane_conf >= float(self.sp.cone_bias_min_conf))
        # 2026-11-18 14:57 日志抓到的真 bug：一次避障里 hybrid / open 来回切
        #   cone_bias_release -> cone_open -> cone_open_return -> cone_bias_release -> ...
        # 原因：每帧按 conf 重新选模式，锥桶段 conf 会在 0.10/0.95 之间跳，
        # 两套相位机（_cone_bias_ph / _open_ph）各走各的，舵角一顿乱打。
        # 现在：**模式在一次避障内锁定**，只允许单向下调（连续 N 帧不可信才降级）。
        if _mode == "hybrid":
            if self._cone_mode_locked is None:
                self._cone_mode_locked = bool(_lane_ok)
                if not self._cone_mode_locked:
                    log.info("【循迹避障】起始车道不可信(conf=%.2f 宽=%.0f) -> 本次用开环",
                             _lane_conf, _wpx)
            elif self._cone_mode_locked:
                if _lane_ok:
                    self._cone_bad_lane = 0
                else:
                    self._cone_bad_lane += 1
                    if self._cone_bad_lane >= int(self.sp.cone_mode_drop_frames):
                        self._cone_mode_locked = False
                        # 2026-11-18 15:15 现场：如果已经在**回中段(release)**，就别再切开环反打了。
                        # 那一段本来就在往反方向拉，再叠一次固定 9° 反打 = 左右各打一遍，
                        # 车从 +25 一路冲到 -71（横向过冲 22cm）。直接收尾交给巡线。
                        if self._cone_bias_ph == "release":
                            log.warning("【循迹避障】回中段车道不可信 -> 直接收尾"
                                        "（不再叠加开环反打）")
                            self._finish_avoid(now, count_pass=self._cone_min_dist < 90.0)
                            return self._out(now, 1, self.speed_cruise,
                                             note="cone_bias_done")
                        # ⚠ 降级时的相位衔接：
                        #   · 还在建航向段、且没建够 -> **接着把航向建完**（不重启计时，
                        #     因为 open 相位机的 build 用的是 now-_t_state，绝对时间连续），
                        #   · 已建够 / 已经在回中 -> 直接反打回正。
                        # 2026-11-18 15:06 那次是"重启 build"打了两遍（冲到 -76px），
                        # 15:22 这次是"一刀切 return"，建航向只跑了 0.9s 就反打，
                        # 车根本没挪开（err 一直 -21）。两种都不对。
                        _el_avoid = now - self._t_state
                        if (self._cone_bias_ph == "approach"
                                and _el_avoid < float(self.sp.cone_open_extend_sec)):
                            self._open_ph = "build"
                            self._open_ph_t = now
                        else:
                            self._open_ph = "return"
                            self._open_ph_t = now
                        self._open_build_el = max(float(self.sp.cone_open_sec), _el_avoid)
                        log.warning("【循迹避障】连续 %d 帧车道不可信(conf=%.2f 宽=%.0f) -> "
                                    "降级开环并**直接反打回正**（不再重新建航向）",
                                    self._cone_bad_lane, _lane_conf, _wpx)
            if self._cone_mode_locked:
                return self._cone_bias_follow(now, dt, dets, perce)

        if _mode in ("open", "hybrid"):
            # bias>0 = 目标在右 = 要往右打舵 = 角度小于 center_deg（>111 是左打）
            sign = 1.0 if self._cone_avoid_bias >= 0.0 else -1.0
            cone = self._nearest_cone(dets, perce)
            d_now = self._cone_dist_cal(cone)
            cy_now = float(getattr(cone, "cy", 0.0) or 0.0) if cone is not None else -1.0
            if 0 < d_now < self._cone_min_dist:
                self._cone_min_dist = d_now
            if cy_now > self._cone_max_cy:
                self._cone_max_cy = cy_now

            # 2026-11-17 现场：原来是"打舵 0.9s + 直接反打 0.9s"，结果航向刚建起来
            # 就被反打抵消，车实际只横移了 ~15cm —— 看着"回来不利索"、第二个锥撞上。
            # 正确的开环横移是**三段**：打舵建航向 -> 保持（直行舵，让车斜着平移）
            # -> 反打回正。保持段才是真正产生横移的那一段。
            # 遇到"下一个锥"（出现在正在避让的那一侧、且上一个确实已经靠近过）：
            # 立刻收尾，交给巡航重新触发。否则会带着旧方向继续横移，直接撞上去。
            # 2026-11-18 修：原来判据是 `_cone_min_dist <= cone_exit_m(1.2m)`。
            # _cone_min_dist 是**历史最小值**，距离模型本来就会抖（1.25→1.19 一帧就够），
            # 于是"第 1 个锥还在 1.25m 外"被判成"已绕完"，1.1s 就收尾 -> 没绕过去直接撞上
            # （13:46 run：16.38 锥 cy=0.43 d=1.25m，17.03 就提前收尾，19.38 撞）。
            # 现在要求**当前帧**同时满足：距离近(<=cone_exit_m_close) + 锥已到车头(cy)。
            # 2026-11-18 再收紧：cone_exit_m 仍参与"是否真靠近过"的历史判定，
            # 这里的即时判据用 cone_exit_m_close(0.6m)，防止 1.2m 外就误判收尾。
            if (cone is not None
                    and 0.0 < d_now <= float(self.sp.cone_exit_m_close)
                    and cy_now >= float(self.sp.cone_exit_cy)):
                lane_c2 = self._lane_center_norm(perce)
                if lane_c2 is not None:
                    off2 = (float(cone.cx) - lane_c2) * self._proc_w
                    if (off2 * self._cone_avoid_bias > 0.0
                            and abs(off2) >= self.sp.cone_vision_override_px
                            and (now - self._t_state) >= float(self.sp.cone_min_avoid_sec)):
                        self._finish_avoid(now, count_pass=True)
                        log.info("开环绕锥提前收尾（第 2 个锥已在避让侧 %+.0fpx，cy=%.2f，d=%.2fm）",
                                 off2, cy_now, d_now)
                        return self._out(now, 1, self.speed_slalom, note="cone_open_next")

            # ================= 2026-11-18 位置闭环（用户："不像避障"）=================
            # 旧版是纯时序：0.6s 建航向 + 0.5s 保持 + 0.6s 反打，到点收工，跟锥桶和
            # 车在哪毫无关系。13:55 run 实测：全程只横移 21px(14cm)，收尾那一刻锥桶
            # 还在正前方 1.20m(cy=0.43)——看起来就是"扭一下方向盘再回正"。
            # 现在：建航向段**一直打舵**，直到车真的横移到 cone_avoid_px-8(≈47px/30cm)，
            # 或者锥桶已经到车头；到位才保持+反打。没到位就继续打（最长 cone_open_extend_sec），
            # 反打时长按实际建航向时长等比放大，保证把航向真正抵消回 0°。
            lane_now = getattr(perce, "lane", None)
            lane_ok_now = bool(lane_now is not None and getattr(lane_now, "valid", False))
            _err_now = float(getattr(lane_now, "error_px", 0.0) or 0.0) if lane_ok_now else 0.0
            _sd = 1.0 if self._cone_avoid_bias > 0.0 else -1.0
            _avoid_px = float(self._cone_avoid_dyn or self.sp.cone_avoid_px)
            _reach = max(12.0, (_avoid_px - 8.0)
                         * float(self.sp.cone_open_reach_ratio))
            # err 投影到避让侧：往左避(sd=-1) 要求 err<=-23.5（约 15cm）；
            # 往右避(sd=+1) 要求 err>=+23.5。符号与触发判侧、_already_side 完全一致。
            # 只走"目标的一半"就收：反打段车头还没回正，车会继续朝同侧平移，
            # 两段加起来才到 cone_avoid_px-8(47px/30cm) 的落点（虚拟车推演验证）。
            # ⚠ 2026-11-18 14:09 现场：锥桶段车道中心会跳（hw 68~101），单帧 err 撞到
            # 23.5 就反打 -> 建航向只跑了 0.45s，车根本没挪开。必须连续 N 帧才算达标。
            _reach_raw = bool(lane_ok_now and (_err_now * _sd) >= _reach)
            self._reach_cnt = (self._reach_cnt + 1) if _reach_raw else 0
            reached = (self._reach_cnt >= max(1, int(self.sp.cone_reach_confirm_frames))
                       # 已经超过完整落点(55px)就不用等确认帧：这是"车本来就在这一侧"
                       or bool(lane_ok_now and (_err_now * _sd) >= _avoid_px))
            # 锥桶已到车头：距离到 0.4m，或"距离<=0.6m 且画面高度到 0.55"（双条件防框抖动）
            at_head = ((0.0 < d_now <= float(self.sp.cone_open_pass_m))
                       or (0.0 < d_now <= float(self.sp.cone_exit_m_close)
                           and cy_now >= float(self.sp.cone_exit_cy)))

            # "车已在避让侧"：2026-11-18 加前提——**上一个锥必须真的绕过去了**。
            # 13:55 run 第 2 个锥就是被这条误伤的：第 1 个锥其实还在 1.2m 外
            # （cy 最大 0.46），车因为避让残留偏到 -40px，就被判"已经在避让侧"，
            # 一帧舵都没打就结束了。
            _side_thr = min(_avoid_px - 8.0, 35.0)
            _already_side = (bool(self._last_cone_passed)
                             and self._cone_passes >= 1
                             and (_err_now * _sd) >= _side_thr)
            if _already_side and self._open_ph == "build":
                # 已经在避让侧、而且上一个锥确实绕过去了 -> 不再建航向，直接反打回正。
                # ⚠ 这里绝不能进 "hold"（直行舵保持航向）：车头还朝外，保持段只会继续横移。
                self._open_ph = "return"
                self._open_ph_t = now
                self._open_build_el = 0.1      # 没建航向 -> 反打也只需极短一下
                if (now - self._side_warn_t) > 0.8:
                    self._side_warn_t = now
                    log.warning("【绕锥】车已在避让侧（err=%+.0fpx ≥ %.0fpx）且上一个锥已确认绕过，"
                                "跳过建航向，直接反打回正", _err_now, _side_thr)

            t = now - self._t_state
            ph = self._open_ph
            # 段间切换：build -> (hold) -> return -> recenter
            if ph == "build":
                if reached or at_head:
                    # 横移已走到目标的一半（或锥已到车头）就立刻反打。
                    # 千万不要在这里"保持航向"——车头还偏着，保持段只会继续横移，
                    # 虚拟车推演里就是这样冲到 -0.85m（出界）。
                    self._open_build_el = max(0.05, t)
                    ph, self._open_ph_t = "return", now
                elif t >= float(self.sp.cone_open_extend_sec):
                    # 没到位也没看到锥：先短保持补一点横移，再反打
                    self._open_build_el = max(0.05, t)
                    ph, self._open_ph_t = "hold", now
                    log.info("【绕锥】建航向延到 %.2fs 上限（err=%+.0fpx 未到 %.0fpx），短暂保持后反打",
                             t, _err_now, _reach)
            if ph == "hold" and (at_head or reached          # 保持段里达标了也要立刻反打
                                 or (now - self._open_ph_t) >= float(self.sp.cone_open_hold_sec)):
                ph, self._open_ph_t = "return", now
            # 反打时长 = 建航向时长 × (建航向舵角/反打舵角)，让航向积分抵消、车头回 0°。
            # ⚠ 2026-11-18 15:49 用户："第一个锥桶拐弯角度有点大"。
            #   15:38 run 的真相：锥贴到 0.3m 才触发，build 只跑了 **1 帧(0.05s)**，
            #   航向≈1°；但这里有 0.3s 的硬下限，反打照样打满 9°×0.3s ≈ **-9.5° 航向**。
            #   1° 去换 9.5°，车头当然猛甩一下 —— 这就是"拐得大"。
            #   所以：build 几乎没打舵（<0.12s）时直接进闭环回正，不再开环反打；
            #   其余情况下限从 0.3s 收到 0.15s（够舵机从中位走到一侧，又不至于甩过头）。
            _ideal_ret = (self._open_build_el
                          * float(self.sp.cone_open_deg)
                          / max(1e-3, float(self.sp.cone_open_return_deg)))
            if self._open_build_el < 0.12:
                _ret_need = 0.0        # 没建航向 = 没攒下航向，不需要反打
            else:
                _ret_need = min(2.0, max(0.15, _ideal_ret))
            if ph == "return" and (now - self._open_ph_t) >= _ret_need:
                ph, self._open_ph_t = "recenter", now
            # 硬上限：整个动作超时就立刻反打，不能卡在横移段
            if ph in ("build", "hold") and t >= float(self.sp.cone_open_max_sec):
                log.warning("【绕锥】open 动作超时 %.1fs（err=%+.0fpx），强制反打收尾",
                            t, _err_now)
                ph, self._open_ph_t = "return", now
            self._open_ph = ph

            if ph == "build":
                return self._out(now, 1, self.speed_slalom,
                                 fixed_steer=self.center_deg - sign * self.sp.cone_open_deg,
                                 note="cone_open")
            if ph == "hold":
                # 直行舵 = 保持当前航向，让车斜着平移过去（这一段才是横移的主体）
                return self._out(now, 1, self.speed_slalom,
                                 fixed_steer=self.center_deg, note="cone_open_hold")
            if ph == "return":
                return self._out(now, 1, self.speed_slalom,
                                 fixed_steer=self.center_deg + sign * self.sp.cone_open_return_deg,
                                 note="cone_open_return")
            # 收尾闭环回正：开环只能把"车头"拉正，车身还在避让侧偏着。
            # 2026-11-18 12:20 现场：recenter 用 25px 反向偏置 + 0.6s，
            # 但那时车道估计已崩（conf 0.33），PD 追噪声把车一路推到
            # 【横向过冲】-90px（出界 40cm）。所以：
            #   1) 车道不可信时**跳过 recenter**，直接交回正常巡线；
            #   2) 偏置量从 25 降到 12（只在 conf 高时做小幅修正）。
            _conf = float(getattr(lane_now, "confidence", 0.0) or 0.0)
            if _conf < float(self.sp.cone_recenter_min_conf):
                seen0 = self._cone_min_dist < 90.0
                self._finish_avoid(now, count_pass=seen0)
                if not seen0:
                    log.warning("开环绕锥结束，但全程没再看到锥桶，本次不计入通过数")
                return self._out(now, 1, self.speed_cruise, note="cone_open_done_lowconf")
            # 2026-11-18：回正改成**按实际偏移比例给反向偏置**（原来固定 12px、0.6s）。
            # 14:09 run：绕过第 1 个锥后 err 已经 -65px（42cm），12px 的反向偏置
            # 相当于让车继续偏着走，用户看到的就是"回正慢、车一直在左边"。
            # 现在 bias = 反方向 × |err|×gain（8~45px 限幅），|err|<=10px 或超时即结束，
            # 直接用车自己的闭环把车拉回中线，比等 CRUISE 的 PD 慢慢纠快得多。
            rec_el = now - self._open_ph_t
            _target = None
            if lane_ok_now and abs(_err_now) > float(self.sp.cone_recenter_done_px):
                # bias 的语义是"目标落点"（PD 会收敛到 err == bias），不是推力。
                # 所以回正是把目标设在"当前 err 与 0 之间"：同号、幅值减掉一部分。
                #   err=-70，gain 0.55 -> 收回 38.5px -> 目标 -31.5（再交给巡线继续收）
                _delta = _err_now * float(self.sp.cone_recenter_gain)
                _dmax = float(self.sp.cone_recenter_max_px)
                _dmin = float(self.sp.cone_recenter_min_px)
                _delta = math.copysign(min(_dmax, max(_dmin, abs(_delta))), _err_now)
                _target = _err_now - _delta
            if rec_el < float(self.sp.cone_open_recenter_sec) and _target is not None:
                return self._out(now, 1, self.speed_slalom,
                                 bias=_target, note="cone_open_recenter")
            seen = self._cone_min_dist < 90.0      # 避障期间至少看到过一次
            self._finish_avoid(now, count_pass=seen)
            if not seen:
                log.warning("开环绕锥结束，但全程没再看到锥桶，本次不计入通过数")
            return self._out(now, 1, self.speed_cruise, note="cone_open_done")

        tape = dets.get("park_tape")
        cones_done = self._cone_passes >= self.sp.cone_done_after
        # 2026-11-15：提前跳 PARK_APPROACH 也过 45s 门控；未满 45s 继续做避障/巡航。
        if (tape is not None and tape.cy > 0.78 and cones_done
                and self._park_gate_open(now)):
            self._finish_avoid(now, count_pass=False)
            self._enter(State.PARK_APPROACH, now)
            return self._out(now, 1, self.speed_creep, note="park_approach")

        cone = self._nearest_cone(dets, perce)
        # 用标定距离（框高换算），不用 Detection.distance_m（现场模型是错的）
        dist = self._cone_dist_cal(cone)
        cy = float(getattr(cone, "cy", 0.0) or 0.0) if cone is not None else 0.0
        if 0 < dist < self._cone_min_dist:
            self._cone_min_dist = dist
        if cy > self._cone_max_cy:
            self._cone_max_cy = cy

        # 锥桶贴底/出画 = 已经绕过；但必须真的靠近过 cone_exit_m 且确认它已到画面底部。
        gone_raw = ((0 < dist <= 0.35) or (cone is not None and cy > 0.95) or
                    (cone is None and self._cone_max_cy >= self.sp.cone_gone_cy))
        # 至少横移 cone_min_avoid_sec，避免"刚触发就因漏检退出"
        # 2026-11-17：16:57 run 避障只跑了 1.1s 就退出（锥桶还在 1.3m 前），
        # 因为"锥桶侧向出画"被当成"已绕过"。加最短保持时间，覆盖 1.5m 接近+通过。
        held = (now - self._t_state) >= self.sp.cone_hold_sec
        gone = gone_raw and held and (now - self._t_state) >= self.sp.cone_min_avoid_sec
        close_enough = self._cone_min_dist <= self.sp.cone_exit_m
        if gone and close_enough:
            self._cone_release_cnt += 1
        else:
            self._cone_release_cnt = 0

        # 靠近锥桶后逐步收偏置，避免过去了还在横移导致回打过冲。
        # 提前算：pass 分支的回正起点要用这个"实际输出过"的偏置，
        # 否则会从满值 55 开始回正，与最后一帧的输出不连续。
        bias = self._cone_avoid_bias
        if 0 < dist < self.sp.cone_release_m:
            bias *= max(0.35, dist / max(1e-6, self.sp.cone_release_m))

        # 2026-11-17 关键修复：绕完第 1 个锥后，_nearest_cone 会立刻锁上第 2 个锥，
        # 于是同一个 CONE_SLALOM 一直用原来的 bias 往第 2 个锥上撞
        # （离线仿真复现：第 1 个锥 1.3s 就过了，状态却持续到 4.6s，方向仍是 -55；
        #   两锥间距只有 3m，等于整个第 2 锥都在"朝天打舵"里跑过去）。
        # 判据：当前这个锥落在"避让方向的反侧"且偏移足够大 => 它已经是下一个锥了。
        #   旧锥真的靠近过（_cone_min_dist <= cone_exit_m）才算通过一次。
        if cone is not None and self._cone_avoid_bias != 0.0:
            lane_c2 = self._lane_center_norm(perce)
            if lane_c2 is not None:
                off2 = (float(cone.cx) - lane_c2) * self._proc_w
                # 注意符号：避让方向与"正在绕的那个锥"必然在反侧
                # （bias<0 往左避，则锥在右、off>0，乘积<0 是正常的）。
                # 真正出现"下一个锥"是它出现在**正在避让的那一侧**，乘积>0。
                if (off2 * self._cone_avoid_bias > 0.0
                        and abs(off2) >= self.sp.cone_vision_override_px
                        and (now - self._t_state) >= float(self.sp.cone_min_avoid_sec)
                        and self._cone_min_dist <= self.sp.cone_exit_m):
                    passed = self._cone_min_dist <= self.sp.cone_exit_m
                    self._cone_recover_from = 0.0 if self._cone_open_mode() else bias
                    self._finish_avoid(now, count_pass=passed)
                    if self._cone_open_mode():
                        # open：开环已经反打过，直接回巡航，不再叠 bias 渐进
                        self._enter(State.CRUISE, now)
                        log.info("绕锥完成（已过 %s；下一个锥偏 %+.0fpx）-> 直接回巡航",
                                 "是" if passed else "否", off2)
                        return self._out(now, 1, self.speed_cruise, note="cone_next_done")
                    self._enter(State.CONE_RECOVER, now)
                    log.info("绕锥完成（已过 %s；画面里是下一个锥，偏 %+.0fpx）转回正",
                             "是" if passed else "否", off2)
                    return self._out(now, 1, self.speed_slalom,
                                     bias=self._cone_recover_from, note="cone_next")

        if self._cone_release_cnt >= 3 or timeout:
            note = "cone_passed" if not timeout else "cone_avoid_timeout"
            # 渐变回正：记下退出瞬间的偏置，进 CONE_RECOVER 线性收到 0。
            # 绝不直接把 bias 拍回 0 —— 那等于"看不见线还猛打回中位"，
            # 正是回正时斜着冲出跑道的成因。
            self._finish_avoid(now, count_pass=close_enough)
            if self._cone_open_mode():
                # 三段式第三段：到车头/超时 -> 立即回中 + 回普通循迹。
                # 开环峰值机的 return/recenter 已经把舵反打回中位，这里不再输出
                # 任何 bias；PD 误差历史由 control.loop 在切出 CONE 状态时清掉。
                self._cone_recover_from = 0.0
                self._enter(State.CRUISE, now)
                return self._out(now, 1, self.speed_cruise, note=note + "_to_cruise")
            self._cone_recover_from = bias
            self._enter(State.CONE_RECOVER, now)
            return self._out(now, 1, self.speed_slalom,
                             bias=self._cone_recover_from, note="cone_recover")

        # 丢线安全（2026-11-16）：避障期间车被顶向边界时，近处那条线会出画，
        # 视觉进入单线/丢线。这时继续朝外保持舵角 = "抓不住线斜着冲出跑道"。
        # 丢线超过 cone_lane_lost_abort_sec 立即回正 + 降速，等线回来再谈横移。
        if lane_valid:
            self._avoid_lost_sec = 0.0
            self._avoid_lost_warned = False
        else:
            self._avoid_lost_sec += dt
        if self._avoid_lost_sec > self.sp.cone_lane_lost_abort_sec:
            if not self._avoid_lost_warned:
                self._avoid_lost_warned = True
                log.warning("【绕锥】看不清线 %.2fs，回正降速（防斜冲出跑道）",
                            self._avoid_lost_sec)
            return self._out(now, 1, self.speed_creep,
                             fixed_steer=self.center_deg, note="cone_lane_lost")

        if self._cone_open_mode():
            # 兜底：open 模式下这里也绝不能吐 bias（相位机没覆盖到的边界帧）
            _sg1 = 1.0 if self._cone_avoid_bias >= 0.0 else -1.0
            return self._out(now, 1, self.speed_slalom,
                             fixed_steer=self.center_deg - _sg1 * self.sp.cone_open_deg,
                             note="cone_open_guard")
        return self._out(now, 1, self.speed_slalom, bias=bias, note="cone_avoid")

    def _st_cone_recover(self, now, dt, healthy, dets, lane_valid, perce):
        """绕锥后的渐进回正：bias 从退出值线性收到 0，速度逐步回巡航。

        决策层方向写死、触发/退出闭环；这一段本身也是闭环——每帧按时间
        比例缩小目标横向落点，PD 始终在线追线，不会"盲打回中位"。
        """
        # 2026-11-16 回正保护：看不到线时不能让 bias 靠时间自己收完、速度自己
        # 升回巡航——那一帧控制层只会保持上一帧舵角，等于盲开。冻结回正进度
        # + 回中 + creep，等线回来再从原进度继续收。这样回正阶段也不会斜冲出道。
        if not lane_valid:
            self._t_state += dt   # 冻结 elapsed：本函数计时就是 now - _t_state
            if not self._avoid_lost_warned:
                self._avoid_lost_warned = True
                log.warning("【回正】看不清线，冻结回正进度并回正降速（防斜冲出跑道）")
            return self._out(now, 1, self.speed_creep,
                             fixed_steer=self.center_deg, note="cone_recover_lane_lost")
        self._avoid_lost_warned = False

        elapsed = now - self._t_state
        dur = max(1e-3, float(self.sp.cone_recover_sec))
        frac = max(0.0, 1.0 - elapsed / dur)
        if frac <= 0.0:
            self._cone_recover_from = 0.0
            self._enter(State.CRUISE, now)
            return self._out(now, 1, self.speed_cruise, note="cone_recover_done")
        # 速度随回正进度从 slalom 线性回 cruise（两锥间距 3m，中间本就该恢复巡航）
        speed = (self.speed_cruise
                 + (self.speed_slalom - self.speed_cruise) * frac)
        # 2026-11-17 "回正要猛"：终点不收到 0，而是收到一个**反方向的小偏置**，
        # 让 PD 主动反打一下把车头拉回来。原来线性收到 0 时，0.8s 里 bias 还有一半，
        # 车是斜着往下一个锥开的；现在 0.45s 收完并略微过冲。
        base = self._cone_recover_from
        over = 0.0
        if abs(base) > 1e-6:
            over = -math.copysign(abs(self.sp.cone_recover_overshoot_px), base)
        return self._out(now, 1, speed,
                         bias=base * frac + over * (1.0 - frac), note="cone_recover")

    def _cone_dist_cal(self, cone) -> float:
        """按框高换算的真实距离（米）：d = cone_h_cal_m_px / h_px。

        2026-11-18 统一标尺：1m 处框高 24px（d=24/h_px）。**不要用 Detection.distance_m**——
        那套 cy→m 模型在现场是错的（1m 的锥桶被报成 0.33m），用它做
        cone_release_m 会让偏置一触发就被缩到 55%。
        """
        if cone is None:
            return -1.0
        h_px = float(getattr(cone, "h", 0.0) or 0.0) * 240.0
        if h_px < 1.0:
            return float(getattr(cone, "distance_m", -1.0) or -1.0)
        return float(self.sp.cone_h_cal_m_px) / h_px

    def _barrier_side_now(self, barrier, now: float, perce=None) -> Optional[str]:
        """挡板在画面里的左右侧，并保留 park_barrier_mem_sec 的记忆。

        判侧基准是**车道中心**（不是画面中心）：车没走正时，挡板相对画面和
        相对车道会得出相反结论。只看 cx 不看距离——距离远时
        _park_decide 的尺度换算不敢用，但"在哪一边"依然可信。
        """
        if barrier is not None:
            # 2026-11-28 15:21 现场反例：挡板挪到**右**格后，车还是停右格。
            #   日志：挡 cx=0.577 / 车道中=0.600 -> 判"挡板在左" -> 往右横移（错）。
            #   原因是用**车道中心**当基准，而接近段车本身带着 34px 预偏置，
            #   车一往右走，车道中心同步右移，挡板就"被左移"了。
            #   改回**画面中心 0.5**：车头正对停车格入口时画面中心≈中线胶带，
            #   两侧都能对上（挡板在左 cx 0.35~0.43 -> 往右；在右 cx 0.58 -> 往左）。
            # 2026-11-28 15:50 现场标定（XWF 相机）：
            #   挡板在**左**格 -> cx 0.475（3.94m）；挡板在**右**格 -> cx 0.514（3.73m）；
            #   车距挡板 5m 时两边都压到 0.500 附近（透视压缩）。中位在 0.49 左右，
            #   所以参考系用 park_barrier_ref_cx(默认 0.49)，不是 0.5 —— XWF 装在
            #   H65 旁边，光轴本来就不在车轴正上方。
            mid = float(getattr(self.sp, "park_barrier_ref_cx", 0.461))
            cx = float(getattr(barrier, "cx", 0.5) or 0.5)
            # 2026-11-28 15:48：0.05 -> 0.02。挡板在右格、车在 4~5m 外时，
            # 透视压缩下 cx 只偏到 0.52~0.53（0.02~0.03），0.05 死区会判成"居中"
            # 直接不记录 -> 超时走 park_fallback_dir=RIGHT -> 车永远往右（现场反例）。
            if abs(cx - mid) > 0.02:
                self._barrier_side = "LEFT" if cx < mid else "RIGHT"
                self._t_barrier_last = now
                return self._barrier_side
        if self._barrier_side and (now - self._t_barrier_last) <= self.sp.park_barrier_mem_sec:
            return self._barrier_side
        return None

    def _park_fallback(self, now: float):
        """视觉选位拿不到结论时的兜底：已知挡板侧 -> park_change_dir -> 都没有。

        返回值与 _park_decide 同语义：给出的是**车该往哪边移**。
        挡板在左 -> 往右格；挡板在右 -> 往左格。
        """
        memo = self._barrier_side
        if memo is not None and (now - self._t_barrier_last) > self.sp.park_barrier_mem_sec:
            memo = None
        if memo in ("LEFT", "RIGHT"):
            return ("LEFT" if memo == "RIGHT" else "RIGHT"), "MEMO"
        force = str(self.sp.park_change_dir).upper()
        if force in ("LEFT", "RIGHT"):
            return force, "FORCE"
        return None, "UNKNOWN"

    def _park_metrics(self, dets, perce=None):
        """挡板选位的可观测量（决策与日志共用同一份，避免"日志和判决口径不一致"）。

        lat 的尺度换算不依赖距离标定：挡板实际宽 40cm（细则），检测框宽 w，
            横向偏移(m) = |cx - 中线| * park_barrier_w_m / w
        usable=False 表示距离无效/太远，不能参与判决（但 cx 仍可写进日志）。
        """
        b = dets.get("barrier")
        if b is None:
            return None
        d = float(getattr(b, "distance_m", -1.0) or -1.0)
        # 中线参考：巡线有效时用车头相对车道的中心，否则退回画面中心。
        # 2026-11-17：统一走 _lane_center_norm（兼容 center_px=-1，按 error_px 反推，
        # 也不再硬编码除 320）。
        # 2026-11-28 15:50：与 _barrier_side_now 同口径（XWF 光轴 0.49）
        mid = float(getattr(self.sp, "park_barrier_ref_cx", 0.461))
        bw = max(float(getattr(b, "w", 0.0) or 0.0), 1e-3)
        lat = abs(float(b.cx) - mid) * self.sp.park_barrier_w_m / bw
        return {
            "cx": float(b.cx), "w": bw, "d": d, "mid": float(mid), "lat": float(lat),
            # 2026-11-28 14:29：真挡板离中线最多 ~28cm；反推出 1.5m 的一定是别的东西
            # （现场 cx=0.944 / w=0.113 -> lat=1.55m，却参与了 LEFT 判决）。
            "usable": bool(0.0 < d <= self.sp.park_decide_max_m
                           and 0.12 <= float(b.cx) <= 0.88
                           and bw <= float(getattr(self.sp, "park_entry_max_w", 0.60))
                           and lat <= float(getattr(self.sp, "park_lat_max_m", 0.75))),
        }

    def _park_decide(self, dets, perce=None):
        """按挡板相对停车区中线的横向偏移，决定往哪一格横移。"""
        m = self._park_metrics(dets, perce)
        if m is None or not m["usable"]:
            return None, "UNKNOWN"

        b_cx, mid = m["cx"], m["mid"]
        # 2026-11-28 15:48：居中死区从 lat(米) 改成 **cx 像素口径**。
        #   lat = |cx-mid|*0.40/框宽，框宽在 4m 外只有 0.05~0.07，算出来忽大忽小：
        #   同一次 run 里 cx 0.475/框 0.062 -> lat 0.16（判 SIDE），
        #   cx 0.514/框 0.066 -> lat 0.09（判 CENTER，不决策）—— 于是左右两边行为不一致。
        _cx_eps = float(getattr(self.sp, "park_cx_deadband", 0.02))
        if abs(b_cx - mid) < _cx_eps:
            force = str(self.sp.park_change_dir).upper()
            if force in ("LEFT", "RIGHT"):
                return force, "CENTER_FALLBACK"
            return None, "CENTER"
        # bias>0 -> 向右移：挡板在左，车就往右格偏
        return ("LEFT" if b_cx > mid else "RIGHT"), "SIDE"

    def _park_collect(self, dets, dt, perce=None, now=0.0) -> None:
        """多帧累积选位结论，防单帧挡板误检。

        2026-11-17：每帧先刷新挡板左右记忆，再出结论；
        _park_decide 拿不到（太远/挡板贴中线）时用记忆兜底，避免整段没结论。
        """
        # 2026-12-01 16:01 用户："发车的时候我给你停车的方向参考，--p1 停左边、--p2 停右边"。
        #   强制方向优先于一切视觉判侧（挡板 cx 标定一飘就判反，现场没法用）。
        _force_side = str(getattr(self.sp, "park_force_side", "") or "").upper()
        if _force_side in ("LEFT", "RIGHT"):
            self._park_decision_side = _force_side
            self._park_decision_tag = "FORCE"
            self._park_decision_key = _force_side
            # 直接当成"已确认很多帧"，跳过 park_select_confirm_sec 的等待
            self._park_decision_cnt = 99
            self._park_decision_t = 99.0
            return
        if now:
            self._barrier_side_now(dets.get("barrier"), now, perce)
        direction, tag = self._park_decide(dets, perce)
        if direction is None:
            direction, tag = self._park_fallback(now)
        if direction is None:
            return
        if direction == self._park_decision_key:
            self._park_decision_cnt += 1
            self._park_decision_t += dt
        else:
            self._park_decision_key = direction
            self._park_decision_cnt = 1
            self._park_decision_t = dt
        self._park_decision_side = direction
        self._park_decision_tag = tag

    def _park_tape_near(self, dets, near_m: Optional[float] = None,
                        cy_near: Optional[float] = None) -> bool:
        """胶带是否已经"到位"。

        ⚠ 2026-11-28 15:05 实测否掉"按米判"：`distance_from_bbox` 用的是胶带框
        **底边**，车一近底边就出画被裁到 1.0，距离表饱和在 **0.64m**（run.log 里
        cy=0.74/0.83/0.95 的样本全报 0.64）。所以以米为判据永远"已到位"，
        14:58 那版等于没改。现在恢复 cy 为主、距离补充：
          · 远处（cy 0.5~0.7，对应 1.0~2.5m）距离可信，d<=lim 可以放行；
          · 近处（cy>0.72）d 恒为 0.64，只能靠 cy 判，且 cy 在这个区间
            0.01 只等于 3cm（标定 d≈0.26/(cy-0.43)）。
        停不准的真正解法是**时间预算** park_stop_from_align_sec（见 PARK_CREEP）。
        """
        tape = dets.get("park_tape")
        if tape is None:
            return False
        # 横向位置再挡一层：停车线在车正前方，贴边的一定不是它。
        if not (0.18 <= float(getattr(tape, "cx", 0.5)) <= 0.82):
            return False
        d = float(getattr(tape, "distance_m", -1.0) or -1.0)
        # near_m 不给就用 park_tape_near_m；选位段传 park_select_tape_m(2m)
        lim = float(self.sp.park_tape_near_m if near_m is None else near_m)
        if cy_near is None:
            cy_near = float(getattr(self.sp, "park_tape_cy_near", 0.65))
        return bool(float(getattr(tape, "cy", 0.0) or 0.0) > cy_near or (0 < d <= lim))

    def _park_freeze(self, dt: float, lane_valid: bool) -> bool:
        """泊车段丢线保护：返回 True 表示本帧应冻结进度计时。

        横移和蠕行全靠巡线闭环落地，看不清线时 bias 是空命令（控制层只会
        保持上一帧舵角），计时却照走 —— 等于"盲开进格"。所以丢线帧冻结。
        但停车区本身可能没有车道线，冻结总时长必须有上限，否则车卡死在
        横移段（赛道内静止 >20s 直接判失败）。
        """
        if lane_valid:
            return False
        if self._park_freeze_tot >= self.sp.park_lane_lost_max_sec:
            return False
        self._park_freeze_tot += dt
        return True

    def _trace(self, now, out, dets, perce) -> None:
        """5Hz 关键段轨迹日志：不存图也能复盘"为什么这么判"。

        只覆盖锥桶段和泊车段——这两段的决策变量（bias / 锥桶横向偏移 / 挡板
        推算偏移 / 丢线 / 冻结）在 1Hz 汇总行里全看不到，而它们正是出问题的
        地方。巡航段有 main.py 的 1Hz 行，不重复刷屏。
        用 `grep 锥桶 logs/run.log` / `grep 泊车 logs/run.log` 直接抽出来。
        """
        st = self.state
        if st in (State.CONE_SLALOM, State.CONE_RECOVER):
            if (now - self._trace_t) < self._trace_period:
                return
            self._trace_t = now
            lane = getattr(perce, "lane", None)
            lv = 1 if (lane is not None and bool(getattr(lane, "valid", False))) else 0
            c = self._nearest_cone(dets, perce)
            off = -999.0
            if c is not None and lv:
                cc = self._lane_center_norm(perce)
                if cc is not None:
                    off = (float(c.cx) - cc) * self._proc_w
            log.info(
                "[锥桶] %s bias=%+.0f err=%+.0f conf=%.2f lane=%d | "
                "锥 cy=%.2f d=%.2fm cx=%.3f 偏=%+.0fpx | pass=%d 已避%.1fs 速=%.0f note=%s",
                st.value, out.steer_bias_px,
                float(getattr(lane, "error_px", 0.0) or 0.0) if lv else 0.0,
                float(getattr(lane, "confidence", 0.0) or 0.0) if lv else 0.0, lv,
                float(getattr(c, "cy", -1.0) or -1.0) if c is not None else -1.0,
                float(getattr(c, "distance_m", -1.0) or -1.0) if c is not None else -1.0,
                float(getattr(c, "cx", -1.0) or -1.0) if c is not None else -1.0,
                off, int(self._cone_passes), now - self._t_state, out.speed_pwm, out.note,
            )
            return

        if st not in (State.PARK_APPROACH, State.PARK_SELECT,
                      State.PARK_ALIGN, State.PARK_CREEP):
            self._trace_t = now
            return
        if (now - self._trace_t) < self._trace_period:
            return
        self._trace_t = now
        lane = getattr(perce, "lane", None)
        lv = 1 if (lane is not None and bool(getattr(lane, "valid", False))) else 0
        m = self._park_metrics(dets, perce)
        if m is None:
            btxt = "挡=无"
        else:
            btxt = ("挡 cx=%.3f w=%.3f d=%.2fm 中=%.3f 偏=%.2fm 可用=%d"
                    % (m["cx"], m["w"], m["d"], m["mid"], m["lat"], 1 if m["usable"] else 0))
        tape = dets.get("park_tape")
        if tape is None:
            ttxt = "带=无"
        else:
            ttxt = ("带 cy=%.2f d=%.2fm cx=%.3f"
                    % (float(getattr(tape, "cy", 0.0) or 0.0),
                       float(getattr(tape, "distance_m", -1.0) or -1.0),
                       float(getattr(tape, "cx", 0.0) or 0.0)))
        log.info(
            "[泊车] %s bias=%+.0f err=%+.0f conf=%.2f lane=%d | %s | %s | "
            "结论=%s(%s) 进度=%.1fs 冻结=%.1fs 速=%.0f note=%s | cap=%.2fs/%.2fs prog=%.2fm",
            st.value, out.steer_bias_px,
            float(getattr(lane, "error_px", 0.0) or 0.0) if lv else 0.0,
            float(getattr(lane, "confidence", 0.0) or 0.0) if lv else 0.0, lv,
            btxt, ttxt, self._park_decision_side or "-", self._park_decision_tag,
            now - self._t_state, self._park_freeze_tot, out.speed_pwm, out.note,
            now - self._t_state,
            float(getattr(self.sp, "park_approach_max_sec", 0.0) or 0.0),
            ((self._park_bd_max - (m["d"] if m is not None else 0.0))
             if (m is not None and self._park_bd_max is not None) else 0.0),
        )

    def _park_pre_bias(self) -> float:
        """接近/选位段的提前横移偏置（2026-11-28 15:16）。

        用户反馈"偏移量还是不太够"：横移全靠 PARK_ALIGN 那 0.85s 开环打舵，
        实测只有 17~26cm 且随速度忽大忽小；而 0.90s 的停车预算又会把它截断。
        根因是**变道窗口太短**——原始设计本来就想在 APPROACH(5m 内)变道，
        只是那段一直输出 bias=0。

        这里在接近段就用**闭环偏置**（PD 追 err≈bias，自限幅，不会像开环那样冲过头），
        把大部分横移提前做完；ALIGN 只负责补最后一小段。偏置大小单列
        `park_pre_bias_px`（默认 0 = 关闭，退回旧行为）。
        """
        v = float(getattr(self.sp, "park_pre_bias_px", 0.0))
        if v <= 0.0:
            return 0.0
        side = str(self._park_decision_side or "").upper()
        if side == "RIGHT":
            return v
        if side == "LEFT":
            # 2026-11-28 16:02 用户："往左停车的时候横移量就大了"。
            # 左打舵的实际横移量比右打舵大（舵机/前束不对称），所以左侧可以单独配一个
            # 更小的量；不配（0）就沿用 park_pre_bias_px，左右同样。
            vl = float(getattr(self.sp, "park_pre_bias_px_left", 0.0))
            return -(vl if vl > 0.0 else v)
        return 0.0

    def _park_speed(self, now: float) -> float:
        """阶段 5 的行驶速度。

        2026-12-05 17:30 用户现场："进入状态5之后速度不还是12280吗，保持这个
        速度3s，之后变成12200"。原来一进阶段 5 就掉到 speed_creep(11800)，
        车在接近段/选位等待时太慢。现在：
          · 进段前 park_speed_hold_sec(3.0s) 内 -> speed_cruise(12280)
          · 之后                              -> speed_approach(12200)
        PARK_CREEP 是最后刹停段，不走这里（仍用 speed_creep，避免冲过停车点）。
        """
        hold = float(getattr(self.sp, "park_speed_hold_sec", 0.0) or 0.0)
        if hold > 0.0 and (now - self._t_phase) < hold:
            return self.speed_cruise
        return self.speed_approach

    def _st_park_approach(self, now, dt, healthy, dets, lane_valid, perce):
        """接近段：降速、持续收挡板样本，胶带到位再进选位。"""
        self._park_t_align = None
        self._park_collect(dets, dt, perce, now)
        # 2026-11-18 16:07：原来只等胶带（cy>0.62 或 <0.6m）才转选位，
        # 16:07 run 里在 PARK_APPROACH 白走了 2.9s / 约 1m，等转进对齐段时
        # 胶带只剩 0.2m，换格横移根本来不及做。
        # 挡板在停车格里，它进 1m 就说明车快到入口了，这时候决策 + 横移正好。
        _bar = dets.get("barrier")
        _bd = float(getattr(_bar, "distance_m", -1.0) or -1.0) if _bar is not None else -1.0
        _bcx2 = float(getattr(_bar, "cx", 0.5) or 0.5) if _bar is not None else -1.0
        # 2026-11-28 14:29：贴边假框也会把车推进选位（cx=0.944 d=0.20m 现场踩过）
        _bw2 = float(getattr(_bar, "w", 1.0) or 1.0) if _bar is not None else 1.0
        _barrier_close = (self.sp.park_entry_min_m <= _bd <= float(self.sp.park_select_dist_m)
                          and 0.15 <= _bcx2 <= 0.85
                          and _bw2 <= float(self.sp.park_entry_max_w))
        # 2026-11-28：选位用"黄线 2m"触发（0.6m 在裁剪后看不见，等不到）
        _pre = self._park_pre_bias()
        # 2026-11-28 15:43：接近段->选位用**单独的** cy 门限（park_select_cy_near），
        # 比停车用的 park_tape_cy_near 更早（cy 小 = 胶带更远）。实测每早 0.1s ≈ 6cm，
        # 用户要"再早 30cm" → cy 0.65 -> 0.62（胶带从 ~1.2m 提前到 ~1.5m 就进选位/对齐）。
        _sel_cy = float(getattr(self.sp, "park_select_cy_near", 0.0))
        _sel_tape = self._park_tape_near(dets, self.sp.park_select_tape_m,
                                         _sel_cy if _sel_cy > 0 else None)
        if _sel_tape or _barrier_close:
            # 2026-12-02 11:26：把"到底是什么把车推进选位"打出来。
            # 之前日志只有 `PARK_APPROACH -> PARK_SELECT`，看不出是胶带(cy/d)还是挡板，
            # 导致后面停车点偏了也无法归因。这条日志是判断"整条泊车链何时起算"的唯一依据。
            _tp0 = (dets or {}).get("park_tape")
            _tp_cy = float(getattr(_tp0, "cy", -1.0) or -1.0) if _tp0 is not None else -1.0
            _tp_d = float(getattr(_tp0, "distance_m", -1.0) or -1.0) if _tp0 is not None else -1.0
            _tp_cx = float(getattr(_tp0, "cx", -1.0) or -1.0) if _tp0 is not None else -1.0
            log.info("[泊车] 进选位：%s（胶带门限 cy>%.2f / d<=%.2f）| "
                     "带 cy=%.2f d=%.2fm cx=%.2f | 挡 d=%.2fm",
                     "胶带命中" if _sel_tape else "挡板进圈",
                     _sel_cy if _sel_cy > 0 else self.sp.park_tape_cy_near,
                     float(self.sp.park_select_tape_m),
                     _tp_cy, _tp_d, _tp_cx, _bd)
            self._enter(State.PARK_SELECT, now)
            return self._out(now, 1, self._park_speed(now), bias=_pre, note="park_select_entry")
        # 2026-12-02 11:45：**上一版这条闸写错了，实测一次都没触发**。
        #   11:43 run 日志：接近段还是走了 0.80s（挡板 4.93->3.94->3.29->2.71），
        #   到 2.71m 才被距离判据推进选位 —— cap=0.55 根本没生效。
        #   原因：原来要求"上一帧比再上一帧小 0.02m 且连续 3 帧"。但挡板测距是
        #   `d = 110 / 框高px`，框高抖 1px 就会让 d 来回跳 0.1~0.3m
        #   （bh=22 ->5.00 / 23 ->4.78 / 24 ->4.58），于是 close_n 每两帧被清零，
        #   永远到不了 3。仿真里我喂的是完美单调的距离，所以自检过了、实车没过。
        #   现在改成**累进判据**：进段以来最大距离 - 当前距离 >= 0.40m（车确实靠近了）。
        #   对抖动免疫（max 只增不减），静止假挡板差值恒 0，仍然拦得住误触发。
        _cap = float(getattr(self.sp, "park_approach_max_sec", 0.0))
        _cap_side = str(self._park_decision_side or "").upper()
        if _bd > 0.0 and (self._park_bd_max is None or _bd > self._park_bd_max):
            self._park_bd_max = _bd
        _prog = ((self._park_bd_max - _bd)
                 if (self._park_bd_max is not None and _bd > 0.0) else 0.0)
        if (_cap > 0.0 and (now - self._t_state) >= _cap
                and _cap_side in ("LEFT", "RIGHT")
                and _prog >= 0.40):
            log.info("[泊车] 接近段到点交棒（%.2fs 上限，挡板 %.2fm 还没进 %.1fm 圈，"
                     "进段以来已靠近 %.2fm）-> 选位，方向=%s",
                     _cap, _bd, float(self.sp.park_select_dist_m), _prog, _cap_side)
            self._enter(State.PARK_SELECT, now)
            return self._out(now, 1, self._park_speed(now), bias=_pre, note="park_select_cap")
        if (now - self._t_state) > self.sp.park_approach_timeout_sec:
            # 误触发（黄胶带是赛道 10m 标识块）：回巡航继续找，绝不在赛道中间停死
            self._park_abort_until = now + 3.0
            self._enter(State.CRUISE, now)
            return self._out(now, 1, self.speed_cruise, note="park_false_alarm_recover")
        return self._out(now, 1, self._park_speed(now), bias=_pre, note="park_lane_align")

    def _st_park_select(self, now, dt, healthy, dets, lane_valid, perce):
        self._park_collect(dets, dt, perce, now)
        decided = (self._park_decision_t >= self.sp.park_select_confirm_sec
                   and self._park_decision_cnt >= 2)
        if decided or (now - self._t_state) > 3.0:
            direction = str(self._park_decision_side).upper()
            tag = self._park_decision_tag or "-"
            if decided and direction in ("LEFT", "RIGHT"):
                # 2026-11-14 决策：挡板在哪侧就朝**另一侧**横移半格。
                sign = 1.0 if direction == "RIGHT" else -1.0
                self._park_need_change = True
                self._park_bias = sign * self.sp.park_change_bias_px
            else:
                # 2026-11-17：没形成稳定结论时**不再直行**。
                # 挡板偏中线 28cm、车半宽约 15cm，沿中线直行车缘会压进挡板
                # 6~7cm（撞挡板/停错格 +100s）。按 park_fallback_dir 兜底横移。
                fb = str(self.sp.park_fallback_dir).upper()
                if fb in ("LEFT", "RIGHT"):
                    self._park_need_change = True
                    self._park_bias = (1.0 if fb == "RIGHT" else -1.0) * self.sp.park_change_bias_px
                    direction = fb
                    tag = "BLIND"
                    log.warning(
                        "停车选位: %.1fs 内挡板无有效结论(样本 %s)，"
                        "按 park_fallback_dir=%s 盲横移 bias=%+.0fpx",
                        now - self._t_state, tag, fb, self._park_bias)
                else:
                    # AUTO = 明确选择不猜：直行 + 告警，供现场肉眼确认挡板侧
                    self._park_need_change = False
                    direction = "NONE"
                    self._park_bias = 0.0
                    log.warning(
                        "停车选位: 挡板无有效结论且 park_fallback_dir=AUTO，"
                        "直行（有撞挡板风险，请确认挡板位置）")
            self._enter(State.PARK_ALIGN, now)
            log.info("停车决策: 挡板%s -> 横移 %s, bias=%.1fpx (%s)",
                     tag, direction, self._park_bias,
                     self._park_decision_key or "-")
            return self._out(now, 1, self._park_speed(now), bias=self._park_bias, note="park_align_entry")
        return self._out(now, 1, self._park_speed(now), bias=self._park_pre_bias(),
                         note="park_select_wait")

    def _st_park_align(self, now, dt, healthy, dets, lane_valid, perce):
        """闭环横移：不再用固定 ±15° 盲打，靠偏置让巡线 PD 自己换格。

        2026-11-18 16:40：16:37 run 暴露两个问题，一起改掉。
          ① **到位判据用错基准**。原来是 `|err - bias| <= 12`，即假定 err 会
             收敛到 bias(-27)。但控制层送进 PD 的是 `error = err - bias_total`、
             `bias_total = bias + 恒偏(+12.8)`，稳态是 **err = -14.2**，
             离 -27 差 12.8px —— 永远擦着窗口边缘，只能等 park_align_sec 超时。
             实测日志：err 从 +36 一路走到 -7，`|−7+27|=20 > 12` 仍未到位，
             2.6s 到点被硬切到 PARK_CREEP，横移只走了 3/4。
             改成只看"进来后横移了多少 px"：`err0 - err` 对比 `|bias|`，
             不掺恒偏，物理意义就是"车实际横移距离"。
          ② **到位后没有回正窗口**。到点/到位都立刻交棒，此时 bias 还在、
             `error` 还没收到 0，车头是斜的 —— 用户原话"往左打了一点但没回正"。
             现在到位后再走 `park_align_recenter_sec`，让 PD 把 error 收 0。
        """
        frozen = self._park_freeze(dt, lane_valid)
        if self._park_t_align is None:
            self._park_t_align = self._t_state
        _al_el = now - self._t_state - self._park_freeze_tot
        _lane_a = getattr(perce, "lane", None) if perce is not None else None
        _err_a = (float(getattr(_lane_a, "error_px", 0.0) or 0.0)
                  if (_lane_a is not None and lane_valid) else None)
        _conf_a = (float(getattr(_lane_a, "confidence", 1.0) or 0.0)
                   if (_lane_a is not None and lane_valid) else 0.0)
        # 横移基线：只在"线看得还行"的帧抓，避免一进段就抓到单帧假线
        if (not frozen and _err_a is not None and self._park_err0 is None
                and _conf_a >= 0.4):
            self._park_err0 = _err_a
        _moved = None
        if _err_a is not None and self._park_err0 is not None:
            # bias<0(往左) -> err 变小 -> _moved > 0；bias>0(往右) -> _moved < 0
            _moved = self._park_err0 - _err_a
        _need = abs(float(self._park_bias))
        _al_done = False
        if _need <= 1e-6:
            _al_done = True                       # 不变道：本段无需横移
        elif _moved is not None:
            # 需要往哪个方向走多少（带符号）：bias=-27 -> +27，bias=+27 -> -27
            _want = -math.copysign(_need, float(self._park_bias))
            _got = _moved * math.copysign(1.0, _want)     # 朝目标方向的位移量
            _al_done = _got >= max(0.0, _need - float(self.sp.park_align_done_px))
        # 到位后开回正窗口：bias 保持，让 PD 把 error 收 0（航向摆正）
        if (_al_done and self._park_done_t is None
                and _al_el >= float(self.sp.park_align_min_sec)):
            self._park_done_t = now
            log.info("[泊车] 横移到位：err0=%+.0f -> %+.0f（移动 %+.0fpx，目标 %.0fpx），"
                     "开始回正 %.2fs",
                     float(self._park_err0 or 0.0), float(_err_a or 0.0),
                     float(_moved or 0.0), _need,
                     float(self.sp.park_align_recenter_sec))
        _rec_done = (self._park_done_t is not None
                     and (now - self._park_done_t) >= float(self.sp.park_align_recenter_sec))
        # 2026-11-30 15:54 用户："车停斜了"。日志实锤：36.884 打"横移到位，开始回正 0.30s"，
        # 36.886 就进 PARK_CREEP —— **回正只跑了 1 帧**。原因是下面第三个条件
        # （横移到位 + 胶带贴到车头）直接放行，把回正整段跳过了，车头还带着横移的偏航。
        # 修法：这个提前放行也要满足"最少回正时间"，否则一直等到 _rec_done。
        _back_min = float(getattr(self.sp, "park_align_back_min_sec", 0.14))
        _back_enough = (self._park_done_t is not None
                        and (now - self._park_done_t) >= _back_min)
        if not frozen and (
                _rec_done
                or _al_el >= float(self.sp.park_align_sec)
                # 胶带已经贴到车头：只要横移做完了就赶紧进蠕行（回正让位给停车）
                or (self._park_done_t is not None and _back_enough
                    and self._park_tape_near(dets))):
            if _rec_done:
                log.info("[泊车] 回正完成（err=%s），进蠕行入位", f"{_err_a:+.0f}" if _err_a is not None else "-")
            self._park_tape_near_t = None
            self._enter(State.PARK_CREEP, now)
            # 2026-11-20：这里原来没有 return，_enter 之后还会往下走一遍开环逻辑，
            # 在 CREEP 状态里又打一次舵。补上。
            return self._out(now, 1, self._park_speed(now), fixed_steer=self.center_deg,
                             note="park_align_done")
        if frozen:
            # 丢线时 bias 是空命令，继续蠕行就是"盲着往前顶"——挡板就在前方。
            # 停 1.5s 只是小延迟，撞挡板是 +100s，所以宁可刹住等线。
            return self._brake_out(now, "park_align_lane_lost")
        # ---- 2026-11-20 16:36 现场定案：**开环一次打舵 + 定时回正** ----
        # 用户原话："打一次方向就回正就行了，保证不出界限，视觉只能循迹识别到一根线"。
        # 停车区尤其贴到胶带后，画面只剩单侧线（另一侧补出来的），闭环追 bias
        # 会越追越偏：16:29 run 目标 22px 实际走了 70px，直接越过半个格。
        # 开环三段（时间基，不依赖视觉）：
        #   ① 打舵 park_open_sec  -> 车横向移一段
        #   ② 回中 park_align_recenter_sec -> 车头摆正
        #   ③ 交棒 PARK_CREEP 直行入位
        # 方向：bias>0 = 车往右移 -> 舵角 < center（右打舵）。
        _sg = 1.0 if float(self._park_bias) > 0 else -1.0
        _steer = self.center_deg - _sg * float(self.sp.park_open_deg)
        _open_s = max(0.05, float(self.sp.park_open_sec))
        _back_s = max(0.05, float(self.sp.park_align_recenter_sec))
        if _al_el < _open_s:
            return self._out(now, 1, self._park_speed(now), fixed_steer=_steer,
                             note="park_align_open")
        if _al_el < _open_s + _back_s:
            # 2026-11-28 15:28 用户："回正快一点，车出界一点点"。
            # 原来回正段只是**回中**（舵角=center），车身上还有偏航角速度，舵回中后
            # 车仍会继续往外偏 ~0.1~0.2m，正好顶出格。改成**反打** park_align_back_deg
            # （朝横移的反方向），主动把偏航角拉回来，出格就没了。
            _back = float(getattr(self.sp, "park_align_back_deg", 0.0))
            return self._out(now, 1, self._park_speed(now),
                             fixed_steer=self.center_deg + _sg * _back,
                             note="park_align_back")
        self._enter(State.PARK_CREEP, now)
        return self._out(now, 1, self._park_speed(now), fixed_steer=self.center_deg,
                         note="park_align_done")

    def _st_park_creep(self, now, dt, healthy, dets, lane_valid, perce):
        """车头到黄线后再蠕行 park_tape_stop_sec，保证四轮全部入位。"""
        frozen = self._park_freeze(dt, lane_valid)
        # 2026-11-18 16:40：蠕行段防"横移过头"。
        # 对齐段到位判据允许少走 park_align_done_px(12px)，蠕行段若继续按
        # bias 闭环追稳态，会一直往里顶 —— 16:37 run 里 PARK_CREEP 的 err
        # 从 -10 走到 -47（越过目标 20px ≈ 13cm），车左缘离边界只剩 9cm。
        # 一旦 err 越过目标落点，就撤掉偏置让 PD 往回收，宁可靠外也别压线。
        _lane_c = getattr(perce, "lane", None) if perce is not None else None
        _err_c = (float(getattr(_lane_c, "error_px", 0.0) or 0.0)
                  if (_lane_c is not None and lane_valid) else None)
        if self._park_bias != 0.0 and _err_c is not None and not frozen:
            _b = float(self._park_bias)
            _over = float(self.sp.park_creep_overshoot_px)
            if ((_b < 0.0 and _err_c <= _b - _over)
                    or (_b > 0.0 and _err_c >= _b + _over)):
                log.warning("[泊车] 蠕行段横移越过目标（err=%+.0f，bias=%+.0f），"
                            "撤掉偏置防压线", _err_c, _b)
                self._park_bias = 0.0
        if frozen and self._park_tape_near_t is not None:
            # 丢线帧 bias 落不了地，蠕行里程是虚的：把胶带计时一起后移
            self._park_tape_near_t += dt
        if not frozen and self._park_tape_near_t is None and self._park_tape_near(dets):
            self._park_tape_near_t = now
        # 2026-11-28 15:05：胶带判据在近处不可靠（d 饱和到 0.64、cy 0.01 只有 3cm），
        # 改用"从进 PARK_ALIGN 起算 N 秒"刹停 —— 定量、可现场标。
        # 15:01:40 run：ALIGN 45.95 -> 刹停 47.20 = 1.25s，用户判"晚半米"，
        # 按蠕行 ~1.4m/s 折算 0.5m ≈ 0.35s -> 0.90s。
        _sec_al = (now - self._park_t_align) if self._park_t_align is not None else -1.0
        _budget = float(getattr(self.sp, "park_stop_from_align_sec", 0.0))
        # 必须"横移已经执行完"才允许按预算停：
        #   · 闭环判到位（_park_done_t 置位），或
        #   · 开环三段跑完（park_open_sec + park_align_recenter_sec）。
        # 2026-11-28 15:18：原来只认 _park_done_t，而 15:17 run 里 ALIGN 是走
        # "开环到点强制交棒"退出的（done_t 没置位），预算 0.78 被一直跳过，
        # 最后还是靠胶带判据 1.30s 才停 —— 这就是"停车还是晚"。
        # 另外 0.78 < 开环总时长(0.97) 时预算不可能生效，所以开环时间也一起缩短了。
        _open_total = (float(self.sp.park_open_sec)
                       + float(self.sp.park_align_recenter_sec))
        _aligned = (self._park_done_t is not None) or (_sec_al >= _open_total)
        # 2026-12-01 15:42 用户："停车区还是出了…或者还能提前停车吗"。
        # 时间预算（park_stop_from_align_sec）是**开环**的：车速/电压一变，落点就飘。
        # 这里加一条**闭环**判据：挡板距离到 park_stop_dist_m 就刹。
        #   挡板的 w×d ≈ 0.25 很稳（实测 5 个点误差 ±4%），比胶带近处饱和靠谱得多。
        #   只在"横移已做完"且本帧真的检到挡板时生效；检不到就退回时间预算，不会卡死。
        _stop_d = float(getattr(self.sp, "park_stop_dist_m", 0.0))
        if _stop_d > 0.0 and _aligned:
            _bar_s = (dets or {}).get("barrier") if dets else None
            _bd_s = float(getattr(_bar_s, "distance_m", -1.0) or -1.0) if _bar_s is not None else -1.0
            _bw_s = float(getattr(_bar_s, "w", 0.0) or 0.0) if _bar_s is not None else 0.0
            # 贴边假框（w 很大）不算，避免误停
            if 0.0 < _bd_s <= _stop_d and _bw_s <= float(self.sp.park_entry_max_w):
                self._enter(State.PARKED, now)
                log.info("已停车入位（挡板 %.2fm ≤ %.2fm 到点刹停，闭环）", _bd_s, _stop_d)
                return self._brake_out(now, "parked_by_dist")
        if _budget > 0.0 and _aligned and 0.0 <= _sec_al and _sec_al >= _budget:
            self._enter(State.PARKED, now)
            log.info("已停车入位（进对齐段 %.2fs 到点刹停，预算 %.2fs）", _sec_al, _budget)
            return self._brake_out(now, "parked_by_budget")
        if (self._park_tape_near_t is not None and
                (now - self._park_tape_near_t) >= self.sp.park_tape_stop_sec):
            self._enter(State.PARKED, now)
            # 2026-12-02：把刹停瞬间的胶带读数一起打出来 —— "胶带判据到底在什么
            # 读数上刹的"是停车点调不准的唯一线索（d 近处饱和、cx 会跳框）。
            _tp1 = (dets or {}).get("park_tape")
            log.info("已停车入位（胶带到位后蠕行 %.2fs，带 cy=%.2f d=%.2fm cx=%.2f）",
                     self.sp.park_tape_stop_sec,
                     float(getattr(_tp1, "cy", -1.0) or -1.0) if _tp1 is not None else -1.0,
                     float(getattr(_tp1, "distance_m", -1.0) or -1.0) if _tp1 is not None else -1.0,
                     float(getattr(_tp1, "cx", -1.0) or -1.0) if _tp1 is not None else -1.0)
            return self._brake_out(now, "parked")
        # 2026-11-28：始终没认到近线时，按 park_creep_sec 刹停（原来靠 8s 兜底
        # 退巡航，等于永远停不进去 —— 近线在裁剪后本来就看不见）。
        _creep_el = now - self._t_state - self._park_freeze_tot
        if (self._park_tape_near_t is None
                and self.sp.park_creep_sec > 0.0
                and _creep_el >= self.sp.park_creep_sec):
            self._enter(State.PARKED, now)
            log.warning("已停车入位（蠕行 %.1fs 到点刹停；期间未认到近处黄线）",
                        _creep_el)
            return self._brake_out(now, "parked")
        if (now - self._t_state - self._park_freeze_tot) >= self.sp.park_nochange_max_sec:
            # 始终没认到近处胶带：回巡航继续找，而不是在赛道中间刹停
            self._park_abort_until = now + 3.0
            self._enter(State.CRUISE, now)
            return self._out(now, 1, self.speed_creep, note="park_tape_lost_recover")
        if frozen:
            return self._brake_out(now, "park_creep_lane_lost")
        # 2026-11-28 15:21：用户"车是斜着停车的还出了" —— 蠕行段还挂着 +42px 偏置，
        # 车一边进格一边继续往右顶，车头越来越斜、最后顶出格。横移已经在接近段做完，
        # 蠕行段只该**直行入位**。要保留微量修正就配 park_creep_bias_px>0。
        _cb = float(getattr(self.sp, "park_creep_bias_px", 0.0))
        return self._out(now, 1, self.speed_creep,
                         bias=(math.copysign(_cb, self._park_bias) if _cb > 0 and self._park_bias else 0.0),
                         note="park_creep")

    def _st_parked(self, now, dt, healthy, dets, lane_valid, perce):
        return self._brake_out(now, "parked")

    def _st_estop(self, now, dt, healthy, dets, lane_valid, perce):
        return self._brake_out(now, "estop")

    def _enter(self, state: State, now: float) -> None:
        if state != self.state:
            log.info(f"状态切换: {self.state.value} -> {state.value}")
        self.state = state
        self._t_state = now
        # 泊车段每一段的丢线冻结额度独立计算
        if state in (State.PARK_ALIGN, State.PARK_CREEP):
            self._park_freeze_tot = 0.0
        # 2026-11-18 16:40：横移基线与回正窗口每段重置
        if state == State.PARK_APPROACH:
            # 2026-12-02 11:32：换一段接近就重新累计"挡板在缩小"的帧数
            self._park_bd_prev = None
            self._park_bd_close_n = 0
            self._park_bd_max = None
        if state == State.PARK_ALIGN:
            self._park_err0 = None
            self._park_done_t = None

    def _set_phase(self, phase: int, now: float) -> None:
        if phase != self.phase:
            log.info(f"阶段切换: {self.phase} -> {phase}")
        self.phase = phase
        self._t_phase = now
        if phase == 3:
            self._board_w_hold = 0.0
            self._t_green = None
            self._sig_forced = False      # 每次进红绿灯段都重新计时

    def _vision_dist_w(self, perce, dets) -> float:
        bw = 0.0
        lw = 0.0
        if perce is not None:
            sig = getattr(perce, "signal", None)
            bw = float(getattr(sig, "board_w", 0.0) or 0.0)
            lw = float(getattr(sig, "lamp_w", 0.0) or 0.0)

        if bw > 0.0:
            if self._board_w_hold <= 0.0:
                self._board_w_hold = min(bw * 0.6, 0.30)
            else:
                self._board_w_hold = max(self._board_w_hold * 0.995, bw)
        else:
            self._board_w_hold *= 0.995

        if lw > 0.01:
            virtual_dist = lw * 8.0
            self._board_w_hold = max(self._board_w_hold, virtual_dist)

        vdet = dets.get("signal_red") if dets else None
        if vdet is not None:
            dw = float(getattr(vdet, "w", 0.0))
            if dw > 0.01:
                self._board_w_hold = max(self._board_w_hold, dw * 1.5)

        return self._board_w_hold

    def _out(self, now, mode, speed, bias=0.0, fixed_steer=None, note=""):
        if mode != 2:
            # 一旦不是刹车，本次"停车脉冲"结束，下次踩刹车重新计时
            self._brake_since = None
        return MissionOutput(state=self.state.value, mode=mode, speed_pwm=float(speed),
                             steer_bias_px=float(bias), fixed_steer_deg=fixed_steer,
                             note=note, stamp=now)

    def _brake_out(self, now, note=""):
        """统一的**反向脉冲刹车**（2026-11-28 16:34 用户要求）。

        "所有刹车都用反向脉冲刹车，和人行道一样，脉冲时间再长一点点"。
        人行道原来硬编码 1.5s @8000（< neutral_pwm 12000 = 反转），其它地方直接
        brake_pwm(11200)，低速滑行距离明显更长。现在每次进入"要停"先反转
        `brake_pulse_sec` 秒，再回普通刹车；参数在 mission.brake_pulse_*。
        """
        if self._brake_since is None:
            self._brake_since = now
        pulse = float(getattr(self.sp, "brake_pulse_sec", 0.0))
        # 2026-11-30 16:19：泊车段单独用更短的脉冲。
        #   现场实测 12300 全速急刹要 3.5s@6000 才停得住（见 tools/brake_test.py），
        #   但停车格只有 1.5m 深，3.5s 强反转会把车推回去 20~30cm（四轮出格 +20s）。
        #   所以 PARK_* 状态用 brake_pulse_sec_park（默认 1.5s），其它段用全局值。
        _sn = str(getattr(self.state, "name", ""))
        pwm = float(getattr(self.sp, "brake_pulse_pwm", 8000.0))
        # 2026-11-30 16:19：泊车段单独用更短的脉冲（格深只有 1.5m，强反转会推回去出格）。
        # 2026-12-02 09:50：人行道同理（减速接近，全局时长会把人行道停成"往回缩"）。
        # 2026-12-02 09:58：**pwm 也允许分段**，否则把全局改成 6000 会把这两段一起带强。
        _pk = float(getattr(self.sp, "brake_pulse_sec_park", 0.0))
        _cw = float(getattr(self.sp, "brake_pulse_sec_cw", 0.0))
        if _sn.startswith("PARK"):
            if _pk > 0.0:
                pulse = _pk
            _p = float(getattr(self.sp, "brake_pulse_pwm_park", 0.0))
            if _p > 0.0:
                pwm = _p
        elif _sn.startswith("CROSSWALK"):
            if _cw > 0.0:
                pulse = _cw
            _c = float(getattr(self.sp, "brake_pulse_pwm_cw", 0.0))
            if _c > 0.0:
                pwm = _c
        if pulse > 0.0 and (now - self._brake_since) < pulse:
            return self._out(now, 2, pwm,
                             note=(note + "_pulse") if note else "brake_pulse")
        return self._out(now, 2, self.brake_pwm, note=note)

    def _stationary_guard(self, now, out):
        if out.mode != 2 or self.state not in _STATIONARY_GUARD:
            return out
        if (now - self._t_state) <= self.sp.max_stationary_sec:
            return out
        return MissionOutput(state=self.state.value, mode=1, speed_pwm=self.speed_creep,
                             steer_bias_px=out.steer_bias_px, fixed_steer_deg=out.fixed_steer_deg,
                             note="stationary_creep", stamp=now)

    def _cone_in_lane(self, det, perce) -> bool:
        """锥桶是否在本车道内（用于忽略旁边跑道的无效锥桶）。

        SP 视频第 2 个锥桶被放在旁边跑道，cx=0.103、离车道中心 127px；
        视觉检得到，但规则上无效。若照样触发，会把车往左带出本车道。
        车道看不见时不过滤（不能因为丢线把有效锥桶也当成无效）。
        """
        if not bool(getattr(self.sp, "cone_ignore_outside_lane", True)):
            return True
        lane = getattr(perce, "lane", None) if perce is not None else None
        if lane is None or not bool(getattr(lane, "valid", False)):
            return True
        c = self._lane_center_norm(perce)
        if c is None:
            return True
        off_px = (float(det.cx) - c) * self._proc_w
        limit = float(getattr(self.sp, "cone_lane_offset_max_px", 115.0))
        # 双线时用车道的实际半宽收紧上限，但**只在半宽可信时**。
        # 2026-11-18 15:02 现场：绕完第 1 个锥后车在左侧，第 2 个锥（也在左）偏移
        # -80px 以上，而锥桶段 hw 被估成 75（真值 115）-> 上限缩到 75 -> 第 2 个锥
        # 被当成"旁边跑道的锥"丢掉，于是整趟只触发一次、直接撞上去。
        left = float(getattr(lane, "left_px", -1.0) or -1.0)
        right = float(getattr(lane, "right_px", -1.0) or -1.0)
        if left > 0.0 and right > left:
            half = 0.5 * (right - left)
            if half >= 110.0:
                limit = min(limit, half)
        ok = abs(off_px) <= limit
        _tn = time.monotonic()
        if not ok and (_tn - getattr(self, "_cone_filter_warn_t", -100.0)) > 1.0:
            self._cone_filter_warn_t = _tn
            log.info("【锥桶过滤】%s 偏 %+.0fpx 超过上限 %.0fpx（半宽%.0f）-> 当作旁道锥桶忽略",
                     getattr(det, "label", "cone"), off_px, limit,
                     0.5 * (right - left) if (left > 0 and right > left) else -1.0)
        return ok

    def _nearest_cone(self, dets, perce=None):
        cones = [d for k, d in dets.items() if k.startswith("cone_")]
        if perce is not None:
            cones = [d for d in cones if self._cone_in_lane(d, perce)]
        if not cones:
            return None
        # 2026-11-17：改用"框最高 = 最近"来选，不再用 Detection.distance_m。
        # 那套 cy→m 模型在现场是错的（1m 的锥桶报 0.33m、6m 的报 0.4m），
        # 会挑错锥桶：离线仿真里 1.5m 的第 1 锥被 4.4m 外的第 2 锥顶掉，
        # 触发方向直接按第 2 锥算 → 朝第 1 锥打舵。
        return max(cones, key=lambda d: float(getattr(d, "h", 0.0) or 0.0))