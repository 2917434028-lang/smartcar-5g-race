"""共享数据结构、线程间原语（不依赖 ROS）。"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

VERSION = "1.0.0"

# ---------------------------------------------------------------- 数据结构


@dataclass
class Frame:
    """相机帧。image 为原始 BGR（可能 720p），视觉线程负责降采样。

    valid=False 表示这是相机掉线时的占位黑帧，下游必须按“感知不可用”处理，
    不能把占位帧当成真实画面（否则看门狗与超时判断都会被绕开）。
    """

    image: np.ndarray
    stamp: float  # time.monotonic()
    valid: bool = True


@dataclass
class LaneInfo:
    """车道信息。

    error_px 语义（按任务书 3.3）：正值 = 车偏右（需要左打舵）。
    因此 error_px = 画面中心 - 车道中心。任务书 4.2 的括号写法与之相反，
    实现以“正值=车偏右”与 4.5 的 `steer = 111 + kp*error` 为准。
    """

    valid: bool = False
    error_px: float = 0.0
    confidence: float = 0.0
    center_px: float = -1.0
    left_px: float = -1.0
    source: str = ""          # 本帧由哪个引擎给出（ROWSCAN / CENTROID / *_SINGLE / PRED / *FALLBACK）

    right_px: float = -1.0
    # 线的方向 dx/dy（x = slope*y + b）。0 表示竖直，旧代码不填也不影响：
    # 白度校验和补全在 slope=0 时退化成"只查底部一个窗口"。
    # 加这个字段是因为 sp2.mp4 有 51% 的帧车道线只出现在画面中上部
    # （y=140~200，近底部被阴影/跑道占满），只有底部一个点就没法外推到脚下。
    left_slope: float = 0.0
    right_slope: float = 0.0
    # left_px/right_px 所在的行（0 表示画面底部 h-1）。
    # 低机位录制时线在底部会出画，探测行要沿线上移，此时 px 是"那一行"的位置，
    # 白度校验必须从那一行开始沿线扫，否则会按错误的基准去找白漆。
    probe_y: float = 0.0


@dataclass
class Detection:
    label: str  # cone_red / cone_blue / barrier / crosswalk / signal / sign_a ...
    cx: float  # 归一化中心 0~1
    cy: float
    w: float  # 归一化宽
    h: float
    area_ratio: float
    distance_m: float  # 由距离表反算，无效填 -1
    confidence: float


@dataclass
class SignalState:
    state: str = "unknown"  # red / yellow / green / unknown
    countdown: float = -1.0  # -1 = 未触发
    triggered: bool = False
    lamp_w: float = 0.0
    board_w: float = 0.0
    distance_m: float = 99.0


@dataclass
class Cmd:
    steering_deg: float = 111.0  # 86~130
    throttle_pwm: float = 5600.0  # 0~40000
    mode: int = 2  # 0=coast 1=drive 2=brake
    seq: int = -1
    sent_t: float = 0.0


@dataclass
class Perception:
    """视觉线程每帧产出的感知快照。"""

    stamp: float = 0.0
    lane: LaneInfo = field(default_factory=LaneInfo)
    detections: Dict[str, Detection] = field(default_factory=dict)
    signal: SignalState = field(default_factory=SignalState)
    qr_text: str = ""
    healthy: bool = False

    def get(self, label: str) -> Optional[Detection]:
        return self.detections.get(label)


@dataclass
class MissionOutput:
    """任务状态机输出。"""

    state: str = "INIT"
    mode: int = 2  # 0=coast 1=drive 2=brake
    speed_pwm: float = 5600.0
    steer_bias_px: float = 0.0
    fixed_steer_deg: Optional[float] = None
    note: str = ""
    stamp: float = 0.0
    # 当前阶段号（2026-11-19）：视觉线程靠它决定"这一帧该跑哪些检测器"。
    # 原来白名单只在状态机内部过滤**结果**，检测器每帧照跑，帧率一点没省。
    phase: int = 0


# ---------------------------------------------------------------- 线程间原语


class LatestSlot:
    """覆盖式单槽：只保留最新值，写端绝不阻塞，读端拿到的是引用快照。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value = None
        self._stamp = 0.0
        self._seq = 0

    def publish(self, value, stamp: Optional[float] = None) -> int:
        with self._lock:
            self._value = value
            self._stamp = time.monotonic() if stamp is None else stamp
            self._seq += 1
            return self._seq

    def get(self) -> Tuple[Optional[object], float, int]:
        with self._lock:
            return self._value, self._stamp, self._seq

    def get_newer(self, seq: int) -> Tuple[Optional[object], float, int]:
        with self._lock:
            if self._seq == seq:
                return None, self._stamp, self._seq
            return self._value, self._stamp, self._seq


class Heartbeat:
    """各线程心跳表，供看门狗检查。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._beats: Dict[str, float] = {}

    def beat(self, name: str, t: Optional[float] = None) -> None:
        with self._lock:
            self._beats[name] = time.monotonic() if t is None else t

    def age(self, name: str) -> float:
        with self._lock:
            t = self._beats.get(name)
        if t is None:
            return float("inf")
        return max(0.0, time.monotonic() - t)


# ---------------------------------------------------------------- 模式管理

MODE_REMOTE = "REMOTE"
MODE_AUTO = "AUTO"
MODE_ESTOP = "ESTOP"


class ModeManager:
    """REMOTE -> AUTO ->（仅 reset）-> REMOTE。AUTO 后遥控指令一律丢弃。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mode = MODE_REMOTE
        self._epoch = 0  # 每次进入 AUTO 递增，任务机据此重置会话

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def request_auto(self) -> bool:
        with self._lock:
            if self._mode != MODE_REMOTE:
                return False
            self._mode = MODE_AUTO
            self._epoch += 1
            return True

    def request_reset(self) -> bool:
        with self._lock:
            if self._mode == MODE_REMOTE:
                return False
            self._mode = MODE_REMOTE
            return True

    def estop(self) -> None:
        with self._lock:
            self._mode = MODE_ESTOP


# ---------------------------------------------------------------- 周期控制


class Rate:
    """基于 monotonic 的周期节拍器，避免累积误差与固定 sleep。"""

    def __init__(self, hz: float) -> None:
        self.period = 1.0 / float(hz)
        self._next = time.monotonic()

    def reset(self) -> None:
        self._next = time.monotonic()

    def wait(self, stop_event: Optional[threading.Event] = None) -> bool:
        """睡到下一个节拍。返回 False 表示被停止。"""
        self._next += self.period
        now = time.monotonic()
        if self._next < now - self.period:  # 落后超过一拍，直接对齐
            self._next = now
        delay = self._next - now
        if delay <= 0:
            return not (stop_event and stop_event.is_set())
        if stop_event is not None:
            return not stop_event.wait(delay)
        time.sleep(delay)
        return True


class StoppableThread(threading.Thread):
    """带停止事件与异常上报的线程基类。"""

    def __init__(self, name: str, on_error=None) -> None:
        super().__init__(name=name, daemon=True)
        # 注意：不能用 self._stop，threading.Thread 内部有同名方法
        self._stop_evt = threading.Event()
        self._on_error = on_error

    def stop(self) -> None:
        self._stop_evt.set()

    @property
    def stopped(self) -> bool:
        return self._stop_evt.is_set()

    def run(self) -> None:  # pragma: no cover - 子类实现
        try:
            self.run_loop()
        except Exception as exc:  # 线程内异常必须冒泡到主线程处理
            if self._on_error is not None:
                self._on_error(self.name, exc)

    def run_loop(self) -> None:
        raise NotImplementedError
