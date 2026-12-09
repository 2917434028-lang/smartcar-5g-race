"""日志：CSV 运行记录 + 事件表 + 关键帧。"""

from __future__ import annotations

import csv
import logging
import os
import shutil
import threading
import time
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger("logger")


def setup_logging(log_dir: Optional[str] = None, level: int = logging.INFO) -> None:
    fmt = "%(asctime)s %(levelname)-7s %(name)-8s %(message)s"
    handlers = [logging.StreamHandler()]
    if log_dir:
        try:
            os.makedirs(log_dir, exist_ok=True)
            handlers.append(logging.FileHandler(os.path.join(log_dir, "run.log"), encoding="utf-8"))
        except Exception:
            pass
    logging.basicConfig(level=level, format=fmt, handlers=handlers)


class RunLogger:
    """1 Hz 关键帧 + 5 Hz CSV；写入失败只告警，绝不影响控制链路。"""

    def __init__(self, cfg: dict) -> None:
        c = cfg.get("log", {}) or {}
        self.base = str(c.get("dir", "./logs"))
        self.save_keyframes = bool(c.get("save_keyframes", True))
        self.keyframe_period = 1.0 / max(0.1, float(c.get("keyframe_hz", 1.0)))
        self.run_dir = os.path.join(self.base, time.strftime("%Y%m%d_%H%M%S"))
        self._lock = threading.Lock()
        self._csv = None
        self._events = None
        self._csv_w = None
        self._event_w = None
        self._last_keyframe = 0.0
        self._frames = 0
        self._ready = False
        self.keep_runs = int(c.get("keep_runs", 10))

    # ---------------------------------------------------------------
    def open(self) -> None:
        try:
            os.makedirs(os.path.join(self.run_dir, "frames"), exist_ok=True)
            self._csv = open(os.path.join(self.run_dir, "run.csv"), "w", newline="", encoding="utf-8")
            self._csv_w = csv.writer(self._csv)
            self._csv_w.writerow(
                ["t", "state", "mode", "note", "steer_deg", "throttle", "lane_err", "lane_conf",
                 "bias_px", "ctl_err", "limit_px", "dets"]
            )
            self._events = open(os.path.join(self.run_dir, "events.csv"), "w", newline="", encoding="utf-8")
            self._event_w = csv.writer(self._events)
            self._event_w.writerow(["t", "kind", "name", "detail"])
            self._ready = True
            log.info("日志目录: %s", self.run_dir)
            self._prune()
        except Exception as exc:
            log.warning("日志初始化失败（不影响行驶）: %s", exc)

    # ---------------------------------------------------------------
    def _prune(self) -> None:
        """只保留最近 keep_runs 次运行，避免 32 GB 存储被日志吃满。"""
        if self.keep_runs <= 0:
            return
        try:
            runs = sorted(
                d for d in os.listdir(self.base) if os.path.isdir(os.path.join(self.base, d))
            )
            for old in runs[: max(0, len(runs) - self.keep_runs)]:
                shutil.rmtree(os.path.join(self.base, old), ignore_errors=True)
        except Exception as exc:
            log.warning("清理历史日志失败（忽略）: %s", exc)

    def log_frame(self, now: float, state: str, mode: int, note: str, steer: float, throttle: float,
                  perce, bias: float = 0.0, err_ctrl: float = 0.0, limit_px: float = 0.0) -> None:
        """1Hz 一行 CSV。

        2026-11-17 加 bias/ctl_err/limit：不存图以后，这张表就是"车为什么这么动"
        的唯一数值证据——err 大、舵不动到底是 bias 抵消、信任门降权还是限幅截断。
        """
        if not self._ready or self._csv_w is None:
            return
        lane_err = lane_conf = 0.0
        dets = ""
        if perce is not None:
            lane_err = perce.lane.error_px
            lane_conf = perce.lane.confidence
            dets = "|".join(f"{k}:{v.confidence:.2f}" for k, v in perce.detections.items())
        try:
            with self._lock:
                self._csv_w.writerow(
                    [f"{now:.3f}", state, mode, note, f"{steer:.1f}", f"{throttle:.0f}",
                     f"{lane_err:.1f}", f"{lane_conf:.2f}",
                     f"{bias:+.1f}", f"{err_ctrl:+.1f}", f"{limit_px:.0f}", dets]
                )
                self._csv.flush()
        except Exception as exc:
            log.warning("CSV 写入失败: %s", exc)

    def event(self, kind: str, name: str, detail: str = "") -> None:
        if not self._ready or self._event_w is None:
            return
        try:
            with self._lock:
                self._event_w.writerow([f"{time.monotonic():.3f}", kind, name, detail])
                self._events.flush()
        except Exception:
            pass

    def keyframe(self, now: float, image: Optional[np.ndarray], tag: str = "", force: bool = False) -> None:
        if not self._ready or not self.save_keyframes or image is None:
            return
        if not force and (now - self._last_keyframe) < self.keyframe_period:
            return
        self._last_keyframe = now
        self._frames += 1
        name = f"{now:010.2f}_{self._frames:05d}_{tag or 'kf'}.jpg"
        try:
            cv2.imwrite(os.path.join(self.run_dir, "frames", name), image)
        except Exception:
            pass

    def close(self) -> None:
        with self._lock:
            for f in (self._csv, self._events):
                try:
                    if f is not None:
                        f.close()
                except Exception:
                    pass
            self._ready = False
