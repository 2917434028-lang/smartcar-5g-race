"""线程级冒烟：视觉线程对有效帧/占位帧的处理与心跳。"""

from __future__ import annotations

import copy
import os
import sys
import time

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import Frame, Heartbeat, LatestSlot  # noqa: E402
from vision.thread import VisionThread  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))


def _wait_for(slot: LatestSlot, timeout: float = 2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        val, _, seq = slot.get()
        if val is not None:
            return val
        time.sleep(0.01)
    return None


def _lane_image() -> np.ndarray:
    img = np.full((240, 320, 3), (168, 96, 52), np.uint8)
    import cv2

    cv2.line(img, (95, 239), (130, 100), (255, 255, 255), 3)
    cv2.line(img, (225, 239), (190, 100), (255, 255, 255), 3)
    return img


def test_vision_thread_processes_valid_frame():
    slot, out, hb = LatestSlot(), LatestSlot(), Heartbeat()
    th = VisionThread(CFG, slot, out, hb)
    th.start()
    try:
        slot.publish(Frame(_lane_image(), time.monotonic(), valid=True))
        perce = _wait_for(out)
        assert perce is not None
        assert perce.healthy is True
        assert perce.lane.valid is True
        assert hb.age("vision") < 1.0
    finally:
        th.stop()
        th.join(timeout=2.0)


def test_vision_thread_flags_placeholder_frame():
    slot, out, hb = LatestSlot(), LatestSlot(), Heartbeat()
    th = VisionThread(CFG, slot, out, hb)
    th.start()
    try:
        slot.publish(Frame(np.zeros((240, 320, 3), np.uint8), time.monotonic(), valid=False))
        perce = _wait_for(out)
        assert perce is not None
        assert perce.healthy is False
        time.sleep(0.2)
        assert hb.age("vision") == float("inf"), "占位帧不得产生活跃心跳"
    finally:
        th.stop()
        th.join(timeout=2.0)


class StubLogger:
    def __init__(self) -> None:
        self.tags = []
        self.frames = []

    def keyframe(self, now, image, tag="", force=False):
        self.tags.append(tag)
        self.frames.append(None if image is None else image.shape)

    def event(self, *args):
        pass

    def log_frame(self, *args):
        pass


def test_vision_thread_writes_debug_overlay():
    cfg = copy.deepcopy(CFG)
    cfg["vision"] = {"debug": True, "debug_fps": 100.0}
    slot, out, hb = LatestSlot(), LatestSlot(), Heartbeat()
    log = StubLogger()
    th = VisionThread(cfg, slot, out, hb, logger=log)
    th.start()
    try:
        slot.publish(Frame(_lane_image(), time.monotonic(), valid=True))
        assert _wait_for(out) is not None
        time.sleep(0.2)
        assert "dbg" in log.tags, "debug 打开时应保存叠加图"
        assert any(shape == (240, 320, 3) for shape in log.frames)
    finally:
        th.stop()
        th.join(timeout=2.0)
