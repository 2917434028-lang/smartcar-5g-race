"""树莓派专用：MJPEG 拆帧器（libcamera-vid 输出流）与相机配置校验。"""

from __future__ import annotations

import copy
import os
import sys

import cv2
import numpy as np
import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from camera import CameraThread, MjpegSplitter  # noqa: E402
from common import Heartbeat, LatestSlot  # noqa: E402
from config import ConfigError, validate  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))


def _jpeg(color=(0, 0, 255)) -> bytes:
    img = np.full((48, 64, 3), color, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_splitter_waits_for_complete_frame():
    jpg = _jpeg()
    sp = MjpegSplitter()
    assert sp.feed(jpg[:10]) == []
    assert sp.feed(jpg[10:20]) == []
    frames = sp.feed(jpg[20:])
    assert len(frames) == 1
    assert frames[0] == jpg


def test_splitter_handles_two_frames_in_one_chunk():
    a, b = _jpeg(), _jpeg((0, 255, 0))
    sp = MjpegSplitter()
    frames = sp.feed(a + b)
    assert frames == [a, b]


def test_splitter_drops_garbage_prefix():
    jpg = _jpeg()
    sp = MjpegSplitter()
    frames = sp.feed(b"\x00\x01garbage" + jpg)
    assert frames == [jpg]


def test_splitter_recovers_after_truncated_frame():
    jpg = _jpeg()
    sp = MjpegSplitter()
    sp.feed(jpg[: len(jpg) // 2])  # 半帧卡在缓冲里
    frames = sp.feed(_jpeg())       # 下一帧到达，应当能重新对齐
    assert len(frames) >= 1
    decoded = cv2.imdecode(np.frombuffer(frames[-1], np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == (48, 64, 3)


def test_camera_source_enum():
    c = copy.deepcopy(CFG)
    c["camera"]["source"] = "uvc"
    with pytest.raises(ConfigError, match="camera.source"):
        validate(c)


def test_video_encoder_enum():
    c = copy.deepcopy(CFG)
    c["network"]["video_encoder"] = "nvenc"
    with pytest.raises(ConfigError, match="video_encoder"):
        validate(c)


def test_libcamera_source_skips_by_id_requirement():
    c = copy.deepcopy(CFG)
    c["camera"]["source"] = "libcamera"
    c["camera"]["device"] = "0"
    validate(c)  # CSI 模式下不强制 by-id


def test_pwm_channels_are_two_hardware_channels():
    """树莓派只有 pwm0/pwm1 两路硬件 PWM，配错通道必须在启动前发现。"""
    assert CFG["vehicle"]["servo_channel"] == 0
    assert CFG["vehicle"]["motor_channel"] == 1


class _FakeStdout:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    def read(self, n):
        return self.chunks.pop(0) if self.chunks else b""


class _FakeProc:
    returncode = None

    def __init__(self, chunks):
        self.stdout = _FakeStdout(chunks)

    def poll(self):
        return None

    def terminate(self):
        pass

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


def test_libcamera_path_publishes_decoded_frame():
    """用假进程喂真实 JPEG，验证 libcamera 分支的发布与心跳。"""
    slot, hb = LatestSlot(), Heartbeat()
    cam = CameraThread(CFG, slot, hb)
    cam.source = "libcamera"
    cam.proc = _FakeProc([_jpeg()])

    assert cam._read_libcamera() is True
    frame, _, _ = slot.get()
    assert frame is not None and frame.valid
    assert frame.image.shape == (48, 64, 3)
    assert hb.age("camera") < 1.0


def test_libcamera_path_marks_invalid_when_no_output():
    slot, hb = LatestSlot(), Heartbeat()
    cam = CameraThread(CFG, slot, hb)
    cam.source = "libcamera"
    proc = _FakeProc([])
    proc.returncode = 1
    cam.proc = proc
    proc.poll = lambda: 1  # 进程已退出

    assert cam._read_libcamera() is False
    frame, _, _ = slot.get()
    assert frame is not None and frame.valid is False
