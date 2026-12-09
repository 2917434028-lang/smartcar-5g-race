"""离线回放与调试图：同段视频两次结果必须完全一致（任务书 10.2）。"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import Detection, LaneInfo, Perception, SignalState  # noqa: E402
from tools.offline_replay import main as replay_main  # noqa: E402
from vision import debug as debug_view  # noqa: E402
from vision.pipeline import VisionPipeline  # noqa: E402


def _make_video(path, frames: int = 30) -> bool:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    if not vw.isOpened():
        return False
    for i in range(frames):
        img = np.full((240, 320, 3), (168, 96, 52), np.uint8)
        shift = i % 12
        cv2.line(img, (95, 239), (130 + shift, 100), (255, 255, 255), 3)
        cv2.line(img, (225, 239), (190 + shift, 100), (255, 255, 255), 3)
        if 8 < i < 20:
            pts = np.array([[160, 200], [140, 150], [180, 150]], np.int32)
            cv2.fillPoly(img, [pts], (0, 120, 240))
        vw.write(img)
    vw.release()
    return True


def test_replay_is_deterministic(tmp_path):
    video = tmp_path / "run.avi"
    if not _make_video(video):
        pytest.skip("当前 OpenCV 不支持写 MJPG")
    out1 = tmp_path / "a.csv"
    out2 = tmp_path / "b.csv"

    assert replay_main(["--video", str(video), "--autostart", "--out", str(out1)]) == 0
    assert replay_main(["--video", str(video), "--autostart", "--out", str(out2)]) == 0
    assert out1.read_bytes() == out2.read_bytes()

    lines = out1.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 31  # 表头 + 30 帧
    assert "CRUISE" in lines[1]


def test_replay_missing_video(tmp_path):
    assert replay_main(["--video", str(tmp_path / "nope.mp4"), "--out", str(tmp_path / "x.csv")]) == 2


def _perception() -> Perception:
    return Perception(
        stamp=1.0,
        lane=LaneInfo(valid=True, error_px=-12.0, confidence=0.8, center_px=172.0, left_px=90.0, right_px=254.0),
        detections={
            "cone_red": Detection("cone_red", 0.3, 0.8, 0.1, 0.2, 0.02, 1.4, 0.9),
            "crosswalk": Detection("crosswalk", 0.5, 0.9, 0.6, 0.1, 0.2, 1.0, 0.8),
        },
        signal=SignalState(state="red", triggered=True),
        healthy=True,
    )


def test_debug_render_shapes_and_purity():
    img = np.full((240, 320, 3), (100, 100, 100), np.uint8)
    before = img.copy()
    out = debug_view.render(img, _perception(), hud="AUTO 111°", fps=29.5)
    assert out.shape == img.shape
    assert np.array_equal(img, before), "调试图不能修改输入帧"
    assert not np.array_equal(out, img), "应当画出内容"


def test_debug_render_handles_none():
    out = debug_view.render(np.zeros((240, 320, 3), np.uint8), None)
    assert out.shape == (240, 320, 3)


def test_pipeline_reports_timings():
    pipe = VisionPipeline({"width": 320, "height": 240})
    pipe.process(np.zeros((240, 320, 3), np.uint8), stamp=1.0)
    assert set(pipe.timings) == {"lane", "cone", "crosswalk", "barrier", "arrow", "sign", "signal"}
    assert pipe.last_total_ms > 0
