"""实拍回归：用仓库里的赛道照片检查误检（没有素材时自动跳过）。

这批图来自 2023 XT-NetRC 现场，检查两件事：
1. 非灯箱画面不应出现 signal 误检（否则会无故停车）；
2. 车道线有效率应 ≥ 80%。
"""

from __future__ import annotations

import glob
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vision.pipeline import VisionPipeline  # noqa: E402

IMAGE_DIR = os.path.join(os.path.dirname(ROOT), "image")
CANDIDATES = sorted(glob.glob(os.path.join(IMAGE_DIR, "images*", "*.jpg")))[:60]


def _imread_unicode(path: str):
    """cv2.imread 在 Windows 下不支持中文路径，用 imdecode 兜底。"""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _load():
    frames = []
    for path in CANDIDATES:
        img = _imread_unicode(path)
        if img is not None:
            frames.append((path, img))
    return frames


FRAMES = _load()
pytestmark = pytest.mark.skipif(len(FRAMES) < 10, reason="缺少可读的实拍素材 ../image/images*")


def _run_all():
    pipe = VisionPipeline({"width": 320, "height": 240, "lane_half_width_px": 96})
    return [(path, pipe.process(img.copy(), stamp=1.0)) for path, img in FRAMES[:40]]


def test_no_signal_false_positive_on_field_photos():
    hits = []
    for path, r in _run_all():
        if any(k.startswith("signal_") for k in r.detections):
            hits.append(os.path.basename(path))
    assert hits == [], f"非灯箱画面误检 signal: {hits}"


def test_lane_availability_on_field_photos():
    rows = _run_all()
    valid = sum(1 for _, r in rows if r.lane.valid)
    assert valid / max(1, len(rows)) >= 0.80, f"车道有效率过低: {valid}/{len(rows)}"


def test_deterministic_on_field_photos():
    pipe = VisionPipeline({"width": 320, "height": 240})
    img = FRAMES[0][1]
    a = pipe.process(img.copy(), stamp=1.0)
    b = pipe.process(img.copy(), stamp=1.0)
    assert a.lane.error_px == pytest.approx(b.lane.error_px)
    assert sorted(a.detections) == sorted(b.detections)
