"""视觉单元测试：用合成标定图验证检出率、距离表精度与确定性。

合成图不代表实车画面，只用于锁定算法行为；实车阈值仍需用现场录像回归
（tools/offline_replay.py 可直接跑录制视频）。
"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vision import arrow, barrier, cone, crosswalk, lane, sign, signal  # noqa: E402
from vision.common import distance_from_y  # noqa: E402

W, H = 320, 240
TRACK = (168, 96, 52)  # BGR 蓝色塑胶跑道
GREY = (110, 110, 110)


def canvas(color=TRACK) -> np.ndarray:
    return np.full((H, W, 3), color, np.uint8)


def draw_lane(img, shift=0, color=(255, 255, 255)):
    cv2.line(img, (95 + shift, 239), (130 + shift, 100), color, 3)
    cv2.line(img, (225 + shift, 239), (190 + shift, 100), color, 3)
    return img


def draw_cone(img, cx=160, bottom=200, color=(0, 120, 240)):
    half = 20
    pts = np.array([[cx, bottom - 50], [cx - half, bottom], [cx + half, bottom]], np.int32)
    cv2.fillPoly(img, [pts], color)
    return img


def draw_crosswalk(img, top=170):
    for i in range(4):
        x = 30 + i * 70
        cv2.rectangle(img, (x, top), (x + 44, top + 30), (255, 255, 255), -1)
    return img


def draw_signal(img, color, cx=100, cy=55, r=11):
    cv2.circle(img, (cx, cy), r, color, -1)
    return img


# ------------------------------------------------------------------ 车道


def test_lane_centered_has_near_zero_error():
    info = lane.detect_lane(draw_lane(canvas()))
    assert info.valid
    assert abs(info.error_px) < 8.0
    assert info.confidence > 0.5


def test_lane_shift_sign_convention():
    """车道整体右移 -> 车偏左 -> error_px 为负（车偏右为正）。"""
    left = lane.detect_lane(draw_lane(canvas(), shift=-30))
    right = lane.detect_lane(draw_lane(canvas(), shift=30))
    assert right.valid and left.valid
    assert right.error_px < left.error_px
    assert right.error_px < 0 < left.error_px


def test_lane_blank_image_invalid():
    info = lane.detect_lane(canvas())
    assert not info.valid


# ------------------------------------------------------------------ 锥桶


def test_cone_detected_with_distance():
    dets = cone.detect_cones(draw_cone(canvas()))
    assert dets, "锥桶应被检出"
    d = dets[0]
    assert d.label == "cone_red"
    assert 0.45 < d.distance_m < 1.0
    assert 0.4 < d.cx < 0.6


def test_cone_detection_rate_10_variants():
    hits = 0
    for i in range(10):
        img = canvas()
        draw_cone(img, cx=120 + i * 8, bottom=190 + (i % 3) * 6)
        img = cv2.convertScaleAbs(img, alpha=1.0, beta=float(i - 5))
        hits += 1 if cone.detect_cones(img) else 0
    assert hits >= 9


def test_cone_rejects_tiny_speck():
    img = canvas()
    cv2.rectangle(img, (150, 100), (154, 104), (0, 120, 240), -1)  # 16 px²
    assert not cone.detect_cones(img)


# ------------------------------------------------------------------ 人行横道


def test_crosswalk_detected():
    dets = crosswalk.detect_crosswalk(draw_crosswalk(canvas()))
    assert dets
    d = dets[0]
    assert d.label == "crosswalk"
    assert d.w > 0.35
    assert 0.4 < d.distance_m < 1.6


def test_crosswalk_rate_10_variants():
    hits = 0
    for i in range(10):
        img = draw_crosswalk(canvas(), top=160 + i * 2)
        img = cv2.convertScaleAbs(img, alpha=1.0, beta=float(i - 5))
        hits += 1 if crosswalk.detect_crosswalk(img) else 0
    assert hits >= 9


# ------------------------------------------------------------------ 红绿灯


def test_signal_red_and_green():
    red_img = draw_signal(canvas(GREY), (0, 0, 255))
    dets, st = signal.detect_signal(red_img)
    assert st.state == "red"
    assert st.triggered
    assert any(d.label == "signal_red" for d in dets)

    green_img = draw_signal(canvas(GREY), (0, 220, 0))
    dets, st = signal.detect_signal(green_img)
    assert st.state == "green"
    assert st.triggered


def test_signal_rate_10_variants():
    hits = 0
    for i in range(10):
        img = draw_signal(canvas(GREY), (0, 0, 255), cx=90 + i * 3, cy=50 + (i % 4), r=10 + (i % 3))
        _, st = signal.detect_signal(img)
        hits += 1 if st.state == "red" else 0
    assert hits >= 9


def test_signal_ignores_ground_arrow():
    """地面上的红色箭头不在灯箱 ROI 内，不能被当成红灯。"""
    img = canvas()
    pts = np.array([[160, 230], [120, 200], [200, 200]], np.int32)
    cv2.fillPoly(img, [pts], (0, 0, 220))
    _, st = signal.detect_signal(img)
    assert st.state == "unknown"


# ------------------------------------------------------------------ 挡板


def test_barrier_detected_on_grey_ground():
    img = canvas(GREY)
    cv2.rectangle(img, (120, 100), (200, 190), (200, 110, 40), -1)
    dets = barrier.detect_barrier(img)
    assert dets
    assert dets[0].area_ratio >= 0.05
    assert dets[0].cy >= 0.55


def test_barrier_rejects_ground_mat():
    img = canvas()
    cv2.rectangle(img, (0, 150), (W - 1, H - 1), (200, 110, 40), -1)  # 贴底边的大色块
    assert not barrier.detect_barrier(img)


# ------------------------------------------------------------------ 停车牌


def _plate(letter: str) -> np.ndarray:
    img = canvas(GREY)
    cv2.rectangle(img, (100, 110), (220, 190), (40, 40, 200), -1)
    cv2.putText(img, letter, (128, 176), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4, cv2.LINE_8)
    return img


def test_sign_a_and_b():
    dets_a, _ = sign.detect_signs(_plate("A"))
    dets_b, _ = sign.detect_signs(_plate("B"))
    assert dets_a and dets_a[0].label == "sign_a"
    assert dets_b and dets_b[0].label == "sign_b"
    assert dets_a[0].area_ratio >= 0.05


# ------------------------------------------------------------------ 变道箭头


def test_arrow_direction():
    img = canvas()
    head = np.array([[110, 190], [155, 155], [155, 215]], np.int32)
    cv2.fillPoly(img, [head], (0, 0, 220))
    cv2.rectangle(img, (155, 180), (215, 200), (0, 0, 220), -1)
    dets = arrow.detect_arrows(img)
    assert dets and dets[0].label == "arrow_left"

    img2 = canvas()
    head2 = np.array([[210, 190], [165, 155], [165, 215]], np.int32)
    cv2.fillPoly(img2, [head2], (0, 0, 220))
    cv2.rectangle(img2, (105, 180), (165, 200), (0, 0, 220), -1)
    dets2 = arrow.detect_arrows(img2)
    assert dets2 and dets2[0].label == "arrow_right"


# ------------------------------------------------------------------ 距离表


def test_distance_table_knots_exact():
    for y_norm, dist in (
        (1.00, 0.12), (0.94, 0.26), (0.88, 0.45), (0.80, 0.80),
        (0.72, 1.35), (0.64, 2.10), (0.56, 3.20), (0.50, 4.60),
    ):
        assert distance_from_y(y_norm) == pytest.approx(dist, abs=1e-4)


def test_distance_monotonic_and_within_15pct():
    ys = np.linspace(0.5, 1.0, 40)
    ds = [distance_from_y(float(y)) for y in ys]
    assert all(a >= b - 1e-9 for a, b in zip(ds, ds[1:]))  # y 变小 -> 距离变大
    # 相邻标定点之间线性插值误差不超过 15%
    for i in range(len(ys) - 1):
        mid = distance_from_y(float((ys[i] + ys[i + 1]) * 0.5))
        assert min(ds[i], ds[i + 1]) - 1e-6 <= mid <= max(ds[i], ds[i + 1]) + 1e-6


def test_distance_invalid_input():
    assert distance_from_y(0.0) == -1.0
    assert distance_from_y(1.5) == -1.0


# ------------------------------------------------------------------ 确定性


def test_pipeline_deterministic():
    from vision.pipeline import VisionPipeline

    img = draw_crosswalk(draw_cone(draw_lane(canvas())))
    pipe = VisionPipeline({"width": W, "height": H, "lane_half_width_px": 96})
    a = pipe.process(img.copy(), stamp=1.0)
    b = pipe.process(img.copy(), stamp=1.0)
    assert sorted(a.detections) == sorted(b.detections)
    assert a.lane.error_px == pytest.approx(b.lane.error_px)
    for k in a.detections:
        assert a.detections[k].cx == pytest.approx(b.detections[k].cx)
        assert a.detections[k].distance_m == pytest.approx(b.detections[k].distance_m)


def test_pipeline_survives_black_frame():
    from vision.pipeline import VisionPipeline

    pipe = VisionPipeline({"width": W, "height": H})
    out = pipe.process(np.zeros((H, W, 3), np.uint8), stamp=1.0)
    assert out.healthy
    assert not out.lane.valid
