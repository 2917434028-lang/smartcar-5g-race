"""锥桶检测的色域/形状门禁（2026-11-18 现场截图驱动）。

现场事故：cone_debug.jpg 把一个**人的蓝裤腿**框成锥桶（标 0.6m w:0.08），
而画面右下角的真锥桶完全没框到。同一帧 320x240 原分辨率实测：

    误检(裤腿)  H=117 S=108 V=109
    真锥桶      H=106 S=109 V=219

S 完全分不开（108 vs 109），只有 V 差 2 倍。所以判据只能是 V：
锥桶是"亮宝蓝"，人的牛仔裤/深色衣物是"暗靛蓝"。

另外真锥桶在画面最右缘 cx≈0.99，被旧 CX_MAX=0.90 直接裁掉 ——
表现就是"远处看不到锥桶，车贴到 0.5m 才突然触发"。
"""

from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from vision import cone as cone_mod  # noqa: E402
from vision.common import reset_distance_model  # noqa: E402

W, H = 320, 240


@pytest.fixture(autouse=True)
def _isolated_distance_model():
    """合成帧依赖内置距离表。

    别的用例（tools/closed_loop_fault_inject → VisionPipeline）会按 config 调
    `vision.common.configure_distance()` 覆盖全局距离表，那时同一张合成图算出来的
    distance_m 会变（可能超过 max_m 被整段过滤），检测用例就会莫名其妙全挂。
    这里前后都复位，保证用例只测"色域/形状"，不测距离标定。
    """
    reset_distance_model()
    yield
    reset_distance_model()


def _track() -> np.ndarray:
    """纯红色跑道背景（真锥桶站的地方）。"""
    img = np.zeros((H, W, 3), np.uint8)
    img[:, :] = (46, 46, 178)          # BGR -> 红跑道
    return img


def _triangle(img, cx, base_y, bw, bh, color):
    """画一个"下宽上尖"的锥桶三角形。"""
    pts = np.array([
        [cx - bw // 2, base_y],
        [cx + bw // 2, base_y],
        [cx, base_y - bh],
    ], np.int32)
    cv2.fillPoly(img, [pts], color)


def _rect(img, x, y, w, h, color):
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)


BRIGHT_BLUE = (235, 130, 25)   # BGR：亮宝蓝（V≈235）
DARK_BLUE = (120, 70, 20)      # BGR：暗靛蓝（V≈120，模拟牛仔裤）


def test_bright_blue_cone_is_detected():
    img = _track()
    _triangle(img, cx=160, base_y=200, bw=18, bh=40, color=BRIGHT_BLUE)
    dets = cone_mod.detect_cones(img)
    assert dets, "亮蓝色锥桶必须能检出"
    d = dets[0]
    assert abs(d.cx - 0.5) < 0.06, d.cx
    assert d.cy > 0.60, d.cy


def test_dark_blue_trouser_is_rejected():
    """人的蓝裤子（暗靛蓝、矩形）：形状像锥、颜色不像，必须拒。"""
    img = _track()
    _rect(img, 148, 110, 20, 60, DARK_BLUE)     # cy≈0.58，位置完全在有效区内
    dets = cone_mod.detect_cones(img)
    assert not dets, f"暗蓝衣裤不该被当成锥桶: {[(d.cx, d.cy) for d in dets]}"


def test_cone_at_right_edge_is_not_cropped():
    """锥桶贴右侧边界（cx≈0.97）时要能认出来（旧 CX_MAX=0.90 会裁掉）。"""
    img = _track()
    _triangle(img, cx=310, base_y=205, bw=16, bh=42, color=BRIGHT_BLUE)
    dets = cone_mod.detect_cones(img)
    assert dets, "贴边锥桶不能因为 cx 上限被裁掉"
    assert dets[0].cx > 0.90, dets[0].cx


def test_bright_blue_rectangle_is_rejected():
    """亮蓝但是矩形（蓝色挡板/立柱/车头），不是三角锥 -> 拒。"""
    img = _track()
    _rect(img, 140, 120, 30, 80, BRIGHT_BLUE)
    dets = cone_mod.detect_cones(img)
    assert not dets, f"矩形蓝块不该认成锥桶: {[(d.cx, d.cy, d.w, d.h) for d in dets]}"


def test_low_brightness_falls_back_to_shape_only():
    """整体压暗（背光/阴影）时走兜底色域，但必须是真三角才认。"""
    img = _track()
    # 暗场景里的锥桶：亮度砍到 45%，此时严格色域(V>=150)会漏
    _triangle(img, cx=160, base_y=200, bw=18, bh=40,
              color=tuple(int(c * 0.45) for c in BRIGHT_BLUE))
    # 同场景放一条暗蓝裤腿当噪声
    _rect(img, 40, 110, 20, 60, tuple(int(c * 0.9) for c in DARK_BLUE))

    dets = cone_mod.detect_cones(img)
    cxs = [d.cx for d in dets]
    assert any(abs(c - 0.5) < 0.08 for c in cxs), f"暗光锥桶应被兜底检出: {cxs}"
    assert all(c > 0.20 for c in cxs), f"左侧的裤腿不该被认成锥桶: {cxs}"


def test_roi_above_horizon_is_masked():
    """ROI 以上的蓝色（天空/楼房）永远不参与检测。"""
    img = _track()
    _rect(img, 130, 20, 40, 60, BRIGHT_BLUE)   # cy≈0.21，在 ROI 上方
    dets = cone_mod.detect_cones(img)
    assert not dets, dets
