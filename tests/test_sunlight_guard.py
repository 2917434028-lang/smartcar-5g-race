"""2026-11-19 强阳光适配的回归用例（跑道现场实测驱动）。

场景：中午强阳光下红塑胶跑道被晒得 S/V 双高（全帧 S 中位 101），
  白线与跑道的灰度差只剩 +12~23，旧"全局地面中位数+40"判据全场 support=0，
  guard 形同虚设；HOUGH 白掩码把大片跑道收进去，拟合到的是阴影边界。

这些用例锁定四件事：
  1. lineguard.support 的"同行局部背景"判据在强阳光下能分清真线/悬空假线；
  2. 阴影里的白线（整行都暗）不会被绝对下限误杀；
  3. _guard 把 support 写进 conf（双线/单线分级），融合权重有区分度；
  4. 配对的消散点一致性：地面区内交叉成 X 的假线对被拒，向上汇聚的真线对放行。
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

from common import LaneInfo  # noqa: E402
from vision import lineguard  # noqa: E402
from vision.pipeline import VisionPipeline, _pair_vp_ok  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_cfg():
    return yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))


def _sunlit_frame(w=320, h=240, line_x=(112, 198), shadow=False):
    """强阳光合成帧：红跑道灰度 150、白线只有 +16（真实测 +12~23）。

    shadow=True 时右下角压一块暗区（模拟车影），线穿过阴影的部分
    整体变暗但"线比周围亮"的关系不变。
    """
    img = np.full((h, w, 3), (90, 90, 160), dtype=np.uint8)  # BGR, 灰度≈119
    # 加亮度纹理让中位数稳定
    noise = np.random.default_rng(7).integers(-4, 5, (h, w, 1), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for x in line_x:
        xi = int(round(x))
        gray[:, max(0, xi - 1):xi + 2] += 20  # 白线：比周围亮 20（真实测 +12~23）
    if shadow:
        gray[160:, 200:] -= 60  # 车影
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return img


def test_support_local_bg_survives_sunlight():
    """强阳光：白线只比跑道亮 16，全局判据(中位+40)全灭，局部背景判据能认出真线。"""
    img = _sunlit_frame()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = lineguard.ground_ref(gray)
    # 旧判据（全局背景 +40）：真线 support = 0 —— 复现现场失效
    old = lineguard.support(gray, 112, g, bright_delta=40, bright_min=105, local_bg=False)
    assert old == 0.0, "全局判据在强阳光合成帧上竟然通过了，场景假设变了"
    # 新判据（同行局部背景 +16）：真线 support 应接近 1
    new = lineguard.support(gray, 112, g, bright_delta=16, bright_min=55, local_bg=True)
    assert new >= 0.9
    # 悬空假线（跑道上没有线的位置）仍然判 0
    fake = lineguard.support(gray, 60, g, bright_delta=16, bright_min=55, local_bg=True)
    assert fake == 0.0


def test_support_line_in_shadow_not_killed():
    """阴影里的白线：整行都暗，绝对下限(旧 105)会误杀，局部背景 + 低下限能保住。"""
    img = _sunlit_frame(shadow=True)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = lineguard.ground_ref(gray)
    # x=251 的线在阴影区 (y>=160, x>=200) 里：影内背景≈51，线比影内背景亮 14
    gray2 = gray.copy()
    gray2[160:, 250:253] = np.clip(gray2[160:, 250:253].astype(np.int16) + 18, 0, 255).astype(np.uint8)
    s_new = lineguard.support(gray2, 251, g, bright_delta=16, bright_min=55, local_bg=True)
    assert s_new >= 0.9, "阴影里的真白线被误杀"
    s_old = lineguard.support(gray2, 251, g, bright_delta=40, bright_min=105, local_bg=False)
    assert s_old == 0.0


def test_guard_conf_graded_by_support():
    """_guard 把 support 写进 conf：双线 conf = 0.40+0.55*min(sl,sr)。"""
    cfg = _load_cfg()
    v = dict(cfg["camera"])
    v["lane_half_width_px"] = cfg["control"]["lane_half_width_px"]
    v.update(cfg["vision"])
    v["debug"] = False
    pipe = VisionPipeline(v)
    pipe.signal_cfg = cfg.get("signal", {}) or {}

    # 2026-11-19 标定回 115：车道线在探测行口径是 (45,275)（全宽 230）
    img = _sunlit_frame(line_x=(45, 275))
    info = LaneInfo(valid=True, error_px=-24.0, confidence=0.95,
                    center_px=160 + 24.0, left_px=45.0, right_px=275.0,
                    probe_y=220.0, left_slope=0.0, right_slope=0.0)
    out = pipe._guard(info, img)
    assert out.valid and out.left_px > 0 and out.right_px > 0
    # 两条真线 support≈1 -> conf 应明显高于"一侧悬空"的情形
    assert out.confidence > 0.8
    # 一侧悬空：validate 把那条线置 -1，was_double 逻辑把 conf 压到 <=0.35
    info2 = LaneInfo(valid=True, error_px=-24.0, confidence=0.95,
                     center_px=160 + 24.0, left_px=45.0, right_px=260.0,
                     probe_y=220.0, left_slope=0.0, right_slope=0.0)
    out2 = pipe._guard(info2, img)
    assert out2.left_px > 0 and out2.right_px <= 0, "悬空右侧线应被证伪"
    assert out2.confidence <= 0.35


def test_pair_vp_rejects_crossing_pair():
    """地面区内交叉成 X 的假线对必须被拒，向上汇聚的真线对放行。

    ⚠ 已知局限（2026-11-19 现场实测）：影子边界对若恰好也汇聚在画面上部
    （本场地两道影子边界在 y≈106 汇聚，与真消散点几乎重合），本判据挡不住
    ——它只保证"地面区内交叉"这一类假线被拒。
    """
    # 真线对：左线 a=-0.28、右线 a=+0.78，底部 (124,262)，汇聚到 VP(160,110)
    l_real = (-0.28, 124.0 + 0.28 * 239)   # b = x - a*y
    r_real = (0.78, 262.0 - 0.78 * 239)
    assert _pair_vp_ok(l_real, r_real, roi_top=132, h=240, w=320)
    # 地面区内交叉的假线对：左线陡、右线缓，y≈180 处交叉
    l_x = (-1.50, 60.0 + 1.50 * 239)
    r_x = (0.50, 260.0 - 0.50 * 239)
    assert not _pair_vp_ok(l_x, r_x, roi_top=132, h=240, w=320)


def test_hough_mask_contrast_kills_flat_sunlit_track():
    """hough_mask_contrast>0：平坦的强光跑道不再进白掩码，白线保留。"""
    cfg = _load_cfg()
    v = dict(cfg["camera"])
    v["lane_half_width_px"] = cfg["control"]["lane_half_width_px"]
    v.update(cfg["vision"])
    v["debug"] = False
    assert v.get("hough_mask_contrast", 0) > 0, "config 应开启 hough_mask_contrast"
    img = _sunlit_frame(line_x=(112, 198))
    from vision.pipeline import HoughTracker
    ht = HoughTracker(320, 240, v)
    # 复刻 detect 的掩码段，对比开/关局部对比度门的白像素量
    roi = img[int(240 * ht.roi_top_ratio):int(240 * ht.roi_bottom_ratio), :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    wm = cv2.inRange(hsv, np.array([0, 0, ht.v_min]), np.array([180, ht.s_max, 255]))
    bg = cv2.blur(gray, (31, 1))
    gate = cv2.inRange(gray.astype(np.int16) - bg.astype(np.int16),
                       int(ht.mask_contrast), 255).astype(np.uint8)
    wm_gated = cv2.bitwise_and(wm, gate)
    # 白线列（112/198 ±2）在掩码里必须存活
    for x in (112, 198):
        assert wm_gated[:, x - 2:x + 3].sum() > 0, f"白线 x={x} 被对比度门误杀"
    # 总白像素应明显少于不加门时（平坦跑道被剔掉）
    assert wm_gated.sum() < wm.sum()


def test_near_field_occlusion_voids_lane():
    """近场被深色物体填满（人腿/身体）时，巡线整帧作废（2026-11-19 录像实证）。

    run_153736 v114：人腿占满画面，底部带中位 56、暗像素 54%，视觉锁到裤腿边缘
    err 在 -23~-76 之间乱翻。正常帧中位 126~144、暗像素 0~14%。
    """
    cfg = _load_cfg()
    v = dict(cfg["camera"])
    v["lane_half_width_px"] = cfg["control"]["lane_half_width_px"]
    v.update(cfg["vision"])
    v["debug"] = False
    pipe = VisionPipeline(v)
    pipe.signal_cfg = cfg.get("signal", {}) or {}

    # 正常帧：亮跑道 + 两条白线 → 引擎正常
    normal = _sunlit_frame(line_x=(45, 275))
    p1 = pipe.process(normal)
    assert "OCCLUDED" not in (pipe.last_engine or "")

    # 遮挡帧：画面中下部被深色（衣裤）覆盖。注意管线先按 lane_crop_ratio 裁切
    # 再拉伸，暗区必须覆盖到裁切前的下部（按 240 行的 0.6 以下起），否则裁完只剩一条。
    occ = normal.copy()
    occ[60:, :] = 45
    p2 = pipe.process(occ)
    assert "OCCLUDED" in (pipe.last_engine or ""), pipe.last_engine
    # 遮挡帧走"保持上一 err"（lost-keep），但置信度必须低——不能进自动归零/被信任
    assert float(p2.lane.confidence) <= 0.4, p2.lane.confidence
