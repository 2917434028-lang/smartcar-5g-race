"""车道宽度的门禁（2026-11-18，被视频实测纠正过两次，别照旧结论改）。

时间线，很重要：
  · 15:38 我看到 `hw` 从 115 掉到 71，以为"宽度塌了"，于是把
    `min_lane_width_px` 提到 175、学习门提到 0.80 —— **这是错的**。
  · 15:53 下载录像逐帧量：这条赛道**真跨度就是 136~168px（hw 68~84）**，
    配置里的 115（全宽 230）是旧场地的标定。175 的门把所有真实帧全否掉，
    结果 `_limit_hist` 永远为空 -> 横向安全上限算成 0px ->
    日志 `【横向限幅】横移 -55 -> -0px`，避障偏置被整个清零。

现在的契约：
1. `min_lane_width_px=120`：只挡"半个车道"（<120px）的明显错配，真值 150 放行
2. 学习采样只认**真双线**引擎（`HOUGH_DOUBLE`）：单线补全的结果是用 hw 补出来的，
   拿它采样等于"用学到的值验证学到的值"，才会自我固化
3. `_lane_half_width()` 出口钳在 0.55~1.35 倍配置值：极端值（30 / 260）钳住，
   但实测的 68~84 必须原样放行
"""

from __future__ import annotations

import pytest

yaml = pytest.importorskip("yaml")

from common import LaneInfo  # noqa: E402
from vision.pipeline import VisionPipeline  # noqa: E402

CFG = yaml.safe_load(open("config.yaml", encoding="utf-8"))
BASE_HW = float(CFG["control"]["lane_half_width_px"])   # 115


def _pipe(**vision_over) -> VisionPipeline:
    v = dict(CFG.get("camera") or {})
    v["width"], v["height"] = 320, 240
    v["lane_half_width_px"] = BASE_HW
    v.update(CFG.get("vision") or {})
    v.update(vision_over)
    return VisionPipeline(v)


def test_real_half_width_is_not_clamped_away():
    """实测 hw 68~84（本赛道真值，探测行口径）必须原样放行，不能被钳到配置值附近。"""
    p = _pipe()
    for hw in (68.0, 75.0, 84.0):
        p.learned_half_width = hw
        got = p._lane_half_width()
        assert abs(got - hw) < 0.01, f"实测 hw={hw} 被改成了 {got}"


def test_absurd_half_width_is_clamped():
    """真正离谱的值（半个车身 / 跨两条道）才钳。"""
    p = _pipe()
    p.learned_half_width = 30.0
    assert p._lane_half_width() >= 0.55 * BASE_HW - 0.01, p._lane_half_width()
    p.learned_half_width = 260.0
    assert p._lane_half_width() <= 1.35 * BASE_HW + 0.01, p._lane_half_width()


def test_half_width_clamped_upward_too():
    """学到大得离谱（跨两条道）时也要钳住。"""
    p = _pipe()
    p.learned_half_width = 260.0
    got = p._lane_half_width()
    assert got <= 1.35 * BASE_HW + 0.01, f"应钳到 {1.35*BASE_HW:.1f}，实际 {got}"


def test_normal_half_width_passes_through():
    p = _pipe()
    p.learned_half_width = BASE_HW
    assert abs(p._lane_half_width() - BASE_HW) < 0.01


def test_single_line_completion_does_not_feed_width_learning():
    """单线补全（STABLE_SINGLE/PRED）的宽度是拿 hw 补出来的，不能再喂回学习。

    否则就是"用学到的值验证学到的值"，一旦塌了就永远回不来。
    """
    p = _pipe()
    p.learned_half_width = 71.0
    info = LaneInfo(valid=True, left_px=100.0, right_px=246.0,
                    error_px=0.0, confidence=0.95)
    for eng in ("STABLE_SINGLE", "PRED", "FUSED_HOUGH"):
        p.width_hist.clear()
        p.last_engine = eng
        for _ in range(30):
            p._update_lane_width(info)
        assert len(p.width_hist) == 0, f"{eng} 不该产生宽度样本: {list(p.width_hist)}"


def test_real_track_width_is_learned():
    """本赛道实测全宽 147~168px，必须能学进去（否则 hw 永远停在配置的 115）。"""
    p = _pipe()
    p.last_engine = "HOUGH_DOUBLE"
    p.width_hist.clear()
    for w in (147.0, 152.0, 168.0):
        info = LaneInfo(valid=True, left_px=40.0, right_px=40.0 + w,
                        error_px=0.0, confidence=0.95)
        for _ in range(10):
            p._update_lane_width(info)
    assert len(p.width_hist) >= 8, len(p.width_hist)
    assert 70.0 < p.learned_half_width < 90.0, p.learned_half_width


def test_half_lane_pair_is_rejected():
    """全宽 40px（半个车道都不到）明显是错配，不能学。

    ⚠ 2026-11-19 重标定后全宽 86px 是真值，[50,116] 内的跨度都合法，
    不能再用旧基准下"100px=错配"的预期。
    """
    p = _pipe()
    p.last_engine = "HOUGH_DOUBLE"
    p.width_hist.clear()
    info = LaneInfo(valid=True, left_px=90.0, right_px=130.0,   # 全宽 40
                    error_px=0.0, confidence=0.95)
    for _ in range(30):
        p._update_lane_width(info)
    assert len(p.width_hist) == 0, f"40px 不该被学进去: {list(p.width_hist)}"


def test_wide_track_is_also_learned():
    """万一换到宽道（230px），也不能拒。"""
    p = _pipe()
    p.last_engine = "HOUGH_DOUBLE"
    p.width_hist.clear()
    info = LaneInfo(valid=True, left_px=45.0, right_px=275.0,   # 全宽 230
                    error_px=0.0, confidence=0.95)
    for _ in range(20):
        p._update_lane_width(info)
    assert len(p.width_hist) >= 8, len(p.width_hist)
    assert 110.0 < p.learned_half_width < 120.0, p.learned_half_width


def test_config_gates_do_not_reject_real_track():
    """配置里的门必须比本赛道实测全宽（147px）**更松**，否则真帧全被判误配。

    15:53 的教训：175 的门把真实帧全否掉 -> `_limit_hist` 永远空 ->
    横向安全上限算成 0 -> 避障偏置被清零（日志 `横移 -55 -> -0px`）。
    """
    REAL_W = 147.0
    for key, sec in (("min_lane_width_px", "control"),
                     ("cone_wide_min_px", "mission"),
                     ("cone_bias_min_width_px", "mission")):
        v = float(CFG[sec][key])
        assert v < REAL_W, f"{sec}.{key}={v} 会把本赛道真实的 {REAL_W}px 判成误配"
