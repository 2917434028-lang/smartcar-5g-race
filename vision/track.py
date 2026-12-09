"""巡线检测：分层滑动窗口峰值 + 平滑 + 死区防抖（抗红底反光最强版）。"""

from __future__ import annotations
import cv2
import numpy as np
from common import LaneInfo

class TrackDetector:
    def __init__(self, width: int, height: int, **kwargs):
        self.w = width
        self.h = height
        # 巡线只看画面下方 18% 到底部
        self.roi_y_top = int(height * 0.18)
        
        # 初始基准线：以标定半宽为参考（2026-11-19 重标定）。
        # 旧版写死 0.3w/0.7w（=96/224），是"全宽 230"旧几何的假设；车道=相邻
        # 两条白线（全宽 86px）时真线在 117/203 附近，旧基准+±40 搜索窗够不着。
        # kwargs 里没传 lane_half_width_px 时退回旧行为，老调用不受影响。
        self.cx = width // 2
        _hw = float(kwargs.get("lane_half_width_px", 0.0))
        if _hw > 0:
            self.left_base = self.cx - _hw
            self.right_base = self.cx + _hw
        else:
            self.left_base = width * 0.3
            self.right_base = width * 0.7
        
        # 针对 320x240 分辨率微调参数
        self.alpha = 0.15       # 平滑系数：越小越稳
        self.deadband = 3       # 死区像素：中心点变化小于 3 像素就不动
        self.search_margin = 40 # 每层滑动窗口搜索范围（320宽下，40比较合适）
        self.bands = 5          # 分 5 层扫描

        self.last_valid = False
        self.last_left = int(self.left_base)
        self.last_right = int(self.right_base)

    def _find_peak(self, thresh_roi, base_x, y_start, y_end):
        """在指定高度区间，寻找基准线附近的白点峰值"""
        band = thresh_roi[y_start:y_end, :]
        col_sum = np.sum(band, axis=0) / 255.0
        
        x_min = max(0, int(base_x - self.search_margin))
        x_max = min(self.w, int(base_x + self.search_margin))
        
        if x_max <= x_min: return None
            
        local_sum = col_sum[x_min:x_max]
        if np.max(local_sum) > 1.5: # 这一列至少有少量白点
            return x_min + np.argmax(local_sum)
        return None

    def detect(self, image: np.ndarray) -> LaneInfo:
        if image is None or image.size == 0:
            return LaneInfo(valid=False)

        # 1. 纯二值化（针对红底白线，灰度 150 足够干掉红底）
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

        # 2. 裁掉顶部
        roi = thresh[self.roi_y_top:, :]
        band_h = roi.shape[0] // self.bands

        left_pts = []
        right_pts = []
        
        temp_left_base = self.left_base
        temp_right_base = self.right_base
        
        # 3. 分层扫描
        for i in range(self.bands):
            y_end = roi.shape[0] - i * band_h
            y_start = y_end - band_h
            
            lx = self._find_peak(roi, temp_left_base, y_start, y_end)
            rx = self._find_peak(roi, temp_right_base, y_start, y_end)
            
            if lx is not None:
                left_pts.append(lx)
                temp_left_base = lx 
            if rx is not None:
                right_pts.append(rx)
                temp_right_base = rx
                
        new_left = np.mean(left_pts) if left_pts else None
        new_right = np.mean(right_pts) if right_pts else None
        
        valid = False
        
        # 4. 基础记忆更新与平滑
        if new_left is not None:
            self.left_base = 0.2 * new_left + 0.8 * self.left_base
            valid = True
        if new_right is not None:
            self.right_base = 0.2 * new_right + 0.8 * self.right_base
            valid = True
            
        # 5. 死区过滤防抖
        if valid:
            target_cx = int((self.left_base + self.right_base) / 2)
            if abs(target_cx - self.cx) > self.deadband:
                self.cx = int(self.alpha * target_cx + (1 - self.alpha) * self.cx)
            # 更新输出边界
            self.last_left = int(self.left_base)
            self.last_right = int(self.right_base)
        
        # 若连续丢线，则弱化置信度
        if not valid:
            self.last_valid = False
            return LaneInfo(valid=False)
            
        self.last_valid = True
        
        # 6. 组装 LaneInfo（与 common.LaneInfo 一致：误差 = 画面中心 - 车道中心，
        #    正值 = 车偏右 -> 左打舵）。旧版写反，单独跑这个检测器会正反馈冲出赛道。
        error_px = (self.w / 2.0) - self.cx
        
        return LaneInfo(
            valid=True,
            error_px=float(error_px),
            confidence=1.0,
            center_px=float(self.cx),
            left_px=float(self.last_left),
            right_px=float(self.last_right)
        )
# ===================== PATCH: 过曝自适应 + 基准塌陷自愈 =====================
# 现场问题（run_video_20261108_111712.mp4 实测）：
#   地面灰度中位数 148~174，而 white_v=150 -> 整幅地面被判成"白"，
#   lane valid = 0%，画面上一直 LANE LOST；即使阈值凑对，左右基准也会
#   塌到同一条线上（gap 从 190 一路掉到 0 后卡死在 271），永远不再重播种。
# 本补丁在调用原算法前后各加一层，不改算法本身，幂等（重复贴只生效一次）。
import numpy as _np
import cv2 as _cv2

_PURE_EXPO_FIX = True


def _expo_stretch(image):
    """把 ROI 的灰度对比拉回正常区间：地面 -> 60 左右，白线 -> 190~210。
    过曝/逆光/欠曝都靠这一层归一化，白线阈值 white_v=150 因此仍然有效。"""
    if image is None or image.size == 0:
        return image
    g = _cv2.cvtColor(image, _cv2.COLOR_BGR2GRAY)
    h = g.shape[0]
    roi = g[int(h * 0.18):, :]
    if roi.size == 0:
        return image
    lo = float(_np.median(roi))
    hi = float(_np.percentile(roi, 99))
    if hi - lo < 25.0:          # 画面里几乎没有白线（纯地面），不放大噪点
        return image
    k = 140.0 / (hi - lo)
    k = min(max(k, 0.6), 3.0)
    g2 = _np.clip((g.astype(_np.float32) - lo) * k + 60.0, 0, 255).astype(_np.uint8)
    return _cv2.cvtColor(g2, _cv2.COLOR_GRAY2BGR)


def _install_pure_fix():
    import logging as _lg
    _log = _lg.getLogger("vision.track.patch")
    touched = []
    for cls in list(globals().values()):
        if not isinstance(cls, type) or not hasattr(cls, "detect_pure"):
            continue
        if getattr(cls, "_pure_fix_on", False):
            touched.append(cls.__name__)
            continue
        orig = cls.detect_pure

        def wrapper(self, image, *a, **kw):
            try:
                img = _expo_stretch(image)
            except Exception:
                img = image
            out = orig(self, img, *a, **kw)
            # 基准塌陷自愈：左右基准靠近到一条线就清空，下帧从脚下车道重播种
            try:
                l = float(getattr(self, "_pure_l", -1.0))
                r = float(getattr(self, "_pure_r", -1.0))
                w = float(getattr(self, "lane_width_px", 192.0))
                n = int(getattr(self, "_pure_collapse", 0))
                if l >= 0 and r >= 0 and (r - l) < w * 0.35:
                    n += 1
                    if n >= 3:
                        self._pure_l = -1.0
                        self._pure_r = -1.0
                        self._pure_miss = 0
                        n = 0
                else:
                    n = 0
                self._pure_collapse = n
            except Exception:
                pass
            return out

        cls.detect_pure = wrapper
        cls._pure_fix_on = True
        touched.append(cls.__name__)
    _log.info("PATCH pure expo/collapse 已安装: %s", touched or "无 detect_pure")
    return touched


_install_pure_fix()
# ===================== PATCH END =====================
