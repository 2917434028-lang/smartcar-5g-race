"""GPS 辅助：开局检测 + 停车区距离 + 起点侧判定 + 越界保护。

设计原则：**没有 GPS 也能跑，GPS 只是补充。**

* 开局 `lock_timeout_sec` 内拿到定位 -> 锁定参考点，开始提供辅助；
* 超时还没定位、或模块没接、或 config 里 `enable: false`
  -> `available` 永远为 False，所有 GPS 判定被状态机旁路，行为与原来完全一致；
* 任何一次判定都先看 `available`，缺数据一律"当作没有这条约束"，
  绝不能因为 GPS 抖动误触发刹车。

提供三件事（对应 GPS 用途文档的用法 1/2/3）：
1. 越界保护：车跑出赛道边界多边形 -> 刹车（需连续越界一段时间，防 GPS 抖动）
2. 停车区距离：离停车区还有多远 -> 决定什么时候开始找蓝色挡板
3. 起点侧判定：起点在跑道左半还是右半 -> 对应规则里"左上 / 右上"两套布局
"""

from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

from common import GpsInfo

log = logging.getLogger("gps")

EARTH_R = 6371000.0


def dist_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """两点水平距离（米）。小范围（操场尺度）等距圆柱近似足够。"""
    p = math.pi / 180.0
    dx = (lon2 - lon1) * p * math.cos((lat1 + lat2) / 2 * p)
    dy = (lat2 - lat1) * p
    return EARTH_R * math.hypot(dx, dy)


def point_in_polygon(lon: float, lat: float, poly: List[Tuple[float, float]]) -> bool:
    """射线法判断点是否在闭合多边形内。poly = [(lon, lat), ...]"""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > lat) != (y2 > lat):
            xin = x1 + (lat - y1) * (x2 - x1) / (y2 - y1)
            if lon < xin:
                inside = not inside
    return inside


def _f(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


class GpsHelper:
    """把 ImuState 里的 GPS 字段整理成状态机可直接用的 GpsInfo。"""

    def __init__(self, cfg: Optional[dict] = None) -> None:
        c = cfg or {}
        self.enable = bool(c.get("enable", True))
        self.lock_timeout_sec = _f(c.get("lock_timeout_sec"), 20.0)

        # 停车区参考点（标定后写入 config）
        self.park_lon = _f(c.get("park_lon"))
        self.park_lat = _f(c.get("park_lat"))
        # 离停车区多近才进入"找挡板"模式
        self.park_approach_m = _f(c.get("park_approach_m"), 15.0)

        # 跑道边界多边形（留空 = 不做越界保护）
        raw = c.get("boundary") or []
        self.boundary: List[Tuple[float, float]] = []
        for pt in raw:
            try:
                self.boundary.append((float(pt[0]), float(pt[1])))
            except (TypeError, ValueError, IndexError):
                continue
        # 边界外扩多少米算越界（GPS 抖动 1~3 m，要留余量）
        self.boundary_margin_m = _f(c.get("boundary_margin_m"), 3.0)

        # 跑道中心经度：用来判断起点在左半还是右半
        self.center_lon = _f(c.get("center_lon"))
        # 期望侧（"left"/"right"/""），只用于提醒，不影响行驶
        self.expect_side = str(c.get("expect_side", "") or "").strip().lower()

        self.available = False
        self._locked = False
        self._t0 = 0.0
        self._ref: Optional[Tuple[float, float]] = None
        self._park_ref: Optional[Tuple[float, float]] = None
        self._side = 0
        self._warned = False

    # ------------------------------------------------------------ 内部
    def _lock(self, lon: float, lat: float) -> None:
        self._locked = True
        self.available = True
        self._ref = (lon, lat)
        self._park_ref = (self.park_lon, self.park_lat) if self.park_lon != 0.0 or self.park_lat != 0.0 else None
        if self.center_lon != 0.0:
            self._side = -1 if lon < self.center_lon else 1
        log.info(
            "GPS 已锁定：起点 %.7f, %.7f%s",
            lon, lat,
            f"，起点侧 {'左' if self._side < 0 else '右'}" if self._side else "",
        )
        if self.expect_side in ("left", "right"):
            want = -1 if self.expect_side == "left" else 1
            if self._side and self._side != want:
                log.warning("起点在%s，与期望的 %s 不一致，检查是否走错赛道",
                            "左" if self._side < 0 else "右", self.expect_side)

    def _shrink_boundary(self) -> List[Tuple[float, float]]:
        """把多边形朝内缩 margin 米：GPS 抖动时不至于一出门就判越界。

        做法：把每个点朝多边形质心方向移动 margin 米。
        """
        if self.boundary_margin_m <= 0 or not self.boundary:
            return self.boundary
        cx = sum(p[0] for p in self.boundary) / len(self.boundary)
        cy = sum(p[1] for p in self.boundary) / len(self.boundary)
        out = []
        for lon, lat in self.boundary:
            d = dist_m(cx, cy, lon, lat)
            if d <= self.boundary_margin_m:
                out.append((lon, lat))
                continue
            k = (d - self.boundary_margin_m) / d
            out.append((cx + (lon - cx) * k, cy + (lat - cy) * k))
        return out

    # ------------------------------------------------------------ 对外
    def update(self, st, now: float) -> GpsInfo:
        """喂入一帧 ImuState，返回本帧的 GPS 辅助信息。"""
        info = GpsInfo()
        if not self.enable or st is None:
            return info

        if not getattr(st, "fix", False):
            if not self._locked:
                if self._t0 <= 0.0:
                    self._t0 = now
                elif (now - self._t0) > self.lock_timeout_sec:
                    self.enable = False
                    self.available = False
                    log.warning(
                        "GPS %.0f s 仍未定位，关闭 GPS 辅助（其余功能不受影响）",
                        self.lock_timeout_sec,
                    )
            return info

        lon = _f(getattr(st, "lon"))
        lat = _f(getattr(st, "lat"))
        if lon == 0.0 and lat == 0.0:
            return info

        if not self._locked:
            self._lock(lon, lat)

        info.available = True
        info.fix = True
        info.lon = lon
        info.lat = lat
        info.speed_mps = _f(getattr(st, "speed_mps"))
        info.heading = _f(getattr(st, "heading"))
        info.side = self._side

        if self._park_ref is not None:
            info.dist_to_park_m = dist_m(lon, lat, self._park_ref[0], self._park_ref[1])

        if len(self.boundary) >= 3:
            info.boundary_valid = True
            info.in_boundary = point_in_polygon(lon, lat, self._shrink_boundary())
            if not info.in_boundary and not self._warned:
                self._warned = True
                log.warning("GPS 检测到车已驶出赛道边界")

        return info
