"""相机去畸变（可选）：把 calib.py 生成的 camera_calib.npz 用到视觉链路上。

设计要点：

* 只在**处理分辨率**（默认 320×240）上做 undistort，代价约 0.3~0.8 ms；
  720p 视频流保持原始画面，不额外吃 CPU。
* 内参按分辨率等比缩放（归一化坐标不变，畸变系数不变），所以标定在 1280×720
  做的，也能直接用于 320×240。
* 文件缺失 / 参数异常 -> 自动关闭，只告警一次，不影响主链路。
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger("undistort")


class Undistorter:
    def __init__(
        self,
        path: str,
        ref_size: Tuple[int, int] = (1280, 720),
        enabled: bool = True,
    ) -> None:
        self.enabled = False
        self.K: Optional[np.ndarray] = None
        self.dist: Optional[np.ndarray] = None
        self.ref_w, self.ref_h = int(ref_size[0]), int(ref_size[1])
        self._maps: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        if not enabled or not path:
            return
        if not os.path.exists(path):
            log.warning("标定文件不存在，跳过去畸变: %s", path)
            return
        try:
            data = np.load(path)
            K = np.asarray(data["mtx"], dtype=np.float64).reshape(3, 3)
            dist = np.asarray(data["dist"], dtype=np.float64).ravel()
            if K[0, 0] <= 0 or K[1, 1] <= 0:
                raise ValueError("焦距非法")
            self.K, self.dist = K, dist
            self.enabled = True
            log.info("已加载相机标定 %s（fx=%.1f fy=%.1f cx=%.1f cy=%.1f，%d 个畸变系数）",
                     os.path.basename(path), K[0, 0], K[1, 1], K[0, 2], K[1, 2], dist.size)
        except Exception as exc:
            log.warning("标定文件读取失败，忽略去畸变: %s", exc)

    # -------------------------------------------------------------
    def _maps_for(self, w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
        key = (w, h)
        if key not in self._maps:
            sx = w / float(self.ref_w)
            sy = h / float(self.ref_h)
            K = self.K.copy()
            K[0, 0] *= sx
            K[1, 1] *= sy
            K[0, 2] *= sx
            K[1, 2] *= sy
            map1, map2 = cv2.initUndistortRectifyMap(K, self.dist, None, K, (w, h), cv2.CV_16SC2)
            self._maps[key] = (map1, map2)
        return self._maps[key]

    def maps_for(self, w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
        """公开的重映射表（调试工具用）。"""
        return self._maps_for(w, h)

    def apply(self, image: np.ndarray) -> np.ndarray:
        if not self.enabled or image is None or image.size == 0:
            return image
        h, w = image.shape[:2]
        map1, map2 = self._maps_for(w, h)
        return cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    # -------------------------------------------------------------
    def scaled_k(self, w: int, h: int) -> Optional[np.ndarray]:
        """给标定/测距工具用：目标分辨率下的内参。"""
        if not self.enabled or self.K is None:
            return None
        K = self.K.copy()
        K[0, 0] *= w / float(self.ref_w)
        K[1, 1] *= h / float(self.ref_h)
        K[0, 2] *= w / float(self.ref_w)
        K[1, 2] *= h / float(self.ref_h)
        return K


def load_from_config(cfg: dict) -> Optional[Undistorter]:
    """按 config.yaml 的 camera 段创建；未启用返回 None。"""
    cam = cfg.get("camera", {}) or {}
    if not bool(cam.get("undistort", False)):
        return None
    path = str(cam.get("calib_file", "camera_calib.npz"))
    ref = (int(cam.get("calib_width", cam.get("capture_width", 1280))),
           int(cam.get("calib_height", cam.get("capture_height", 720))))
    und = Undistorter(path, ref_size=ref, enabled=True)
    return und if und.enabled else None
