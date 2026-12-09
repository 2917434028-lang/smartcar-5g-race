"""调参可视化：把 ROI、车道中线、检测框和 HUD 画到帧上（只用于日志，不参与控制）。"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from common import Perception
from vision.lane import ROI_TOP_RATIO

_COLORS = {
    "cone_red": (0, 80, 255),
    "cone_blue": (255, 140, 0),
    "crosswalk": (0, 255, 255),
    "barrier": (255, 0, 255),
    "signal_red": (0, 0, 255),
    "signal_green": (0, 220, 0),
    "sign_a": (255, 200, 0),
    "sign_b": (255, 120, 0),
    "arrow_left": (0, 200, 255),
    "arrow_right": (0, 200, 255),
}


def _color(label: str):
    for key, col in _COLORS.items():
        if label.startswith(key):
            return col
    return (200, 200, 200)


def render(
    image: np.ndarray,
    perception: Optional[Perception],
    hud: str = "",
    fps: float = 0.0,
) -> np.ndarray:
    """在 320×240 处理帧上叠加调试图，返回新图（不修改输入）。"""
    if image is None:
        return np.zeros((240, 320, 3), np.uint8)
    canvas = image.copy()
    h, w = canvas.shape[:2]

    y_roi = int(round(ROI_TOP_RATIO * h))
    cv2.line(canvas, (0, y_roi), (w, y_roi), (0, 255, 0), 1)
    cv2.line(canvas, (w // 2, y_roi), (w // 2, h), (0, 255, 0), 1)
    cv2.putText(canvas, "ROI", (2, max(10, y_roi - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1, cv2.LINE_AA)

    if perception is not None:
        lane = perception.lane
        if lane.valid:
            cx = int(max(0, min(w - 1, lane.center_px)))
            cv2.line(canvas, (cx, y_roi), (cx, h - 1), (255, 255, 0), 1)
            for px, col in ((lane.left_px, (0, 255, 255)), (lane.right_px, (255, 0, 255))):
                if 0 <= px < w:
                    cv2.line(canvas, (int(px), y_roi), (int(px), h - 1), col, 1)
            cv2.putText(canvas, f"err={lane.error_px:+.0f} conf={lane.confidence:.2f}",
                        (2, h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1, cv2.LINE_AA)

        for label, det in perception.detections.items():
            x0 = int((det.cx - det.w / 2) * w)
            y0 = int((det.cy - det.h / 2) * h)
            x1 = int((det.cx + det.w / 2) * w)
            y1 = int((det.cy + det.h / 2) * h)
            col = _color(label)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), col, 1)
            txt = f"{label}"
            if det.distance_m > 0:
                txt += f" {det.distance_m:.1f}m"
            cv2.putText(canvas, txt, (x0, max(8, y0 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, col, 1, cv2.LINE_AA)

        if perception.signal.state != "unknown":
            cv2.putText(canvas, f"SIG:{perception.signal.state}", (2, 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)

    if hud:
        cv2.putText(canvas, hud, (2, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 1, cv2.LINE_AA)
    if fps > 0:
        cv2.putText(canvas, f"{fps:.1f}fps", (w - 52, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (200, 255, 200), 1, cv2.LINE_AA)
    return canvas
