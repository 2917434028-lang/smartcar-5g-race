"""LaneFix: 兜底巡线模块（自下而上滑动窗口）—— 连续性 + 对称性 + 边界保护版"""
import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class LaneFixInfo:
    # 注意：err 带死区 8 + 限幅 ±39，与 track 的 error_px 语义不同；
    # 下游 PID 切换来源时需知道当前是 track 还是 lanefix。
    valid: bool = False
    err: float = 0.0
    center: float = -1.0
    left: float = -1.0
    right: float = -1.0
    single: bool = False


class LaneFix:
    def __init__(self, width: int, height: int, lane_width_px: float):
        self.w = width
        self.h = height
        self.lane_w = lane_width_px
        self.current_track_width = int(self.lane_w)

        self.roi_top = int(self.h * 0.45)
        self.roi_bottom = int(self.h * 0.65)

        self.min_track_width = int(self.lane_w * 0.5)
        self.max_track_width = int(self.lane_w * 1.6)

        self.alpha = 0.5
        self._last_mid = -1.0

        # P1-2：丢帧计数，防偶发一帧噪点导致冷启动
        self._lost_frames = 0
        self.MAX_LOST = 5

    def process_image(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # 新加，影响不大，可 A/B 测试
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.abs(sobelx) + np.abs(sobely)
        # 理论最大 2040，固定比例归一化，避免 convertScaleAbs 饱和截断
        grad_mag = np.clip(grad_mag * (255.0 / 2040.0), 0, 255).astype(np.uint8)

        _, binary = cv2.threshold(grad_mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary = cv2.dilate(binary, kernel, iterations=1)
        return binary

    def tracking(self, bin_image):
        mid = []
        left_found_count = 0
        right_found_count = 0

        bottom_left = -1
        bottom_right = -1

        search_start_row = self.roi_bottom
        search_end_row = self.roi_top

        for i in range(search_start_row, search_end_row, -1):
            # P0-1：第一行优先用上一帧 _last_mid 作种子
            if not mid:
                seed = int(self._last_mid) if self._last_mid > 0 else self.w // 2
            else:
                seed = int(mid[-1])

            # P0 边界保护：防止 _last_mid 越界（=w 时 bin_image[i, w] 会崩）
            # 也防止 seed 贴边导致单侧搜索范围为空
            search_center = max(5, min(seed, self.w - 5))

            left_point = -1
            right_point = -1

            for j in range(search_center, 2, -1):
                if bin_image[i, j] == 255 and bin_image[i, j - 1] == 255:
                    left_point = j
                    left_found_count += 1
                    break

            for j in range(search_center, self.w - 2):
                if bin_image[i, j] == 255 and bin_image[i, j + 1] == 255:
                    right_point = j
                    right_found_count += 1
                    break

            if i == search_start_row:
                bottom_left = left_point
                bottom_right = right_point

            if left_point != -1 and right_point != -1:
                dist = right_point - left_point
                if self.min_track_width < dist < self.max_track_width:
                    mid.append((left_point + right_point) / 2.0)
                    # P1：平滑更新，避免单行噪声让宽度跳变
                    self.current_track_width = int(
                        self.current_track_width * 0.7 + dist * 0.3
                    )
                else:
                    mid.append(mid[-1] if mid else self.w / 2.0)
            elif left_point != -1:
                mid.append(left_point + self.current_track_width / 2.0)
            elif right_point != -1:
                mid.append(right_point - self.current_track_width / 2.0)
            else:
                mid.append(mid[-1] if mid else self.w / 2.0)

        total_rows = search_start_row - search_end_row
        has_left = left_found_count > total_rows * 0.2
        has_right = right_found_count > total_rows * 0.2

        if not has_left and not has_right:
            return [], -1, -1, False, False, False

        return mid, bottom_left, bottom_right, has_left, has_right, True

    def update(self, img):
        bin_image = self.process_image(img)
        mid, raw_left, raw_right, has_left, has_right, tracking_ok = self.tracking(bin_image)

        info = LaneFixInfo()
        if not tracking_ok or not mid:
            # P1-2：连续丢失 MAX_LOST 次才清空种子
            self._lost_frames += 1
            if self._lost_frames >= self.MAX_LOST:
                self._last_mid = -1.0
            info.valid = False
            return info

        self._lost_frames = 0

        # P0-2：双线时严格几何对称，单线时用平滑中心推算
        if raw_left != -1 and raw_right != -1:
            bottom_mid = (raw_left + raw_right) / 2.0
            info.left = float(raw_left)
            info.right = float(raw_right)
            info.single = False
            if self._last_mid > 0:
                self._last_mid = self.alpha * bottom_mid + (1 - self.alpha) * self._last_mid
            else:
                self._last_mid = bottom_mid
        else:
            n = min(5, len(mid))
            bottom_mid = float(np.mean(mid[:n]))
            if self._last_mid > 0:
                bottom_mid = self.alpha * bottom_mid + (1 - self.alpha) * self._last_mid
            self._last_mid = bottom_mid

            # P2：单边推算加边界保护，防止 left/right 越界
            if raw_left != -1:
                info.left = float(raw_left)
                info.right = float(min(self.w - 1, info.left + self.current_track_width))
            elif raw_right != -1:
                info.right = float(raw_right)
                info.left = float(max(0, info.right - self.current_track_width))
            else:
                info.left = float(max(0, bottom_mid - self.current_track_width / 2.0))
                info.right = float(min(self.w - 1, bottom_mid + self.current_track_width / 2.0))
            info.single = True

        info.valid = True
        info.center = float(bottom_mid)

        raw_err = self.w / 2.0 - bottom_mid
        if abs(raw_err) < 8.0:
            raw_err = 0.0
        info.err = float(np.clip(raw_err, -39.0, 39.0))

        return info
