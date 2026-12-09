import cv2
import numpy as np
import os
import time

class Config:
    video_path = "logs/xwf_record_20261111_131324.mp4"
    output_root = "logs"

    width = 320
    height = 240
    roi_top_ratio = 0.40

    # CLAHE + Canny
    clahe_clip = 2.0
    canny_low = 40
    canny_high = 120

    # Hough
    hough_threshold = 25
    hough_min_line_length = 25
    hough_max_line_gap = 15

    # 平滑
    line_alpha = 0.3
    center_alpha = 0.5
    max_lost_frames = 10

    save_interval_frames = 3

cfg = Config()

class LineModel:
    def __init__(self):
        self.valid = False
        self.slope = 0.0
        self.intercept = 0.0
        self.lost = 0

    def x_at(self, y):
        if self.slope == 0: return 0
        return (y - self.intercept) / self.slope

    def update(self, slope, intercept):
        if not self.valid:
            self.slope = slope
            self.intercept = intercept
        else:
            self.slope += cfg.line_alpha * (slope - self.slope)
            self.intercept += cfg.line_alpha * (intercept - self.intercept)
        self.valid = True
        self.lost = 0

    def miss(self):
        self.lost += 1
        if self.lost > cfg.max_lost_frames:
            self.valid = False

class Tracker:
    def __init__(self):
        self.left = LineModel()
        self.right = LineModel()
        self.center = []
        self.lane_width = cfg.width * 0.5

    def reset(self):
        self.__init__()

tracker = Tracker()

def pick_representative(candidates):
    if not candidates: return None
    candidates.sort(key=lambda l: abs(l.slope))
    return candidates[len(candidates) // 2]

def process_frame(frame, dt):
    h, w = frame.shape[:2]
    roi_top = int(h * cfg.roi_top_ratio)
    roi = frame[roi_top:h, :]

    # 1. CLAHE 强拉对比度
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)

    # 2. Canny
    blurred = cv2.GaussianBlur(gray_eq, (5, 5), 0)
    edges = cv2.Canny(blurred, cfg.canny_low, cfg.canny_high)
    kernel = np.ones((3, 3), np.uint8)
    edges_vis = cv2.dilate(edges, kernel, iterations=1)

    # 3. Hough
    lines = cv2.HoughLinesP(edges, 1, np.pi/180,
                            cfg.hough_threshold, minLineLength=cfg.hough_min_line_length,
                            maxLineGap=cfg.hough_max_line_gap)

    left_candidates = []
    right_candidates = []
    hough_debug = cv2.cvtColor(edges_vis, cv2.COLOR_GRAY2BGR)

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx = x2 - x1
            dy = y2 - y1
            if abs(dy) < 1e-6: continue
            slope = dy / dx

            # 过滤横向线
            if abs(dx) > 2.0 * abs(dy):
                continue
            if abs(slope) < 0.5:
                continue

            # 底部交点约束
            x_bottom = x1 + (h - y1) * dx / dy

            if 10 < x_bottom < w * 0.45:
                cand = LineModel()
                cand.valid = True
                cand.slope = slope
                cand.intercept = (y1 + roi_top) - slope * x1
                left_candidates.append(cand)
                cv2.line(hough_debug, (x1, y1), (x2, y2), (0, 255, 0), 1)
            elif w * 0.55 < x_bottom < w - 10:
                cand = LineModel()
                cand.valid = True
                cand.slope = slope
                cand.intercept = (y1 + roi_top) - slope * x1
                right_candidates.append(cand)
                cv2.line(hough_debug, (x1, y1), (x2, y2), (0, 255, 255), 1)

    obs_left = pick_representative(left_candidates)
    obs_right = pick_representative(right_candidates)

    if obs_left is not None:
        tracker.left.update(obs_left.slope, obs_left.intercept)
    else:
        tracker.left.miss()

    if obs_right is not None:
        tracker.right.update(obs_right.slope, obs_right.intercept)
    else:
        tracker.right.miss()

    # 计算中心线
    top = int(h * 0.45)
    bottom = int(h * 0.95)
    rows = max(1, bottom - top)

    if len(tracker.center) != rows:
        tracker.center = [w * 0.5] * rows
        tracker.lane_width = w * 0.5

    center_sum = 0.0
    width_sum = 0.0
    width_count = 0

    for y in range(top, bottom):
        left_x = tracker.left.x_at(y) if tracker.left.valid else float('nan')
        right_x = tracker.right.x_at(y) if tracker.right.valid else float('nan')

        has_left = not np.isnan(left_x)
        has_right = not np.isnan(right_x)

        idx = y - top
        center_x = tracker.center[idx]

        if has_left and has_right and right_x > left_x:
            center_x = 0.5 * (left_x + right_x)
            width_sum += right_x - left_x
            width_count += 1
        elif has_left:
            center_x = left_x + tracker.lane_width * 0.5
        elif has_right:
            center_x = right_x - tracker.lane_width * 0.5

        center_x = max(0.0, min(w, center_x))
        tracker.center[idx] += cfg.center_alpha * (center_x - tracker.center[idx])
        center_sum += tracker.center[idx]

    if width_count > 0:
        measured_width = width_sum / width_count
        if measured_width > 1.0:
            tracker.lane_width += 0.1 * (measured_width - tracker.lane_width)

    # 输出
    error = None
    both_lost = not (tracker.left.valid or tracker.right.valid)

    if not both_lost:
        error_xun = center_sum / rows - w * 0.5
        error = error_xun

        for model in [tracker.left, tracker.right]:
            if model.valid:
                for y_p in range(top, bottom, 3):
                    x_p = int(model.x_at(y_p))
                    if 0 <= x_p < w:
                        cv2.circle(frame, (x_p, y_p), 1, (0, 220, 255), -1)

        cx = int(w * 0.5 + error)
        if 0 <= cx < w:
            cv2.line(frame, (cx, top), (cx, bottom), (0, 255, 0), 2)
            cv2.putText(frame, f"Err:{error:.1f}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    else:
        cv2.putText(frame, "LOST", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

    # 🚨 修复：把单通道的 edges_vis 转成 BGR 再拼接
    edges_vis_bgr = cv2.cvtColor(edges_vis, cv2.COLOR_GRAY2BGR)
    combo = np.hstack([frame[roi_top:h, :], edges_vis_bgr, hough_debug])

    return combo, error

def main():
    if not os.path.exists(cfg.video_path):
        print("找不到视频")
        return
    tracker.reset()
    cap = cv2.VideoCapture(cfg.video_path)
    if not cap.isOpened(): return

    fps = cap.get(cv2.CAP_PROP_FPS)
    dt = 1.0 / (fps if 0 < fps <= 120 else 30.0)
    save_dir = os.path.join(cfg.output_root, "lane_clahe_hough_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(save_dir, exist_ok=True)

    total, lost = 0, 0
    print("开始测试（CLAHE + Canny + 底部交点约束）...")

    while True:
        ok, frame = cap.read()
        if not ok: break
        total += 1
        frame = cv2.resize(frame, (cfg.width, cfg.height), interpolation=cv2.INTER_AREA)

        result, error = process_frame(frame, dt)

        if error is None: lost += 1
        if total % cfg.save_interval_frames == 0:
            cv2.imwrite(os.path.join(save_dir, f"{total:06d}.jpg"), result)
        if total % 100 == 0:
            print(f"帧数:{total} 丢失:{lost}")

    cap.release()
    print(f"完成！总帧数:{total} 丢失率:{lost/total*100:.2f}%")
    print(f"结果目录: {save_dir}")

if __name__ == "__main__":
    main()
