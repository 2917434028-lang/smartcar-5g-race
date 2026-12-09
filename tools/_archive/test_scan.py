import cv2
import numpy as np
import os
import time

# ============================================================
# 1. 参数配置
# ============================================================
class Config:
    video_path = "logs/xwf_record_20261111_131324.mp4"
    output_root = "logs"

    width = 320
    height = 240

    roi_top_ratio = 0.25  # 稍微上调，过滤上方建筑

    # 白线颜色筛选
    saturation_max = 105
    lab_chroma_max = 25
    brightness_min = 100
    local_contrast_min = 5

    morph_kernel = 3

    scan_y_step = 3
    min_run_width = 1
    max_run_width = 30

    far_width_ratio = 0.15
    near_width_ratio = 0.82

    min_center_ratio = 0.25
    max_center_ratio = 0.75

    min_scan_points = 5
    fit_max_error = 8.0

    line_alpha = 0.35
    center_alpha = 0.4
    max_lost_frames = 8

    initial_lane_width_ratio = 0.45

    kp = 0.15
    kd = 0.03
    max_steering = 30.0
    max_steering_rate = 5.0

    save_interval_frames = 3

cfg = Config()

# ============================================================
# 2. 直线模型：x = a*y + b
# ============================================================
class LineModel:
    def __init__(self):
        self.valid = False
        self.a = 0.0
        self.b = 0.0
        self.lost = 0
        self.confidence = 0.0

    def x_at(self, y):
        return self.a * y + self.b

    def update(self, a, b, confidence):
        if not self.valid:
            self.a = a
            self.b = b
        else:
            alpha = cfg.line_alpha
            self.a += alpha * (a - self.a)
            self.b += alpha * (b - self.b)

        self.valid = True
        self.lost = 0
        self.confidence = confidence

    def miss(self):
        self.lost += 1
        if self.lost > cfg.max_lost_frames:
            self.valid = False
            self.confidence = 0.0

# ============================================================
# 3. 全局跟踪状态
# ============================================================
class Tracker:
    def __init__(self):
        self.left = LineModel()
        self.right = LineModel()
        self.lane_width = cfg.width * cfg.initial_lane_width_ratio
        self.center = cfg.width / 2
        self.center_valid = False
        self.lost_frames = 0
        self.last_error = 0.0
        self.derivative = 0.0
        self.steering = 0.0
        self.have_error = False

    def reset(self):
        self.__init__()

tracker = Tracker()

# ============================================================
# 4. 提取白色候选区域
# ============================================================
def extract_white_mask(roi):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)

    h, s, v = cv2.split(hsv)
    L, A, B = cv2.split(lab)

    saturation_mask = (s <= cfg.saturation_max)

    chroma = np.sqrt(
        (A.astype(np.float32) - 128) ** 2 +
        (B.astype(np.float32) - 128) ** 2
    )
    chroma_mask = chroma < cfg.lab_chroma_max

    local_mean = cv2.GaussianBlur(L.astype(np.float32), (31, 31), 0)
    contrast = L.astype(np.float32) - local_mean
    brightness_mask = (L >= cfg.brightness_min) & (contrast >= cfg.local_contrast_min)

    mask = (saturation_mask & chroma_mask & brightness_mask).astype(np.uint8) * 255

    kernel = np.ones((cfg.morph_kernel, cfg.morph_kernel), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask

# ============================================================
# 5. Canny 边缘图
# ============================================================
def extract_edges(roi, mask):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 35, 110)
    filtered = cv2.bitwise_and(edges, mask)
    return edges, filtered

# ============================================================
# 6. 获取每一行的白色连续区域
# ============================================================
def get_runs(binary_row):
    indices = np.where(binary_row > 0)[0]
    if len(indices) == 0: return []

    groups = []
    start = indices[0]
    previous = indices[0]

    for x in indices[1:]:
        if x > previous + 1:
            groups.append((start, previous))
            start = x
        previous = x
    groups.append((start, previous))

    result = []
    for x1, x2 in groups:
        width = x2 - x1 + 1
        if cfg.min_run_width <= width <= cfg.max_run_width:
            center = (x1 + x2) * 0.5
            result.append((center, width))
    return result

# ============================================================
# 7. 估算该行应该有多宽的跑道
# ============================================================
def expected_lane_width(y, roi_height, image_width):
    t = y / max(roi_height - 1, 1)
    t = np.clip(t, 0.0, 1.0)
    far_width = image_width * cfg.far_width_ratio
    near_width = image_width * cfg.near_width_ratio
    return far_width + (near_width - far_width) * t

# ============================================================
# 8. 每一行寻找左右白线
# ============================================================
def scan_lane(mask):
    h, w = mask.shape
    left_points = []
    right_points = []
    scan_debug = np.zeros((h, w, 3), dtype=np.uint8)

    for y in range(0, h, cfg.scan_y_step):
        runs = get_runs(mask[y])
        if len(runs) < 2: continue

        expected_width = expected_lane_width(y, h, w)
        best_pair = None
        best_score = float("inf")

        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                lx, lw = runs[i]
                rx, rw = runs[j]
                width = rx - lx
                if width <= 0: continue

                width_error = abs(width - expected_width) / max(expected_width, 1.0)
                if width_error > 0.75: continue

                center = (lx + rx) * 0.5
                if not (w * cfg.min_center_ratio < center < w * cfg.max_center_ratio): continue
                if lw > cfg.max_run_width or rw > cfg.max_run_width: continue

                score = width_error + abs(center - w * 0.5) / w * 0.15

                if score < best_score:
                    best_score = score
                    best_pair = (lx, rx)

        if best_pair is None: continue

        lx, rx = best_pair
        left_points.append((lx, y))
        right_points.append((rx, y))

        cv2.circle(scan_debug, (int(lx), y), 2, (0, 255, 255), -1)
        cv2.circle(scan_debug, (int(rx), y), 2, (0, 255, 255), -1)

    return (
        np.array(left_points, dtype=np.float32),
        np.array(right_points, dtype=np.float32),
        scan_debug
    )

# ============================================================
# 9. 鲁棒直线拟合
# ============================================================
def fit_line(points):
    if points is None or len(points) < cfg.min_scan_points:
        return None

    x = points[:, 0]
    y = points[:, 1]

    a, b = np.polyfit(y, x, 1)
    predicted = a * y + b
    errors = np.abs(x - predicted)

    inliers = errors < cfg.fit_max_error
    if np.count_nonzero(inliers) < cfg.min_scan_points:
        return None

    a, b = np.polyfit(y[inliers], x[inliers], 1)
    confidence = np.count_nonzero(inliers) / max(len(points), 1)

    return float(a), float(b), float(confidence)

# ============================================================
# 10. 左右边界几何校验
# ============================================================
def validate_pair(left_fit, right_fit, h, w):
    if left_fit is None or right_fit is None: return False

    la, lb, _ = left_fit
    ra, rb, _ = right_fit

    far_y = int(h * 0.25)
    near_y = int(h * 0.90)

    left_far = la * far_y + lb
    right_far = ra * far_y + rb

    left_near = la * near_y + lb
    right_near = ra * near_y + rb

    far_width = right_far - left_far
    near_width = right_near - left_near

    if far_width <= 0 or near_width <= 0: return False
    if near_width < w * 0.25: return False
    if near_width > w * cfg.near_width_ratio * 1.5: return False
    if far_width > near_width * 1.2: return False
    if near_width < far_width: return False

    return True

# ============================================================
# 11. 更新跟踪状态
# ============================================================
def update_tracker(left_fit, right_fit, h, w):
    pair_valid = validate_pair(left_fit, right_fit, h, w)

    if pair_valid:
        la, lb, lc = left_fit
        ra, rb, rc = right_fit
        tracker.left.update(la, lb, lc)
        tracker.right.update(ra, rb, rc)

        near_y = int(h * 0.90)
        measured_width = tracker.right.x_at(near_y) - tracker.left.x_at(near_y)
        if measured_width > 0:
            tracker.lane_width += 0.12 * (measured_width - tracker.lane_width)

        tracker.lost_frames = 0
        return

    if left_fit is None:
        tracker.left.miss()
    else:
        la, lb, lc = left_fit
        tracker.left.update(la, lb, lc)

    if right_fit is None:
        tracker.right.miss()
    else:
        ra, rb, rc = right_fit
        tracker.right.update(ra, rb, rc)

    tracker.lost_frames += 1

# ============================================================
# 12. 计算跑道中心
# ============================================================
def calculate_center(h, w):
    look_y = int(h * 0.75)
    left_ok = tracker.left.valid
    right_ok = tracker.right.valid

    if left_ok and right_ok:
        lx = tracker.left.x_at(look_y)
        rx = tracker.right.x_at(look_y)
        if rx <= lx: return None
        center = (lx + rx) * 0.5
    elif left_ok:
        lx = tracker.left.x_at(look_y)
        center = lx + tracker.lane_width * 0.5
    elif right_ok:
        rx = tracker.right.x_at(look_y)
        center = rx - tracker.lane_width * 0.5
    else:
        return None

    center = float(np.clip(center, 0, w - 1))

    if not tracker.center_valid:
        tracker.center = center
        tracker.center_valid = True
    else:
        tracker.center += cfg.center_alpha * (center - tracker.center)

    return tracker.center

# ============================================================
# 13. 离线 PD 计算
# ============================================================
def update_pd(error, dt):
    if error is None:
        tracker.have_error = False
        tracker.steering *= 0.85
        return tracker.steering

    dt = max(0.001, min(dt, 0.2))
    derivative = 0.0

    if tracker.have_error:
        raw = (error - tracker.last_error) / dt
        tracker.derivative += 0.25 * (raw - tracker.derivative)
        derivative = tracker.derivative

    tracker.last_error = error
    tracker.have_error = True

    target = -(cfg.kp * error + cfg.kd * derivative)
    target = np.clip(target, -cfg.max_steering, cfg.max_steering)
    step = np.clip(target - tracker.steering, -cfg.max_steering_rate, cfg.max_steering_rate)
    tracker.steering += step

    return tracker.steering

# ============================================================
# 14. 绘制检测线
# ============================================================
def draw_line(image, model, color):
    if not model.valid: return
    h = image.shape[0]
    for y in range(0, h, 2):
        x = int(model.x_at(y))
        if 0 <= x < image.shape[1]:
            cv2.circle(image, (x, y), 1, color, -1)

# ============================================================
# 15. 单帧处理
# ============================================================
def process_frame(frame, dt):
    h, w = frame.shape[:2]
    roi_top = int(h * cfg.roi_top_ratio)
    roi = frame[roi_top:, :]

    mask = extract_white_mask(roi)
    raw_edges, filtered_edges = extract_edges(roi, mask)
    left_points, right_points, scan_debug = scan_lane(mask)

    left_fit = fit_line(left_points)
    right_fit = fit_line(right_points)

    # 坐标转换回原图
    if left_fit is not None:
        a, b, c = left_fit
        left_fit = (a, b - a * roi_top, c)
    if right_fit is not None:
        a, b, c = right_fit
        right_fit = (a, b - a * roi_top, c)

    update_tracker(left_fit, right_fit, h, w)
    center = calculate_center(h, w)
    error = None if center is None else center - w * 0.5
    steering = update_pd(error, dt)

    vis = frame.copy()
    draw_line(vis, tracker.left, (0, 220, 255))
    draw_line(vis, tracker.right, (0, 220, 255))

    look_y = int(h * 0.75)
    cv2.line(vis, (w // 2, look_y), (w // 2, h - 1), (255, 0, 0), 1)
    if center is not None:
        cv2.line(vis, (int(center), look_y), (int(center), h - 1), (0, 255, 0), 2)

    if tracker.left.valid and tracker.right.valid:
        status, status_color = "BOTH LINES", (0, 255, 0)
    elif tracker.left.valid or tracker.right.valid:
        status, status_color = "ONE LINE", (0, 200, 255)
    else:
        status, status_color = "LOST", (0, 0, 255)

    mask_ratio = np.count_nonzero(mask) / max(mask.size, 1)

    cv2.putText(vis, status, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 1)
    cv2.putText(vis, f"Mask: {mask_ratio:.3f}", (5, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(vis, f"Error: {error:.1f}" if error is not None else "Error: LOST", (5, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(vis, f"Steer: {steering:.1f}", (5, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    edge_vis = cv2.cvtColor(filtered_edges, cv2.COLOR_GRAY2BGR)
    scan_vis = scan_debug.copy()

    panel1 = vis[roi_top:, :]
    combo = np.hstack([panel1, mask_vis, edge_vis, scan_vis])

    return combo, error, mask_ratio, status

# ============================================================
# 16. 主程序
# ============================================================
def main():
    if not os.path.exists(cfg.video_path):
        print("找不到视频:", cfg.video_path)
        return

    tracker.reset()
    cap = cv2.VideoCapture(cfg.video_path)
    if not cap.isOpened():
        print("视频打开失败")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 120: fps = 30.0
    dt = 1.0 / fps

    save_dir = os.path.join(cfg.output_root, "lane_scan_test_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(save_dir, exist_ok=True)

    total, lost_count, both_count, one_count, mask_sum = 0, 0, 0, 0, 0.0

    print("=" * 55)
    print("红色跑道双白线巡线测试")
    print("视频:", cfg.video_path)
    print("=" * 55)

    while True:
        ok, frame = cap.read()
        if not ok: break
        total += 1
        frame = cv2.resize(frame, (cfg.width, cfg.height), interpolation=cv2.INTER_AREA)
        result, error, mask_ratio, status = process_frame(frame, dt)

        mask_sum += mask_ratio
        if status == "LOST": lost_count += 1
        elif status == "ONE LINE": one_count += 1
        else: both_count += 1

        if total % cfg.save_interval_frames == 0:
            cv2.imwrite(os.path.join(save_dir, f"{total:06d}.jpg"), result)

        if total % 100 == 0:
            print(f"帧数:{total} 双线:{both_count} 单线:{one_count} 丢线:{lost_count} Mask:{mask_ratio:.3f}")

    cap.release()

    print("\n========== 测试统计 ==========")
    print("总帧数:", total)
    if total > 0:
        print("双线检测率:", f"{both_count / total * 100:.2f}%")
        print("单线检测率:", f"{one_count / total * 100:.2f}%")
        print("丢线率:", f"{lost_count / total * 100:.2f}%")
        print("平均 Mask 比例:", f"{mask_sum / total:.4f}")
    print("结果目录:", save_dir)
    print("================================")

if __name__ == "__main__":
    main()
