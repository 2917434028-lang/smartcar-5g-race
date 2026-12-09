import cv2
import numpy as np
import os
import time
import math

# ============================================================
# 1. 配置
# ============================================================
class Config:
    video_path = "logs/xwf_record_20261111_131324.mp4"
    output_root = "logs"

    width = 320
    height = 240

    # 视野裁剪
    roi_top_ratio = 0.25

    # RANSAC 参数
    ransac_iterations = 160
    ransac_distance = 3.0
    min_inliers = 15
    min_line_y_span = 25
    max_models_per_side = 4

    # x = a*y+b 斜率限制
    max_abs_a = 0.65

    # 跑道宽度约束
    min_lane_width_ratio = 0.25
    max_lane_width_ratio = 0.95
    initial_lane_width_ratio = 0.55

    # 近处、远处参考位置
    near_y_ratio = 0.88
    far_y_ratio = 0.40

    # 平滑
    line_alpha = 0.35
    center_alpha = 0.45
    lane_width_alpha = 0.12

    # 丢线保护
    max_lost_frames = 5

    # PD 参数（仅供离线观察）
    kp = 0.15
    kd = 0.05
    max_steering = 30.0
    max_steering_rate = 5.0
    save_interval = 0.10

cfg = Config()

# ============================================================
# 2. 线模型 x = a*y+b
# ============================================================
class LineModel:
    def __init__(self, a=0.0, b=0.0, score=0.0):
        self.valid = False
        self.a = a
        self.b = b
        self.score = score
        self.lost = 0

    def x_at(self, y):
        return self.a * y + self.b

    def update(self, other):
        if other is None or not other.valid:
            self.miss()
            return

        if not self.valid:
            self.a = other.a
            self.b = other.b
        else:
            alpha = cfg.line_alpha
            self.a += alpha * (other.a - self.a)
            self.b += alpha * (other.b - self.b)

        self.valid = True
        self.score = other.score
        self.lost = 0

    def miss(self):
        self.lost += 1
        if self.lost > cfg.max_lost_frames:
            self.valid = False

# ============================================================
# 3. 跟踪状态
# ============================================================
class Tracker:
    def __init__(self):
        self.left = LineModel()
        self.right = LineModel()
        self.lane_width = cfg.width * cfg.initial_lane_width_ratio
        self.center_x = cfg.width * 0.5
        self.center_valid = False
        self.both_lost = 0
        self.last_error = 0.0
        self.last_time = time.time()
        self.steering = 0.0
        self.have_prev_error = False

    def reset(self):
        self.__init__()

tracker = Tracker()

# ============================================================
# 4. 核心升级：LAB + 局部对比度提取白线 (完美移植你的代码)
# ============================================================
def extract_white_mask(frame):
    """
    针对红色跑道、白色边界线：
    1. LAB 判断颜色是否接近中性白色
    2. HSV 排除高饱和度红色区域
    3. 局部亮度阈值保留阴影下的白线
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    L, A, B = cv2.split(lab)
    H, S, V = cv2.split(hsv)

    # 白色区域通常接近 LAB 中性颜色
    lab_white = (
        (np.abs(A.astype(np.int16) - 128) < 20) &
        (np.abs(B.astype(np.int16) - 128) < 24)
    ).astype(np.uint8) * 255

    # 收紧饱和度限制，避免红色跑道进入掩码
    saturation_mask = cv2.inRange(S, 0, 85)

    # 使用局部亮度，而不是只依赖固定亮度阈值
    local_mean = cv2.boxFilter(
        L.astype(np.float32),
        -1,
        (31, 31),
        normalize=True
    )

    # 白线应比附近地面亮
    local_contrast = L.astype(np.float32) - local_mean

    contrast_mask = (
        (local_contrast > 8) &
        (L > 55)
    ).astype(np.uint8) * 255

    mask = cv2.bitwise_and(lab_white, saturation_mask)
    mask = cv2.bitwise_and(mask, contrast_mask)

    # 小范围去噪
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8)
    )

    # 轻微膨胀，保留白线边缘
    mask = cv2.dilate(
        mask,
        np.ones((3, 3), np.uint8),
        iterations=1
    )

    return mask

# ============================================================
# 5. 原图 Canny + Mask 限制
# ============================================================
def extract_edges(frame, mask):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 110)
    filtered = cv2.bitwise_and(edges, mask)
    return edges, filtered

# ============================================================
# 6. RANSAC 拟合
# ============================================================
def fit_ransac(points, rng):
    if len(points) < cfg.min_inliers:
        return None
    best_inliers = None
    best_count = 0
    ys = points[:, 1].astype(np.float32)
    xs = points[:, 0].astype(np.float32)
    n = len(points)

    for _ in range(cfg.ransac_iterations):
        indices = rng.choice(n, 2, replace=False)
        x1, y1 = points[indices[0]]
        x2, y2 = points[indices[1]]
        dy = float(y2 - y1)
        if abs(dy) < 8: continue
        a = (x2 - x1) / dy
        b = x1 - a * y1
        if abs(a) > cfg.max_abs_a: continue
        predicted = a * ys + b
        distances = np.abs(xs - predicted)
        inliers = distances < cfg.ransac_distance
        count = int(np.count_nonzero(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < cfg.min_inliers:
        return None

    inlier_points = points[best_inliers]
    y_span = np.max(inlier_points[:, 1]) - np.min(inlier_points[:, 1])
    if y_span < cfg.min_line_y_span:
        return None

    y_values = inlier_points[:, 1].astype(np.float64)
    x_values = inlier_points[:, 0].astype(np.float64)
    a, b = np.polyfit(y_values, x_values, 1)

    if abs(a) > cfg.max_abs_a: return None

    model = LineModel(a=float(a), b=float(b), score=float(best_count))
    model.valid = True
    return model

# ============================================================
# 7. 获取一侧多个 RANSAC 候选
# ============================================================
def get_side_models(edge_image, side, roi_top, rng):
    h, w = edge_image.shape
    ys, xs = np.where(edge_image > 0)
    if len(xs) == 0: return []

    valid = ys >= roi_top
    xs = xs[valid]
    ys = ys[valid]
    points = np.column_stack((xs, ys))

    left_points, right_points = [], []
    for x, y in points:
        if x < w * 0.5: left_points.append((x, y))
        else: right_points.append((x, y))

    selected = np.array(left_points if side == "left" else right_points, dtype=np.float32)
    if len(selected) < cfg.min_inliers: return []

    models = []
    remaining = selected.copy()

    for _ in range(cfg.max_models_per_side):
        if len(remaining) < cfg.min_inliers: break
        model = fit_ransac(remaining, rng)
        if model is None: break

        x_near = model.x_at(int(h * cfg.near_y_ratio))
        if side == "left" and x_near >= w * 0.5: break
        if side == "right" and x_near < w * 0.5: break

        models.append(model)
        predicted = model.a * remaining[:, 1] + model.b
        distance = np.abs(remaining[:, 0] - predicted)
        remaining = remaining[distance >= cfg.ransac_distance * 1.5]

    return models

# ============================================================
# 8. 左右线联合评分
# ============================================================
def select_best_pair(left_models, right_models, h, w, roi_top):
    if not left_models or not right_models: return None, None
    near_y = int(h * cfg.near_y_ratio)
    far_y = int(roi_top + (h - roi_top) * cfg.far_y_ratio)
    min_width = w * cfg.min_lane_width_ratio
    max_width = w * cfg.max_lane_width_ratio
    expected_width = tracker.lane_width

    best_pair = None
    best_score = float("inf")

    for left in left_models:
        for right in right_models:
            left_near, right_near = left.x_at(near_y), right.x_at(near_y)
            left_far, right_far = left.x_at(far_y), right.x_at(far_y)
            near_width = right_near - left_near
            far_width = right_far - left_far

            if not min_width < near_width < max_width: continue
            if far_width <= 0: continue
            if far_width > near_width * 1.2: continue
            if far_width < near_width * 0.12: continue
            if left.a > 0.35 or right.a < -0.35: continue

            width_score = abs(near_width - expected_width) / max(expected_width, 1.0)
            history_score = 0.0
            if tracker.left.valid:
                history_score += abs(left_near - tracker.left.x_at(near_y)) / w
            if tracker.right.valid:
                history_score += abs(right_near - tracker.right.x_at(near_y)) / w

            support_score = 1.0 / (left.score + right.score + 1.0)
            center = (left_near + right_near) * 0.5
            center_score = abs(center - w * 0.5) / w

            score = width_score * 1.5 + history_score * 2.0 + support_score * 100.0 + center_score * 0.15

            if score < best_score:
                best_score = score
                best_pair = (left, right)

    return best_pair if best_pair else (None, None)

# ============================================================
# 9. 单边界备用
# ============================================================
def select_single(models, old_model, side, h, w):
    if not models: return None
    near_y = int(h * cfg.near_y_ratio)
    best, best_score = None, float("inf")
    for model in models:
        x = model.x_at(near_y)
        score = -model.score / 50.0
        if old_model.valid:
            score += abs(x - old_model.x_at(near_y)) / w * 2.0
        if score < best_score:
            best_score = score
            best = model
    return best

# ============================================================
# 10. 更新跟踪器
# ============================================================
def update_tracker(left_obs, right_obs, h, w):
    tracker.left.update(left_obs)
    tracker.right.update(right_obs)

    if tracker.left.valid and tracker.right.valid:
        near_y = int(h * cfg.near_y_ratio)
        width = tracker.right.x_at(near_y) - tracker.left.x_at(near_y)
        if w * cfg.min_lane_width_ratio < width < w * cfg.max_lane_width_ratio:
            tracker.lane_width += cfg.lane_width_alpha * (width - tracker.lane_width)

    if not tracker.left.valid and not tracker.right.valid:
        tracker.both_lost += 1
    else:
        tracker.both_lost = 0

# ============================================================
# 11. 计算跑道中心
# ============================================================
def calculate_center(h, w, roi_top):
    look_y = int(h * 0.76)
    near_y = int(h * cfg.near_y_ratio)
    left_ok, right_ok = tracker.left.valid, tracker.right.valid

    if left_ok and right_ok:
        lx, rx = tracker.left.x_at(look_y), tracker.right.x_at(look_y)
        if rx <= lx: return None
        center = (lx + rx) * 0.5
    elif left_ok:
        lx = tracker.left.x_at(look_y)
        scale = (look_y - roi_top) / max(near_y - roi_top, 1)
        center = lx + tracker.lane_width * scale * 0.5
    elif right_ok:
        rx = tracker.right.x_at(look_y)
        scale = (look_y - roi_top) / max(near_y - roi_top, 1)
        center = rx - tracker.lane_width * scale * 0.5
    else:
        return None

    center = max(0, min(w - 1, center))
    if not tracker.center_valid:
        tracker.center_x = center
    else:
        tracker.center_x += cfg.center_alpha * (center - tracker.center_x)
    tracker.center_valid = True
    return tracker.center_x

# ============================================================
# 12. 离线 PD 计算
# ============================================================
def update_pd(error):
    now = time.time()
    dt = now - tracker.last_time
    if dt <= 0.001 or dt > 1.0: dt = 1.0 / 30.0
    tracker.last_time = now

    if error is None:
        tracker.have_prev_error = False
        step = max(-cfg.max_steering_rate, min(cfg.max_steering_rate, -tracker.steering))
        tracker.steering += step
        return tracker.steering

    derivative = 0.0
    if tracker.have_prev_error:
        derivative = (error - tracker.last_error) / dt
    tracker.last_error = error
    tracker.have_prev_error = True

    target = -(cfg.kp * error + cfg.kd * derivative)
    target = np.clip(target, -cfg.max_steering, cfg.max_steering)
    step = np.clip(target - tracker.steering, -cfg.max_steering_rate, cfg.max_steering_rate)
    tracker.steering += step
    return tracker.steering

# ============================================================
# 13. 绘图
# ============================================================
def draw_model(image, model, color, y1, y2):
    if not model.valid: return
    points = []
    for y in range(y1, y2, 2):
        x = int(model.x_at(y))
        if 0 <= x < image.shape[1]:
            points.append((x, y))
    for p in points:
        cv2.circle(image, p, 1, color, -1)

# ============================================================
# 14. 单帧处理
# ============================================================
def process_frame(frame, rng):
    h, w = frame.shape[:2]
    roi_top = int(h * cfg.roi_top_ratio)
    roi = frame[roi_top:h, :]

    mask = extract_white_mask(roi)
    
    # 🚨 加入你写的掩码比例调试代码
    mask_ratio = np.count_nonzero(mask) / mask.size
    mask_status = ""
    if mask_ratio > 0.35: mask_status = "MASK TOO LARGE"
    elif mask_ratio < 0.001: mask_status = "MASK TOO SMALL"
    else: mask_status = "MASK OK"

    raw_edges, filtered_edges = extract_edges(roi, mask)

    left_models = get_side_models(filtered_edges, "left", 0, rng)
    right_models = get_side_models(filtered_edges, "right", 0, rng)

    for model in left_models + right_models:
        model.b -= model.a * roi_top

    left_obs, right_obs = select_best_pair(left_models, right_models, h, w, roi_top)

    if left_obs is None:
        left_obs = select_single(left_models, tracker.left, "left", h, w)
    if right_obs is None:
        right_obs = select_single(right_models, tracker.right, "right", h, w)

    update_tracker(left_obs, right_obs, h, w)
    center = calculate_center(h, w, roi_top)
    error = None if center is None else center - w * 0.5
    steering = update_pd(error)

    # 可视化
    vis = frame.copy()
    look_y = int(h * 0.76)

    draw_model(vis, tracker.left, (0, 220, 255), look_y, h - 1)
    draw_model(vis, tracker.right, (0, 220, 255), look_y, h - 1)

    cv2.line(vis, (w // 2, look_y), (w // 2, h - 1), (255, 0, 0), 1)
    if center is not None:
        cv2.line(vis, (int(center), look_y), (int(center), h - 1), (0, 255, 0), 2)

    status = "TRACKING" if error is not None else "LOST"
    color = (0, 255, 0) if error is not None else (0, 0, 255)
    
    cv2.putText(vis, status, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    cv2.putText(vis, f"Error: {error:.1f}" if error is not None else "Error: None", (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(vis, f"Steer: {steering:.1f}", (8, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    
    # 将掩码比例显示在画面上
    cv2.putText(vis, f"Mask: {mask_ratio:.3f} [{mask_status}]", (8, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255) if mask_status=="MASK OK" else (0, 0, 255), 1)

    mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    edge_vis = cv2.cvtColor(filtered_edges, cv2.COLOR_GRAY2BGR)

    # 左侧显示原图，右侧显示掩码和边缘
    combo = np.hstack([vis[roi_top:h, :], mask_vis, edge_vis])
    return combo, error

# ============================================================
# 15. 主程序
# ============================================================
def main():
    if not os.path.exists(cfg.video_path):
        print("找不到视频:", cfg.video_path)
        return

    tracker.reset()
    rng = np.random.default_rng(42)
    save_dir = os.path.join(cfg.output_root, "lane_ransac_lab_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(save_dir, exist_ok=True)
    cap = cv2.VideoCapture(cfg.video_path)
    if not cap.isOpened():
        print("视频打开失败")
        return

    total, lost, last_save = 0, 0, 0.0
    print("=" * 55)
    print("LAB + 局部对比度 + RANSAC (终极工业版)")
    print("视频:", cfg.video_path)
    print("输出:", save_dir)
    print("=" * 55)

    while True:
        ok, frame = cap.read()
        if not ok: break
        total += 1
        frame = cv2.resize(frame, (cfg.width, cfg.height), interpolation=cv2.INTER_AREA)
        result, error = process_frame(frame, rng)

        if error is None: lost += 1
        now = time.time()
        if now - last_save >= cfg.save_interval:
            last_save = now
            cv2.imwrite(os.path.join(save_dir, f"{total:06d}.jpg"), result)

        if total % 100 == 0:
            print(f"处理 {total} 帧，丢失 {lost} 帧")

    cap.release()
    print("=" * 55)
    print("测试完成。总帧数:", total, "丢失帧数:", lost)
    if total: print(f"丢失比例: {lost / total * 100:.2f}%")
    print("结果目录:", save_dir)

if __name__ == "__main__":
    main()
