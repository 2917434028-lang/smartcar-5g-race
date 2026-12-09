import cv2
import numpy as np
import time
import os
import math


# ============================================================
# 配置
# ============================================================

class Config:
    # 视频
    video_path = "logs/xwf_record_20261111_131324.mp4"
    output_root = "logs"

    # 图像尺寸
    image_width = 320
    image_height = 240

    # 斜向下摄像头：保留更多前方跑道区域
    roi_top_ratio = 0.30

    # 白线提取
    saturation_max = 150
    min_brightness = 35
    local_contrast_min = 7
    bright_white_value = 205

    # Hough 参数
    hough_rho = 1
    hough_theta = np.pi / 180
    hough_threshold = 15
    hough_min_line_length = 18
    hough_max_line_gap = 18

    # 线段方向过滤
    min_vertical_change = 8
    max_dx_dy_ratio = 1.8

    # 跑道宽度约束
    min_lane_width_ratio = 0.25
    max_lane_width_ratio = 0.98
    initial_lane_width_ratio = 0.55

    # 中线计算位置
    lookahead_ratio = 0.76
    width_measure_ratio = 0.88

    # 时间平滑
    line_alpha = 0.35
    center_alpha = 0.45
    lane_width_alpha = 0.12

    # 历史线最多保留多少帧
    max_lost_frames = 4

    # PD 参数：仅用于离线观察，不直接控制电机
    kp = 0.15
    kd = 0.05
    derivative_alpha = 0.3
    max_steering = 30.0
    max_steering_rate = 5.0

    # 保存图片间隔
    save_interval = 0.10


config = Config()


# ============================================================
# 线模型
# 使用 x = a*y + b
# 对斜向下摄像头来说，比 y = k*x+b 更适合近似纵向跑道线
# ============================================================

class LineModel:
    def __init__(self):
        self.valid = False
        self.a = 0.0
        self.b = 0.0
        self.lost_frames = 0
        self.length = 0.0

    def x_at(self, y):
        return self.a * y + self.b

    def update(self, other):
        if not other.valid:
            return

        if not self.valid:
            self.a = other.a
            self.b = other.b
        else:
            alpha = config.line_alpha
            self.a += alpha * (other.a - self.a)
            self.b += alpha * (other.b - self.b)

        self.valid = True
        self.lost_frames = 0
        self.length = other.length

    def miss(self):
        self.lost_frames += 1

        if self.lost_frames > config.max_lost_frames:
            self.valid = False


# ============================================================
# 跟踪状态
# ============================================================

class TrackerState:
    def __init__(self):
        self.left = LineModel()
        self.right = LineModel()

        self.lane_width = (
            config.image_width * config.initial_lane_width_ratio
        )

        self.center_x = config.image_width * 0.5
        self.center_valid = False

        self.both_lost_frames = 0

        self.last_error = 0.0
        self.d_error_filtered = 0.0
        self.have_prev_error = False

        self.last_frame_time = time.time()
        self.steering_angle = 0.0

    def reset(self):
        self.__init__()


tracker = TrackerState()


# ============================================================
# 1. 白线提取
# 不使用单一固定亮度阈值
# ============================================================

def extract_white_lines(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    h, s, v = cv2.split(hsv)

    # 白线一般比红色跑道具有更低的饱和度
    saturation_mask = cv2.inRange(
        s,
        0,
        config.saturation_max
    )

    # 计算局部背景亮度
    # 大尺度模糊可以估计周围地面的亮度
    background = cv2.GaussianBlur(
        v,
        (31, 31),
        0
    )

    # 当前像素比周围背景亮多少
    local_contrast = cv2.subtract(
        v,
        background
    )

    # 局部对比度条件
    contrast_mask = cv2.inRange(
        local_contrast,
        config.local_contrast_min,
        255
    )

    # 特别亮的白线，即使局部对比度不明显也保留
    bright_mask = cv2.inRange(
        v,
        config.bright_white_value,
        255
    )

    brightness_mask = cv2.bitwise_or(
        contrast_mask,
        bright_mask
    )

    # 不要求白线必须达到很高的绝对亮度
    brightness_floor = cv2.inRange(
        v,
        config.min_brightness,
        255
    )

    mask = cv2.bitwise_and(
        saturation_mask,
        brightness_mask
    )

    mask = cv2.bitwise_and(
        mask,
        brightness_floor
    )

    # 去除小噪点
    kernel_open = np.ones((2, 2), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel_open
    )

    # 连接短小断点
    kernel_close = np.ones((3, 3), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel_close
    )

    return mask


# ============================================================
# 2. Hough 线段转成 x = a*y+b
# ============================================================

def get_line_candidates(mask, roi_top, image_width, image_height):
    lines = cv2.HoughLinesP(
        mask,
        config.hough_rho,
        config.hough_theta,
        config.hough_threshold,
        minLineLength=config.hough_min_line_length,
        maxLineGap=config.hough_max_line_gap
    )

    candidates = []

    if lines is None:
        return candidates

    y_ref = int(image_height * config.width_measure_ratio)

    for item in lines:
        x1, y1, x2, y2 = item[0]

        # 转换回原图坐标
        y1 += roi_top
        y2 += roi_top

        dx = x2 - x1
        dy = y2 - y1

        if abs(dy) < config.min_vertical_change:
            continue

        # 横向线段通常不是跑道纵向边界
        if abs(dx) > abs(dy) * config.max_dx_dy_ratio:
            continue

        # x = a*y+b
        a = dx / float(dy)

        b = x1 - a * y1

        model = LineModel()
        model.valid = True
        model.a = a
        model.b = b

        model.length = math.sqrt(
            dx * dx + dy * dy
        )

        x_ref = model.x_at(y_ref)

        # 排除明显超出画面的外推结果
        if x_ref < -image_width * 0.25:
            continue

        if x_ref > image_width * 1.25:
            continue

        candidates.append(model)

    return candidates


# ============================================================
# 3. 左右边界配对
# 根据近处宽度、远近宽度变化和历史位置评分
# ============================================================

def select_lane_pair(candidates, image_width, image_height, roi_top):
    if len(candidates) < 2:
        return None, None

    y_ref = int(image_height * config.width_measure_ratio)
    y_top = int(
        roi_top + (image_height - roi_top) * 0.35
    )

    min_width = image_width * config.min_lane_width_ratio
    max_width = image_width * config.max_lane_width_ratio

    expected_width = tracker.lane_width

    left_candidates = []
    right_candidates = []

    for line in candidates:
        x_ref = line.x_at(y_ref)

        if x_ref < image_width * 0.5:
            left_candidates.append(line)
        else:
            right_candidates.append(line)

    best_pair = None
    best_score = float("inf")

    for left in left_candidates:
        for right in right_candidates:

            lx = left.x_at(y_ref)
            rx = right.x_at(y_ref)

            width_bottom = rx - lx

            # 近处车道宽度约束
            if not (min_width < width_bottom < max_width):
                continue

            # 远处车道宽度
            width_top = (
                right.x_at(y_top) -
                left.x_at(y_top)
            )

            # 透视下，远处车道一般比近处窄
            if width_top <= 0:
                continue

            if width_top > width_bottom * 1.25:
                continue

            if width_top < width_bottom * 0.12:
                continue

            center_bottom = (lx + rx) * 0.5

            # 宽度偏差
            width_score = (
                abs(width_bottom - expected_width) /
                max(expected_width, 1.0)
            )

            # 历史位置偏差
            position_score = 0.0

            if tracker.left.valid:
                old_left = tracker.left.x_at(y_ref)
                position_score += (
                    abs(lx - old_left) / image_width
                )

            if tracker.right.valid:
                old_right = tracker.right.x_at(y_ref)
                position_score += (
                    abs(rx - old_right) / image_width
                )

            # 左右边界方向约束
            direction_score = 0.0

            if left.a > 0.15:
                direction_score += 0.25

            if right.a < -0.15:
                direction_score += 0.25

            # 边界中心不能突然跳到非常偏的位置
            center_score = (
                abs(center_bottom - image_width * 0.5) /
                image_width
            )

            # 长线段优先
            length_score = (
                40.0 / max(left.length + right.length, 1.0)
            )

            score = (
                width_score * 1.8 +
                position_score * 1.5 +
                direction_score +
                center_score * 0.15 +
                length_score
            )

            if score < best_score:
                best_score = score
                best_pair = (left, right)

    if best_pair is None:
        return None, None

    return best_pair


# ============================================================
# 4. 单边界备用选择
# ============================================================

def select_single_line(candidates, side, image_width, image_height):
    y_ref = int(image_height * config.width_measure_ratio)

    filtered = []

    for line in candidates:
        x = line.x_at(y_ref)

        if side == "left" and x < image_width * 0.5:
            filtered.append(line)

        elif side == "right" and x >= image_width * 0.5:
            filtered.append(line)

    if not filtered:
        return None

    best = None
    best_score = float("inf")

    for line in filtered:
        x = line.x_at(y_ref)

        score = -line.length / max(image_height, 1)

        old_line = (
            tracker.left if side == "left"
            else tracker.right
        )

        if old_line.valid:
            score += (
                abs(x - old_line.x_at(y_ref)) /
                image_width
            ) * 2.0

        if score < best_score:
            best_score = score
            best = line

    return best


# ============================================================
# 5. 更新左右边界
# ============================================================

def update_lane_models(candidates, image_width, image_height, roi_top):
    obs_left, obs_right = select_lane_pair(
        candidates,
        image_width,
        image_height,
        roi_top
    )

    # 优先使用通过几何校验的双边界
    if obs_left is not None and obs_right is not None:

        tracker.left.update(obs_left)
        tracker.right.update(obs_right)

    else:
        # 如果双边界配对失败，尝试分别寻找单边界
        if obs_left is None:
            obs_left = select_single_line(
                candidates,
                "left",
                image_width,
                image_height
            )

        if obs_right is None:
            obs_right = select_single_line(
                candidates,
                "right",
                image_width,
                image_height
            )

        if obs_left is not None:
            tracker.left.update(obs_left)
        else:
            tracker.left.miss()

        if obs_right is not None:
            tracker.right.update(obs_right)
        else:
            tracker.right.miss()

    # 更新车道宽度
    if tracker.left.valid and tracker.right.valid:
        y_ref = int(
            image_height * config.width_measure_ratio
        )

        width = (
            tracker.right.x_at(y_ref) -
            tracker.left.x_at(y_ref)
        )

        if (
            image_width * config.min_lane_width_ratio
            < width
            < image_width * config.max_lane_width_ratio
        ):
            tracker.lane_width += (
                config.lane_width_alpha *
                (width - tracker.lane_width)
            )

    if not tracker.left.valid and not tracker.right.valid:
        tracker.both_lost_frames += 1
    else:
        tracker.both_lost_frames = 0


# ============================================================
# 6. 根据左右边界计算中线
# ============================================================

def calculate_center(image_width, image_height, roi_top):
    y_look = int(
        image_height * config.lookahead_ratio
    )

    y_ref = int(
        image_height * config.width_measure_ratio
    )

    left_valid = tracker.left.valid
    right_valid = tracker.right.valid

    if left_valid and right_valid:
        left_x = tracker.left.x_at(y_look)
        right_x = tracker.right.x_at(y_look)

        if right_x <= left_x:
            tracker.center_valid = False
            return None

        center = (left_x + right_x) * 0.5

    elif left_valid:
        left_x = tracker.left.x_at(y_look)

        # 透视下，近处车道宽度比远处大
        scale = (
            (y_look - roi_top) /
            max(y_ref - roi_top, 1)
        )

        width_at_look = tracker.lane_width * scale

        center = left_x + width_at_look * 0.5

    elif right_valid:
        right_x = tracker.right.x_at(y_look)

        scale = (
            (y_look - roi_top) /
            max(y_ref - roi_top, 1)
        )

        width_at_look = tracker.lane_width * scale

        center = right_x - width_at_look * 0.5

    else:
        tracker.center_valid = False
        return None

    center = max(0, min(image_width - 1, center))

    if not tracker.center_valid:
        tracker.center_x = center
    else:
        tracker.center_x += (
            config.center_alpha *
            (center - tracker.center_x)
        )

    tracker.center_valid = True

    return tracker.center_x


# ============================================================
# 7. 离线 PD 计算
# ============================================================

def update_steering_angle(error):
    now = time.time()

    dt = now - tracker.last_frame_time

    if dt <= 0.001 or dt > 1.0:
        dt = 1.0 / 30.0

    tracker.last_frame_time = now

    if error is None:
        # 检测丢失时逐步回到中性值
        step = max(
            -config.max_steering_rate,
            min(
                config.max_steering_rate,
                -tracker.steering_angle
            )
        )

        tracker.steering_angle += step
        tracker.have_prev_error = False

        return tracker.steering_angle

    d_error = 0.0

    if tracker.have_prev_error:
        raw_derivative = (
            error - tracker.last_error
        ) / dt

        tracker.d_error_filtered += (
            config.derivative_alpha *
            (
                raw_derivative -
                tracker.d_error_filtered
            )
        )

        d_error = tracker.d_error_filtered

    tracker.last_error = error
    tracker.have_prev_error = True

    pd = (
        config.kp * error +
        config.kd * d_error
    )

    target = -pd

    target = max(
        -config.max_steering,
        min(config.max_steering, target)
    )

    step = max(
        -config.max_steering_rate,
        min(
            config.max_steering_rate,
            target - tracker.steering_angle
        )
    )

    tracker.steering_angle += step

    return tracker.steering_angle


# ============================================================
# 8. 绘制可视化
# ============================================================

def draw_line_model(image, model, color, y_start, y_end):
    if not model.valid:
        return

    points = []

    for y in range(y_start, y_end, 3):
        x = int(model.x_at(y))

        if 0 <= x < image.shape[1]:
            points.append((x, y))

    for point in points:
        cv2.circle(
            image,
            point,
            1,
            color,
            -1
        )


def process_frame(frame):
    h, w = frame.shape[:2]

    roi_top = int(h * config.roi_top_ratio)
    roi = frame[roi_top:h, :]

    # 白线提取
    mask = extract_white_lines(roi)

    # 生成候选线段
    candidates = get_line_candidates(
        mask,
        roi_top,
        w,
        h
    )

    # 更新边界模型
    update_lane_models(
        candidates,
        w,
        h,
        roi_top
    )

    # 计算中心线
    center_x = calculate_center(
        w,
        h,
        roi_top
    )

    if center_x is not None:
        error = center_x - w * 0.5
    else:
        error = None

    steering = update_steering_angle(error)

    # ========================================================
    # 绘制原图
    # ========================================================

    vis = frame.copy()

    y_start = int(h * config.lookahead_ratio)
    y_end = h - 2

    draw_line_model(
        vis,
        tracker.left,
        (0, 220, 255),
        y_start,
        y_end
    )

    draw_line_model(
        vis,
        tracker.right,
        (0, 220, 255),
        y_start,
        y_end
    )

    if center_x is not None:
        cv2.line(
            vis,
            (int(center_x), y_start),
            (int(center_x), y_end),
            (0, 255, 0),
            2
        )

        cv2.circle(
            vis,
            (int(center_x), y_start),
            5,
            (0, 255, 0),
            -1
        )

    # 画出参考中心
    cv2.line(
        vis,
        (w // 2, y_start),
        (w // 2, y_end),
        (255, 0, 0),
        1
    )

    if error is None:
        status = "DETECTION LOST"
        error_text = "None"
    else:
        status = "TRACKING"
        error_text = f"{error:.1f}"

    cv2.putText(
        vis,
        f"{status}",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 0) if error is not None else (0, 0, 255),
        1
    )

    cv2.putText(
        vis,
        f"Error: {error_text}",
        (8, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1
    )

    cv2.putText(
        vis,
        f"Steer: {steering:.1f}",
        (8, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1
    )

    cv2.putText(
        vis,
        f"Candidates: {len(candidates)}",
        (8, 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 255, 255),
        1
    )

    # ========================================================
    # 右侧显示白线掩码
    # ========================================================

    mask_vis = cv2.cvtColor(
        mask,
        cv2.COLOR_GRAY2BGR
    )

    # 显示拼接结果
    left_panel = vis[roi_top:h, :]

    if left_panel.shape[0] != mask_vis.shape[0]:
        mask_vis = cv2.resize(
            mask_vis,
            (left_panel.shape[1], left_panel.shape[0])
        )

    combo = np.hstack([
        left_panel,
        mask_vis
    ])

    return combo, error


# ============================================================
# 9. 主程序
# ============================================================

def main():
    if not os.path.exists(config.video_path):
        print("找不到视频：", config.video_path)
        return

    # 每次运行都清空跟踪状态
    tracker.reset()

    save_dir = os.path.join(
        config.output_root,
        "lane_test_" + time.strftime("%Y%m%d_%H%M%S")
    )

    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(config.video_path)

    if not cap.isOpened():
        print("视频打开失败")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    print("=" * 50)
    print("开始测试双白线跑道检测")
    print("视频：", config.video_path)
    print("FPS：", fps)
    print("结果目录：", save_dir)
    print("=" * 50)

    frames = 0
    last_save = 0.0
    lost_count = 0

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        frames += 1

        frame = cv2.resize(
            frame,
            (config.image_width, config.image_height),
            interpolation=cv2.INTER_AREA
        )

        combo, error = process_frame(frame)

        if error is None:
            lost_count += 1

        now = time.time()

        if now - last_save >= config.save_interval:
            last_save = now

            filename = os.path.join(
                save_dir,
                f"{frames:06d}.jpg"
            )

            cv2.imwrite(filename, combo)

        if frames % 100 == 0:
            print(
                f"已处理 {frames} 帧，"
                f"丢失帧数：{lost_count}"
            )

    cap.release()

    print("=" * 50)
    print("处理完成")
    print("总帧数：", frames)
    print("丢失帧数：", lost_count)

    if frames > 0:
        print(
            "检测丢失比例：",
            f"{lost_count / frames * 100:.2f}%"
        )

    print("结果保存到：", save_dir)
    print("=" * 50)


if __name__ == "__main__":
    main()
