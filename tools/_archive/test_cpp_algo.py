import cv2
import numpy as np
import time
import os

# ==========================================
# 纯 Canny + Hough 参数（适用于无影子、光照均匀场景）
# ==========================================
class Config:
    roi_top_ratio = 0.40
    canny_low = 50
    canny_high = 150
    
    hough_rho = 1.0
    hough_theta = np.pi / 180.0
    hough_threshold = 30 
    hough_min_line_length = 30
    hough_max_line_gap = 15
    
    min_slope = 0.5
    max_slope = 10.0
    
    line_alpha = 0.3
    center_alpha = 0.5
    deriv_filter_alpha = 0.3
    max_steering = 30.0
    max_steering_rate = 5.0
    center_top_ratio = 0.45
    center_bottom_ratio = 0.95
    kp = 0.15
    kd = 0.05

class LineModel:
    def __init__(self):
        self.valid = False
        self.slope = 0.0
        self.intercept = 0.0

    def x_at(self, y):
        if self.slope == 0: return 0
        return (y - self.intercept) / self.slope

class TrackerState:
    def __init__(self):
        self.left = LineModel()
        self.right = LineModel()
        self.center = []
        self.left_lost_frames = 0
        self.right_lost_frames = 0
        self.both_lost_frames = 0
        self.lane_width = 160.0
        self.last_error = 0.0
        self.d_error_filtered = 0.0
        self.have_prev_error = False
        self.last_frame_time = time.time()
        self.steering_angle = 0.0
        self.hough_count = 0

tracker = TrackerState()
config = Config()

def pick_representative(candidates):
    if not candidates: return LineModel()
    candidates.sort(key=lambda l: abs(l.slope))
    return candidates[len(candidates) // 2]

def smooth_line(previous, current):
    if not current.valid: return previous
    if not previous.valid: return current
    result = LineModel()
    result.valid = True
    result.slope = previous.slope + config.line_alpha * (current.slope - previous.slope)
    result.intercept = previous.intercept + config.line_alpha * (current.intercept - previous.intercept)
    return result

def update_steering_angle(error_xun):
    now = time.time()
    dt = now - tracker.last_frame_time
    if dt <= 1e-3 or dt > 1.0: dt = 1.0 / 30.0
    tracker.last_frame_time = now

    d_error = 0.0
    if tracker.have_prev_error:
        raw_deriv = (error_xun - tracker.last_error) / dt
        tracker.d_error_filtered += config.deriv_filter_alpha * (raw_deriv - tracker.d_error_filtered)
        d_error = tracker.d_error_filtered
    
    tracker.have_prev_error = True
    tracker.last_error = error_xun

    pd = config.kp * error_xun + config.kd * d_error
    target = 0.0 - pd
    target = max(-config.max_steering, min(config.max_steering, target))
    
    if tracker.both_lost_frames >= 30: target = 0.0

    step = max(-config.max_steering_rate, min(config.max_steering_rate, target - tracker.steering_angle))
    tracker.steering_angle += step
    return target

def process_frame(frame):
    h, w = frame.shape[:2]
    roi_top = int(h * config.roi_top_ratio)
    roi = frame[roi_top:h, :]
    
    # 纯 Canny + Hough
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, config.canny_low, config.canny_high)
    
    lines = cv2.HoughLinesP(edges, config.hough_rho, config.hough_theta,
                            config.hough_threshold, minLineLength=config.hough_min_line_length,
                            maxLineGap=config.hough_max_line_gap)
    
    left_candidates = []
    right_candidates = []
    tracker.hough_count = 0 if lines is None else len(lines)

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx = x2 - x1
            dy = y2 - y1
            if abs(dx) < 1e-6: continue
            slope = dy / dx
            
            if abs(slope) < config.min_slope or abs(slope) > config.max_slope: continue

            cand = LineModel()
            cand.valid = True
            cand.slope = slope
            cand.intercept = (y1 + roi_top) - slope * x1

            x_bottom = x1 if y1 > y2 else x2
            if x_bottom < w * 0.5:
                left_candidates.append(cand)
            else:
                right_candidates.append(cand)

    obs_left = pick_representative(left_candidates)
    obs_right = pick_representative(right_candidates)

    if obs_left.valid:
        tracker.left = smooth_line(tracker.left, obs_left)
        tracker.left_lost_frames = 0
    else:
        tracker.left_lost_frames += 1

    if obs_right.valid:
        tracker.right = smooth_line(tracker.right, obs_right)
        tracker.right_lost_frames = 0
    else:
        tracker.right_lost_frames += 1

    both_lost = (tracker.left_lost_frames > 0) and (tracker.right_lost_frames > 0)
    tracker.both_lost_frames = tracker.both_lost_frames + 1 if both_lost else 0

    top = int(h * config.center_top_ratio)
    bottom = int(h * config.center_bottom_ratio)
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
        tracker.center[idx] += config.center_alpha * (center_x - tracker.center[idx])
        center_sum += tracker.center[idx]

    if width_count > 0:
        measured_width = width_sum / width_count
        if measured_width > 1.0:
            tracker.lane_width += 0.1 * (measured_width - tracker.lane_width)

    error_xun = center_sum / rows - w * 0.5
    target_steer = update_steering_angle(error_xun)

    vis = frame.copy()
    if len(tracker.center) > 0:
        for i in range(0, len(tracker.center), 2):
            cx = int(tracker.center[i])
            cy = top + i
            if 0 <= cx < w and 0 <= cy < h:
                cv2.circle(vis, (cx, cy), 1, (0, 255, 0), -1)

    if tracker.left.valid:
        for y in range(top, bottom, 5):
            lx = int(tracker.left.x_at(y))
            if 0 <= lx < w: cv2.circle(vis, (lx, y), 1, (0, 220, 255), -1)
            
    if tracker.right.valid:
        for y in range(top, bottom, 5):
            rx = int(tracker.right.x_at(y))
            if 0 <= rx < w: cv2.circle(vis, (rx, y), 1, (0, 220, 255), -1)

    cv2.putText(vis, f"err:{error_xun:.1f} steer:{tracker.steering_angle:.1f}", (10, 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    edge_vis = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    combo = np.hstack([vis[roi_top:h, :], edge_vis])
    
    return combo, error_xun

def main():
    # 🚨 修改为 sp3.mp4
    video_path = "logs/sp3.mp4"
    if not os.path.exists(video_path):
        print(f"❌ 找不到视频: {video_path}")
        return
        
    save_dir = f"logs/cpp_test_sp3_{time.strftime('%H%M%S')}"
    os.makedirs(save_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    
    print(f"🎬 开始处理视频: {video_path}")
    print(f"📁 图片将保存到: {save_dir}")
    
    frames = 0
    last_save = 0.0

    while True:
        ok, frame = cap.read()
        if not ok: break
        frames += 1
        now = time.time()
        
        frame = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
        
        combo, err = process_frame(frame)
        
        if now - last_save >= 0.1:
            last_save = now
            cv2.imwrite(os.path.join(save_dir, f"{frames:04d}.jpg"), combo)

    cap.release()
    print(f"🎉 处理完成！共 {frames} 帧。去 {save_dir} 看结果。")

if __name__ == "__main__":
    main()
