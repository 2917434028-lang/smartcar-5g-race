#!/usr/bin/env python3
import cv2
import numpy as np
import os
import sys
import time
import argparse
from dataclasses import dataclass

# ==========================================
# 1. 车辆控制参数 (根据你的 config.yaml 调整)
# ==========================================
PWM_CRUISE = 12600   # 正常直行巡航脉宽
PWM_SLOW   = 12350   # 减速蠕行脉宽
PWM_STOP   = 11200   # 刹车脉宽
PWM_NEUTRAL= 12000   # 怠速/中位

# 测距标定参数 (请按实车实测修改)
RATIO_SLOW = 0.18    # 达到此比例开始减速
RATIO_STOP = 0.32    # 达到此比例强制盲停

@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
    colors: str = ""

def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0]+a[2], b[0]+b[2]), min(a[1]+a[3], b[1]+b[3])
    if x2 <= x1 or y2 <= y1: return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return inter / float(a[2]*a[3] + b[2]*b[3] - inter)

# ==========================================
# 2. 视觉检测模块
# ==========================================
def black_mask(bgr):
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(gray, 65, 255, cv2.THRESH_BINARY_INV)
    
    mask_roi = np.zeros_like(mask)
    mask_roi[0:int(h * 0.75), int(w * 0.20):int(w * 0.80)] = 255
    mask = cv2.bitwise_and(mask, mask_roi)
    
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return mask

def verify_colors(bgr, x, y, w, h):
    roi = bgr[y:y+h, x:x+w]
    if roi.size == 0: return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m_r = cv2.inRange(hsv, (0, 80, 50), (10, 255, 255)) + cv2.inRange(hsv, (160, 80, 50), (180, 255, 255))
    m_g = cv2.inRange(hsv, (35, 80, 50), (90, 255, 255))
    m_y = cv2.inRange(hsv, (10, 80, 50), (35, 255, 255))
    
    valid = []
    for mask, name in [(m_r, "R"), (m_g, "G"), (m_y, "Y")]:
        cnts, _ = cv2.findContours(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(c) > (w * h * 0.015):
                bx, by, bw, bh = cv2.boundingRect(c)
                if bx > 2 and by > 2 and bx+bw < w-2 and by+bh < h-2:
                    valid.append((bx + bw/2, by + bh/2, name))
                    
    if len(valid) >= 2:
        ys = [v[1] for v in valid]
        if (max(ys) - min(ys)) < h * 0.30:
            return "".join([v[2] for v in valid])
    return None

def detect(bgr):
    H, W = bgr.shape[:2]
    mask = black_mask(bgr)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = []
    for cnt in cnts:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < W * 0.015 or bh < 10: continue
        aspect = bw / float(bh)
        if not (1.8 < aspect < 4.8): continue
        if cv2.contourArea(cnt) / float(bw * bh) < 0.55: continue
        color_str = verify_colors(bgr, bx, by, bw, bh)
        if color_str:
            keep.append(Box(bx, by, bw, bh, colors=color_str))
    keep.sort(key=lambda b: b.w * b.h, reverse=True)
    return keep

# ==========================================
# 3. 红绿灯状态机
# ==========================================
class TrafficStateMachine:
    def __init__(self):
        self.state = "CRUISE"  # CRUISE, SLOW, STOP, PASS
        self.green_cnt = 0
        self.last_box_time = 0
        
    def update(self, box, frame_w):
        current_time = time.time()
        
        # 默认动作：直行
        action = "GO"
        target_pwm = PWM_CRUISE
        ratio = 0.0
        color = ""

        if box:
            self.last_box_time = current_time
            ratio = box.w / float(frame_w)
            color = box.colors

        # 状态流转
        if self.state == "CRUISE":
            if box and ratio >= RATIO_SLOW:
                self.state = "SLOW"
                
        elif self.state == "SLOW":
            action = "SLOW"
            target_pwm = PWM_SLOW
            if box and ratio >= RATIO_STOP:
                self.state = "STOP"
            elif not box and (current_time - self.last_box_time > 1.0):
                # 如果超过 1 秒没看到框，恢复巡航
                self.state = "CRUISE"
                
        elif self.state == "STOP":
            action = "STOP"
            target_pwm = PWM_STOP  # 强制刹车
            # 如果看到绿灯，且没有红灯，准备起步
            if box and "G" in color and "R" not in color:
                self.green_cnt += 1
                if self.green_cnt > 5: # 连续 5 帧确认
                    self.state = "PASS"
            else:
                self.green_cnt = 0
                
        elif self.state == "PASS":
            action = "GO"
            target_pwm = PWM_SLOW  # 起步给个蠕行速度
            # 开出去一段距离后恢复巡航
            if not box or ratio < RATIO_SLOW / 2:
                self.state = "CRUISE"

        return action, target_pwm, ratio, color

# ==========================================
# 4. 主程序
# ==========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="/home/pi/5G/logs/sp2_fixed.mp4", help="测试视频路径")
    parser.add_argument("--real", action="store_true", help="是否输出真实的硬件PWM")
    args = parser.parse_args()

    # 尝试加载底层控制模块
    pwm_channel = None
    if args.real:
        try:
            sys.path.insert(0, '/home/pi/5G')
            from control.pwm import make_channel
            # 初始化电机通道 (根据你实际用的引脚)
            pwm_channel = make_channel(pin=1, freq=200) 
            print("✅ 真实 PWM 控制已启用")
        except Exception as e:
            print(f"⚠️ 加载底层 PWM 失败，强制退回虚拟模式: {e}")
            args.real = False
    else:
        print("🤖 虚拟测试模式：只计算并显示 PWM，不驱动车辆")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened(): cap = cv2.VideoCapture(args.video, cv2.CAP_FFMPEG)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    sm = TrafficStateMachine()
    frames = 0
    last_state = sm.state

    print("-" * 70)
    print(f"{'帧号':<6} | {'状态机':<10} | {'动作':<6} | {'输出PWM':<8} | {'测距比例':<8} | 颜色")
    print("-" * 70)

    while True:
        ret, frame = cap.read()
        if not ret: break
        frames += 1
        
        # 1. 视觉检测
        boxes = detect(frame)
        best = boxes[0] if boxes else None
        
        # 2. 状态机计算
        action, target_pwm, ratio, color = sm.update(best, w)
        
        # 3. 硬件下发 (如果是真实模式)
        if args.real and pwm_channel:
            try:
                # 注意：这里的接口调用需要根据你的 control.pwm 实际方法名来写
                # 例如：pwm_channel.set_pulse_width(target_pwm)
                pass
            except Exception as e:
                print(f"硬件下发失败: {e}")

        # 4. 打印日志
        if sm.state != last_state:
            print(f"🚀 帧 {frames:4d} | {last_state:<10} -> {sm.state:<10} | {action:<6} | {target_pwm:<8} | {ratio:.3f}")
            last_state = sm.state
        elif frames % 30 == 0 and best:
            print(f"   帧 {frames:4d} | {sm.state:<10} | {action:<6} | {target_pwm:<8} | {ratio:.3f}    | {color}")

        # 5. 渲染 UI
        vis = frame.copy()
        if best:
            cv2.rectangle(vis, (best.x, best.y), (best.x+best.w, best.y+best.h), (0,255,0), 2)
            cv2.putText(vis, f"{best.colors} | w:{ratio:.3f}", (best.x, best.y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            
        # 绘制控制面板
        color_map = {"GO": (0, 255, 0), "SLOW": (0, 255, 255), "STOP": (0, 0, 255)}
        ui_color = color_map.get(action, (255, 255, 255))
        
        cv2.rectangle(vis, (20, 20), (550, 130), (0, 0, 0), -1)
        cv2.putText(vis, f"STATE: {sm.state}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ui_color, 2)
        cv2.putText(vis, f"ACTION: {action} | Target PWM: {target_pwm}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(vis, f"Ratio: {ratio:.3f} | Seen: {color}", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
        out_path = "/home/pi/5G/logs/debug/straight_light_test.mp4"
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if frames == 1:
            out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        out.write(vis)

    cap.release()
    if 'out' in locals(): out.release()
    print("-" * 70)
    print("✅ 处理完成！")
    print(f"👉 视频保存至: /home/pi/5G/logs/debug/straight_light_test.mp4")

if __name__ == "__main__":
    main()
