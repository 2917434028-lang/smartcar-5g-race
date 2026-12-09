#!/usr/bin/env python3
import cv2
import numpy as np
import os
import sys
import time
import tty
import termios
import select
import threading
import struct
from collections import deque
from datetime import datetime

if os.geteuid() != 0:
    os.execvp("sudo", ["sudo", sys.executable] + sys.argv)

# ==========================================
# ⚠️ 终极调参区
# ==========================================
SERVO_CENTER = 1475000  
MOTOR_NEUTRAL = 1500000 
PWM_START   = 1600000   
PWM_CRUISE  = 1560000   
PWM_SLOW    = 1545000   
PWM_REVERSE_BRAKE = 1000000 
REVERSE_SEC = 1.2       

RATIO_SLOW = 0.15       
RATIO_STOP = 0.42       
STOP_TIMEOUT = 15.0     
IMMUNE_TIME = 1.5       

# IMU 参数
IMU_PORT = "/dev/ttyUSB0"
IMU_BAUD = 9600
Kp, Kd = 2500, 1500
MAX_STEER_OFFSET = 150000 

# 避障参数
AVOID_GAIN = 100000  # 大幅提高增益
AVOID_MIN_RATIO = 0.012 # 🔥 只要有一点点大就开始避障

PWM_CHIP = "/sys/class/pwm/pwmchip0"
is_running = True
red_light_passed = False

def write_pwm(ch, us):
    try:
        with open(f"{PWM_CHIP}/pwm{ch}/duty_cycle", "w") as f:
            f.write(str(us))
    except: pass

class ImuThread(threading.Thread):
    def __init__(self):
        super().__init__()
        self.daemon = True
        self.yaw = 0.0
        self.valid = False
        self.ser = None
        try:
            import serial
            self.ser = serial.Serial(IMU_PORT, IMU_BAUD, timeout=0.05)
            self.ser.reset_input_buffer()
            print(f"✅ IMU 已连接 {IMU_PORT}")
        except Exception:
            print(f"⚠️ IMU 未连接，将不用航向锁定")

    def run(self):
        if not self.ser: return
        buf = deque()
        while is_running:
            try:
                data = self.ser.read(max(1, self.ser.in_waiting))
                if not data: continue
                buf.extend(data)
                while len(buf) >= 11:
                    if buf[0] != 0x55:
                        buf.popleft(); continue
                    frame = bytes([buf[i] for i in range(11)])
                    if (sum(frame[:10]) & 0xFF) != frame[10]:
                        buf.popleft(); continue
                    if frame[1] == 0x53: 
                        _, _, yaw = struct.unpack("<hhh", frame[2:8])
                        self.yaw = yaw / 32768.0 * 180.0
                        self.valid = True
                    for _ in range(11): buf.popleft()
            except Exception:
                pass

def keyboard_listener():
    global is_running, red_light_passed
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while is_running:
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if r:
                key = sys.stdin.read(1).lower()
                if key == 'q':
                    is_running = False
                elif key == 'r':
                    red_light_passed = False
                    print("\n🔄 [复位] 重新开启红绿灯检测！")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

def calculate_steer(target_yaw, current_yaw, last_err):
    if not imu.valid or target_yaw is None: return SERVO_CENTER, 0.0
    err = target_yaw - current_yaw
    if err > 180: err -= 360
    elif err < -180: err += 360
    d_err = err - last_err
    offset = max(-MAX_STEER_OFFSET, min(MAX_STEER_OFFSET, (Kp * err) + (Kd * d_err)))
    return int(SERVO_CENTER + offset), err

imu = ImuThread()
imu.start()

def main():
    global is_running, red_light_passed
    
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    if not cap.isOpened(): cap = cv2.VideoCapture(0)
    if not cap.isOpened(): return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    out_dir = "/home/pi/5G/logs/debug"
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(out_dir, f"early_avoid_{ts}.mp4")
    video_out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    for ch in [0, 1]:
        os.system(f"echo 20000000 > {PWM_CHIP}/pwm{ch}/period")
        os.system(f"echo 1 > {PWM_CHIP}/pwm{ch}/enable")
    write_pwm(0, SERVO_CENTER); write_pwm(1, MOTOR_NEUTRAL)
    time.sleep(2); write_pwm(1, PWM_START); time.sleep(0.2)

    threading.Thread(target=keyboard_listener, daemon=True).start()
    
    state = "CRUISE"
    frames = 0
    stop_start_time = 0
    slow_start_time = 0
    immune_until = 0 
    green_boost_until = 0 
    target_yaw, last_err = None, 0.0
    current_steer_pwm = SERVO_CENTER # 保持状态平滑
    
    print("\n🏎️ 千里眼避障版发车！按 'q' 退出。")
    print(f"🎥 视频将保存至: {out_path}")
    
    try:
        while is_running:
            ret, frame = cap.read()
            if not ret: continue
            frames += 1
            
            best_ratio = 0.0
            best_box = None
            target_type = "None"
            has_green_light = False
            is_avoiding = False
            
            if frames > 30:
                # 过灯后裁剪顶部，但尽量保留更多远处视野
                roi_y1 = int(h * 0.25) if red_light_passed else int(h * 0.10)
                roi_y2 = int(h * 0.90)
                roi_x1, roi_x2 = int(w * 0.1), int(w * 0.9)
                frame_roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
                roi_w, roi_h = roi_x2 - roi_x1, roi_y2 - roi_y1
                hsv_roi = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2HSV)
                
                # 1. 绿灯检测 (没过灯才看)
                if not red_light_passed:
                    m_g = cv2.inRange(hsv_roi, np.array([35, 120, 120]), np.array([90, 255, 255]))
                    m_g = cv2.morphologyEx(m_g, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
                    if cv2.countNonZero(m_g) > (roi_w * roi_h * 0.005):
                        has_green_light = True; target_type = "Green"
                        cnts_g, _ = cv2.findContours(m_g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if cnts_g:
                            c = max(cnts_g, key=cv2.contourArea)
                            gx, gy, gw, gh = cv2.boundingRect(c)
                            best_box = (gx+roi_x1, gy+roi_y1, gw, gh); best_ratio = gw / float(w)

                    if not has_green_light and time.time() > immune_until:
                        gray = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2GRAY)
                        gray = cv2.GaussianBlur(gray, (7, 7), 0)
                        _, mask_black = cv2.threshold(gray, 85, 255, cv2.THRESH_BINARY_INV)
                        mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
                        cnts_bk, _ = cv2.findContours(mask_black, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        for cnt in cnts_bk:
                            bx, by, bw, bh = cv2.boundingRect(cnt)
                            ratio = bw / float(w)
                            if 0.02 < ratio < 0.70 and 1.2 < bw/float(bh) < 6.0:
                                if cv2.contourArea(cnt)/(bw*bh) > 0.25 and ratio > best_ratio:
                                    best_ratio = ratio; target_type = "BlackBox"
                                    best_box = (bx+roi_x1, by+roi_y1, bw, bh)

                        if best_ratio < 0.20:
                            m_r = cv2.inRange(hsv_roi, np.array([0, 150, 100]), np.array([10, 255, 255])) + \
                                  cv2.inRange(hsv_roi, np.array([160, 150, 100]), np.array([180, 255, 255]))
                            m_r = cv2.morphologyEx(m_r, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
                            cnts_r, _ = cv2.findContours(m_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            for cnt in cnts_r:
                                bx, by, bw, bh = cv2.boundingRect(cnt)
                                ratio = bw / float(w)
                                if ratio > best_ratio and 0.5 < bw/float(bh) < 3.0:
                                    best_ratio = ratio; target_type = "Red"
                                    best_box = (bx+roi_x1, by+roi_y1, bw, bh)

                # 2. 蓝锥桶检测 (望远镜级别)
                lower_blue = np.array([95, 80, 40]) # 降低饱和度和亮度门槛
                upper_blue = np.array([145, 255, 255])
                mask_b = cv2.inRange(hsv_roi, lower_blue, upper_blue)
                mask_b = cv2.morphologyEx(mask_b, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                cnts_b, _ = cv2.findContours(mask_b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in cnts_b:
                    area = cv2.contourArea(c)
                    # 🔥 面积下限砍到 10
                    if 10 < area < 5000:
                        bx, by, bw, bh = cv2.boundingRect(c)
                        # 🔥 放宽长宽比
                        if 0.4 <= bh/float(bw) <= 5.0 and area/(bw*bh) > 0.18:
                            ratio = bw / float(w)
                            if ratio > best_ratio:
                                best_ratio = ratio; target_type = "Cone"
                                best_box = (bx+roi_x1, by+roi_y1, bw, bh)

            # ==========================================
            # 状态机
            # ==========================================
            if frames <= 30 or time.time() < green_boost_until: target_pwm = PWM_START
            else: target_pwm = PWM_CRUISE
            
            if state == "CRUISE":
                if has_green_light or time.time() < immune_until:
                    pass 
                elif best_ratio >= RATIO_SLOW:
                    state = "SLOW"; slow_start_time = time.time()
                    print(f"\n⚠️ [减速] 发现 {target_type}，比例:{best_ratio:.2f}")
                    
            elif state == "SLOW":
                if has_green_light or time.time() < immune_until:
                    state = "CRUISE"
                else:
                    target_pwm = PWM_SLOW
                    if best_ratio >= RATIO_STOP:
                        state = "STOP"; stop_start_time = time.time()
                        print(f"\n🚨🚨🚨 [严格反转急刹] 发现 {target_type}，比例:{best_ratio:.2f}，拉爆！\n")
                    elif best_ratio < 0.05 and (time.time() - slow_start_time > 1.0):
                        state = "CRUISE"
                    
            elif state == "STOP":
                elapsed = time.time() - stop_start_time
                if elapsed < REVERSE_SEC: target_pwm = PWM_REVERSE_BRAKE
                else:
                    target_pwm = MOTOR_NEUTRAL
                    if has_green_light:
                        state = "CRUISE"
                        immune_until = time.time() + IMMUNE_TIME 
                        green_boost_until = time.time() + 1.0 
                        red_light_passed = True 
                        
                        if imu.valid:
                            target_yaw, last_err = imu.yaw, 0.0
                            print(f"\n🟢 [绿灯亮起] 弹射起步！关闭红绿灯检测，锁定航向: {target_yaw:.1f}°\n")
                        else:
                            print(f"\n🟢 [绿灯亮起] 弹射起步！关闭红绿灯检测。(IMU未就绪)\n")
                    elif elapsed > STOP_TIMEOUT:
                        state = "CRUISE"
                        immune_until = time.time() + IMMUNE_TIME
                        red_light_passed = True

            # ==========================================
            # 舵机控制：提前避障与丝滑回正
            # ==========================================
            target_steer_pwm = SERVO_CENTER
            
            if target_type == "Cone" and best_box is not None and best_ratio > AVOID_MIN_RATIO:
                is_avoiding = True
                cx = best_box[0] + best_box[2] / 2.0
                err_x = (w / 2.0) - cx
                
                # 增益计算：离得越近（ratio大），打角越狠。
                # 最远 0.012 时打角系数很小，平滑切入
                gain_factor = min(1.0, (best_ratio - AVOID_MIN_RATIO) / 0.10 + 0.2)
                avoid_offset = (err_x / (w / 2.0)) * AVOID_GAIN * gain_factor
                
                target_steer_pwm = int(SERVO_CENTER + avoid_offset)
                target_steer_pwm = max(SERVO_CENTER - MAX_STEER_OFFSET, min(SERVO_CENTER + MAX_STEER_OFFSET, target_steer_pwm))
            
            elif time.time() < immune_until and target_yaw is not None and imu.valid:
                target_steer_pwm, last_err = calculate_steer(target_yaw, imu.yaw, last_err)

            # 平滑过渡到目标舵机值，防止抖动（每次最多改变 20000，约 2%）
            steer_step = 20000
            if target_steer_pwm > current_steer_pwm:
                current_steer_pwm = min(target_steer_pwm, current_steer_pwm + steer_step)
            elif target_steer_pwm < current_steer_pwm:
                current_steer_pwm = max(target_steer_pwm, current_steer_pwm - steer_step)

            write_pwm(0, current_steer_pwm)
            write_pwm(1, target_pwm)

            # 画图与录像
            vis = frame.copy()
            if red_light_passed:
                cv2.line(vis, (0, int(h*0.25)), (w, int(h*0.25)), (0, 0, 255), 1)
                
            if best_box:
                bx, by, bw, bh = best_box
                box_color = (0, 0, 255) if state == "STOP" else (0, 255, 255) if state == "SLOW" else (255, 0, 0) if target_type == "Cone" else (0, 255, 0)
                cv2.rectangle(vis, (bx, by), (bx+bw, by+bh), box_color, 2)
                cv2.putText(vis, f"{target_type} {best_ratio:.3f}", (bx, by-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
                
                if is_avoiding:
                    arrow_end_x = int(w/2 + (current_steer_pwm - SERVO_CENTER))
                    cv2.line(vis, (int(w/2), int(h*0.9)), (arrow_end_x, int(h*0.8)), (255, 0, 0), 2)
            
            status_text = f"STATE: {state} | Avoid: {is_avoiding} | PWM: {target_pwm}"
            cv2.putText(vis, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if state=="STOP" else (0, 255, 0), 2)
            video_out.write(vis)

            if frames % 10 == 0:
                print(f"👀 {state:<6} | 目标:{target_type:<6} | 比例:{best_ratio:.3f} | 避障:{is_avoiding}", flush=True)
                
    except KeyboardInterrupt:
        pass
    finally:
        is_running = False
        print("\n🛑 退出...")
        write_pwm(1, MOTOR_NEUTRAL); write_pwm(0, SERVO_CENTER)
        os.system(f"echo 0 > {PWM_CHIP}/pwm1/enable")
        os.system(f"echo 0 > {PWM_CHIP}/pwm0/enable")
        cap.release(); video_out.release()
        print(f"✅ 已完全停车。视频保存在: {out_path}")

if __name__ == "__main__":
    main()
