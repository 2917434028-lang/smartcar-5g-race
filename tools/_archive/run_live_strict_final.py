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

if os.geteuid() != 0:
    os.execvp("sudo", ["sudo", sys.executable] + sys.argv)

# ==========================================
# ⚠️ 极限收紧参数
# ==========================================
SERVO_CENTER = 1475000  
MOTOR_NEUTRAL = 1500000 
PWM_FORWARD = 1600000   # 巡航
PWM_SLOW    = 1545000   # 蠕行
PWM_BRAKE   = 1400000   # 刹车

# 🔥 核心大改：要求红绿灯非常大才触发！
RATIO_SLOW = 0.35       # 框占屏幕 35% 才减速（正常距离大约 2.5 米）
RATIO_STOP = 0.55       # 框占屏幕 55% 才直接刹死（正常距离大约 1.2 米）

PWM_CHIP = "/sys/class/pwm/pwmchip0"
current_servo = SERVO_CENTER
is_running = True

def write_pwm(ch, us):
    try:
        with open(f"{PWM_CHIP}/pwm{ch}/duty_cycle", "w") as f:
            f.write(str(us))
    except: pass

def keyboard_listener():
    global is_running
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
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

def init_pwm():
    for ch in [0, 1]:
        os.system(f"echo 20000000 > {PWM_CHIP}/pwm{ch}/period")
        os.system(f"echo 1 > {PWM_CHIP}/pwm{ch}/enable")
    write_pwm(0, SERVO_CENTER)
    write_pwm(1, MOTOR_NEUTRAL)
    print("✅ 电调就绪，等待 2 秒解锁...")
    time.sleep(2)
    write_pwm(1, PWM_FORWARD) # 强制给油
    time.sleep(0.2)

def is_valid_traffic_light(roi):
    """验证黑框内部是否真的有红黄绿颜色"""
    if roi.size == 0: return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    # 提取红、黄、绿（带一点点亮度要求，防止全黑）
    m_r = cv2.inRange(hsv, (0, 80, 80), (10, 255, 255)) + cv2.inRange(hsv, (160, 80, 80), (180, 255, 255))
    m_g = cv2.inRange(hsv, (35, 80, 80), (90, 255, 255))
    m_y = cv2.inRange(hsv, (10, 80, 80), (35, 255, 255))
    
    # 只要看到其中任意一种颜色，就算真灯
    color_pixels = cv2.countNonZero(m_r) + cv2.countNonZero(m_g) + cv2.countNonZero(m_y)
    
    # 颜色面积必须占黑框的 2% 以上
    return color_pixels > (roi.shape[0] * roi.shape[1] * 0.02)

def main():
    global is_running
    
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    if not cap.isOpened(): cap = cv2.VideoCapture(0)
    if not cap.isOpened(): return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    init_pwm()
    threading.Thread(target=keyboard_listener, daemon=True).start()
    
    state = "CRUISE"
    frames = 0
    stop_start_time = 0
    
    print("\n🏎️ 极限收紧版发车！按 'q' 退出。")
    
    try:
        while is_running:
            ret, frame = cap.read()
            if not ret: continue
            frames += 1
            
            # 视觉找黑框
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            _, mask = cv2.threshold(gray, 65, 255, cv2.THRESH_BINARY_INV)
            
            # 限制只看中间区域
            mask_roi = np.zeros_like(mask)
            mask_roi[0:int(480 * 0.75), int(w * 0.2):int(w * 0.8)] = 255
            mask = cv2.bitwise_and(mask, mask_roi)
            
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            best_ratio = 0.0
            for cnt in cnts:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                if bw > w * 0.03 and bh > 20: # 尺寸放宽一点，防极小噪点
                    aspect = bw / float(bh)
                    if 1.8 < aspect < 4.8:
                        # 要求实心度，防止树枝
                        area = cv2.contourArea(cnt)
                        if area / float(bw * bh) > 0.6:
                            roi = frame[by:by+bh, bx:bx+bw]
                            if is_valid_traffic_light(roi): # 🔥 必须验证有红/黄/绿
                                best_ratio = max(best_ratio, bw / float(w))

            # 状态机
            target_pwm = PWM_FORWARD
            if state == "CRUISE":
                if best_ratio >= RATIO_SLOW:
                    state = "SLOW"
                    print(f"\n⚠️ 帧:{frames} 比例:{best_ratio:.2f} 进入减速区")
            elif state == "SLOW":
                target_pwm = PWM_SLOW
                if best_ratio >= RATIO_STOP:
                    state = "STOP"
                    stop_start_time = time.time()
                    print(f"\n🚨 帧:{frames} 比例:{best_ratio:.2f} 触发急刹！")
            elif state == "STOP":
                target_pwm = PWM_BRAKE
                elapsed = time.time() - stop_start_time
                if elapsed > 0.5:
                    target_pwm = MOTOR_NEUTRAL # 防倒车
                if elapsed > 2.0:
                    state = "PASS"
                    print(f"\n🟢 强制放行...")
            elif state == "PASS":
                target_pwm = PWM_SLOW
                if best_ratio < RATIO_SLOW / 2:
                    state = "CRUISE"

            write_pwm(0, current_servo)
            write_pwm(1, target_pwm)
            
            if frames % 10 == 0:
                print(f"👀 状态:{state:<6} | PWM:{target_pwm:<8} | 比例:{best_ratio:.3f}", flush=True)
                
    except KeyboardInterrupt:
        pass
    finally:
        is_running = False
        write_pwm(1, MOTOR_NEUTRAL)
        os.system(f"echo 0 > {PWM_CHIP}/pwm1/enable")
        os.system(f"echo 0 > {PWM_CHIP}/pwm0/enable")
        cap.release()
        print("✅ 已完全停车。")

if __name__ == "__main__":
    main()
