#!/usr/bin/env python3
import os
import sys
import time

# 1. 自动修复 PWM 硬件节点
def fix_pwm():
    print("🔧 正在重置底层 PWM 硬件...")
    os.system("echo 0 > /sys/class/pwm/pwmchip0/pwm0/enable 2>/dev/null")
    os.system("echo 0 > /sys/class/pwm/pwmchip0/pwm1/enable 2>/dev/null")
    time.sleep(0.5)
    os.system("echo 1 > /sys/class/pwm/pwmchip0/pwm0/enable 2>/dev/null")
    os.system("echo 1 > /sys/class/pwm/pwmchip0/pwm1/enable 2>/dev/null")
    time.sleep(0.5)
    
    for ch in [0, 1]:
        path = f"/sys/class/pwm/pwmchip0/pwm{ch}"
        if not os.path.exists(path):
            print(f"⚙️ 重新导出通道 {ch}")
            os.system(f"echo {ch} > /sys/class/pwm/pwmchip0/export")
        os.system(f"echo 20000000 > {path}/period")
        os.system(f"echo 1 > {path}/enable")
    print("✅ PWM 修复完成！")

fix_pwm()

# 2. 直接运行我们之前调好的测试脚本 (这里用最简单的逻辑，确保车能动)
import cv2
import numpy as np

SERVO_CENTER = 1475000
MOTOR_NEUTRAL = 1500000
PWM_FORWARD = 1560000
PWM_STOP = 1000000

def write_pwm(ch, us):
    try:
        with open(f"/sys/class/pwm/pwmchip0/pwm{ch}/duty_cycle", "w") as f:
            f.write(str(us))
    except: pass

print("🎥 正在打开摄像头...")
cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ 摄像头打不开")
    sys.exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("🏎️ 电调解锁中，等待 2 秒...")
write_pwm(0, SERVO_CENTER)
write_pwm(1, MOTOR_NEUTRAL)
time.sleep(2)

print("🚀 开始巡航！按 'q' 键退出并刹车。")
write_pwm(1, PWM_FORWARD)

frames = 0
try:
    while True:
        ret, frame = cap.read()
        if not ret: continue
        frames += 1
        
        # 这里用最简单的方式让它一直跑，不卡死
        # 如果你想测试红绿灯，这里就是加逻辑的地方
        
        if frames % 30 == 0:
            print(f"正在运行... 已处理 {frames} 帧")
            
        # 按 q 退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
except KeyboardInterrupt:
    pass
finally:
    print("\n🛑 刹车退出...")
    write_pwm(1, MOTOR_NEUTRAL)
    write_pwm(1, PWM_STOP)
    time.sleep(0.3)
    write_pwm(1, MOTOR_NEUTRAL)
    cap.release()
    cv2.destroyAllWindows()
    print("✅ 已停车。")
