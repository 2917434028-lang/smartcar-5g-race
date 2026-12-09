#!/usr/bin/env python3
"""手柄底层控制：极速1650，起步补偿1570"""

import os
import sys
import time
import pygame

# ==========================================
# ⚠️ 手感参数区
# ==========================================
SERVO_CENTER = 1490000
SERVO_LEFT   = 1770000
SERVO_RIGHT  = 1170000

MOTOR_NEUTRAL = 1510000 # 电调中位 1510us

# 前进参数
MOTOR_FORWARD = 1650000 # 前进极速 1650us
MOTOR_START_FWD = 1570000 # 前进起步补偿 1570us

# 后退参数
MOTOR_BACK    = 1300000 # 后退极速 1300us
MOTOR_START_BACK = 1400000 # 后退起步补偿 1400us
# ==========================================

DEADZONE = 0.08

def write_sysfs(path, value):
    try:
        with open(os.path.join("/sys/class/pwm/pwmchip0", path), "w") as f:
            f.write(str(value))
    except Exception:
        pass

def init_pwm():
    for ch in [0, 1]:
        if not os.path.exists(f"/sys/class/pwm/pwmchip0/pwm{ch}"):
            try: write_sysfs("export", ch)
            except: pass
        write_sysfs(f"pwm{ch}/period", 20000000)
        write_sysfs(f"pwm{ch}/enable", 0)
    
    for _ in range(5):
        write_sysfs(f"pwm0/duty_cycle", SERVO_CENTER)
        write_sysfs(f"pwm1/duty_cycle", MOTOR_NEUTRAL)
        time.sleep(0.1)
        
    write_sysfs(f"pwm0/enable", 1)
    write_sysfs(f"pwm1/enable", 1)

def map_steer(x):
    if x < 0:
        val = SERVO_CENTER + (-x) * (SERVO_LEFT - SERVO_CENTER)
    else:
        val = SERVO_CENTER - x * (SERVO_CENTER - SERVO_RIGHT)
    return int(val)

def map_speed(y):
    """带强力起步补偿的非线性映射"""
    if y > 0:
        # 前进：把 (0.08~1.0) 映射到 (1550~1580)
        ratio = (y - DEADZONE) / (1.0 - DEADZONE)
        val = MOTOR_START_FWD + ratio * (MOTOR_FORWARD - MOTOR_START_FWD)
    elif y < 0:
        # 后退：把 (0.08~1.0) 映射到 (1400~1300)
        ratio = (-y - DEADZONE) / (1.0 - DEADZONE)
        val = MOTOR_START_BACK - ratio * (MOTOR_START_BACK - MOTOR_BACK)
    else:
        val = MOTOR_NEUTRAL
    return int(val)

def main():
    pygame.init()
    pygame.joystick.init()
    joy = pygame.joystick.Joystick(0)
    joy.init()
    
    print("⚙️ 正在初始化硬件 PWM...")
    init_pwm()
    print("🎮 动力升级版已开启 (极速1650，起步1570)")

    last_servo = SERVO_CENTER
    last_motor = MOTOR_NEUTRAL

    try:
        while True:
            pygame.event.pump()
            
            raw_x = joy.get_axis(0)
            raw_y = -joy.get_axis(1) 

            x = 0.0 if abs(raw_x) < DEADZONE else raw_x
            y = 0.0 if abs(raw_y) < DEADZONE else raw_y

            target_servo = map_steer(x)
            target_motor = map_speed(y)

            if abs(target_servo - last_servo) > 5000:
                write_sysfs("pwm0/duty_cycle", target_servo)
                last_servo = target_servo
                
            if abs(target_motor - last_motor) > 5000:
                write_sysfs("pwm1/duty_cycle", target_motor)
                last_motor = target_motor

            print(f"\r🕹️ X={x:+.2f} Y={y:+.2f} | 舵机:{target_servo//1000:4d}us | 电调:{target_motor//1000:4d}us   ", end="")

            if joy.get_button(1):
                print("\n🛑 收到退出指令")
                break
                
            time.sleep(0.03)
            
    except KeyboardInterrupt:
        print("\n⚠️ 手动中断")
    finally:
        print("\n安全退出，归中...")
        write_sysfs("pwm1/duty_cycle", MOTOR_NEUTRAL)
        write_sysfs("pwm0/duty_cycle", SERVO_CENTER)
        time.sleep(0.2)
        write_sysfs("pwm1/enable", 0)
        write_sysfs("pwm0/enable", 0)
        pygame.quit()

if __name__ == "__main__":
    main()