#!/usr/bin/env python3
import os
import time

PWM_PATH = "/sys/class/pwm/pwmchip0/pwm1/duty_cycle"
period = 20000000  # 50Hz

def write_pwm(us):
    ns = int(us * 1000)
    try:
        with open(PWM_PATH, "w") as f:
            f.write(str(ns))
        print(f"\r当前输出: {us} us   ", end="", flush=True)
    except Exception as e:
        print(f"\n写入失败: {e}")

def main():
    print("=== 电调中位微调工具 ===")
    print("确保车轮已悬空！按 w 增加(前进方向)，按 s 减少(后退方向)，按 q 退出。")
    
    # 初始化 PWM
    os.system("echo 0 > /sys/class/pwm/pwmchip0/pwm1/enable")
    os.system(f"echo {period} > /sys/class/pwm/pwmchip0/pwm1/period")
    os.system("echo 1 > /sys/class/pwm/pwmchip0/pwm1/enable")
    
    current_us = 1500
    write_pwm(current_us)
    
    import sys, termios, tty
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(sys.stdin.fileno())
        while True:
            ch = sys.stdin.read(1)
            if ch == 'w':
                current_us += 2  # 每次加 2us
                write_pwm(current_us)
            elif ch == 's':
                current_us -= 2  # 每次减 2us
                write_pwm(current_us)
            elif ch == 'q':
                break
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        print("\n测试结束，自动恢复 1500us")
        write_pwm(1500)
        time.sleep(0.5)
        # 保持使能，不断信号

if __name__ == "__main__":
    main()