#!/usr/bin/env python3
"""手柄抓取打印工具，只读取，不控制硬件"""
import pygame
import time

pygame.init()
pygame.joystick.init()

if pygame.joystick.get_count() == 0:
    print("❌ 没有找到手柄！")
    exit(1)

joy = pygame.joystick.Joystick(0)
joy.init()
print(f"✅ 手柄名称：{joy.get_name()}")
print(f"轴数量：{joy.get_numaxes()} | 按键数量：{joy.get_numbuttons()}")
print("👉 操作摇杆/按键，观察输出，Ctrl+C退出\n")

try:
    while True:
        pygame.event.pump()
        # 读取所有轴
        axes = [joy.get_axis(i) for i in range(joy.get_numaxes())]
        # 读取所有按键
        buttons = [joy.get_button(i) for i in range(joy.get_numbuttons())]

        print(f"\r轴: {axes} | 按键: {buttons}", end="")
        time.sleep(0.02)

except KeyboardInterrupt:
    print("\n\n✅ 停止抓取")
finally:
    pygame.quit()
