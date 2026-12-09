#!/usr/bin/env python3
import pygame
pygame.init()
pygame.joystick.init()
joy = pygame.joystick.Joystick(0)
joy.init()
print("手柄名称：", joy.get_name())
print("轴数量：", joy.get_numaxes())
while True:
    pygame.event.pump()
    axes = [joy.get_axis(i) for i in range(joy.get_numaxes())]
    print("\r轴值：", axes, end="")
