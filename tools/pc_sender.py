"""PC 端手柄发送器（配合车上的 pi_receiver.py，TCP 8085）。

摇杆：左摇杆 x/y -> 50Hz 发 "x,y\n"
按键：按下 **X 键** -> 发 "x\n"，车上播报语音（2026-11-19 新增）
      按下 **其它任意键** -> 发 "b\n"，车上急刹（2026-12-03 新增）

急刹为什么不绑固定索引：手柄型号不同，B/Y 的 button 编号对不上；
急刹是安全动作，放宽到"除 X 以外任意键"最稳，误按最多停一下。
只想绑某几个键的话，把下面 ANY_KEY_BRAKE 改成 False，再用 BRAKE_BUTTONS 指定索引。
"""

import os
import socket
import sys
import time

import pygame

# ================= 配置区 =================
PI_IP = os.environ.get("PI_IP", "raspberrypi.local")   # 现场改为车机 IP
PI_PORT = 8085
VOICE_BUTTON = int(os.environ.get("VOICE_BUTTON", "2"))   # X 键索引，见文件头说明
# 急刹：默认"除 X 以外任意键"。想只绑指定键 -> ANY_KEY_BRAKE=0 并设 BRAKE_BUTTONS
ANY_KEY_BRAKE = os.environ.get("ANY_KEY_BRAKE", "1").strip() not in ("0", "false", "False")
BRAKE_BUTTONS = tuple(int(x) for x in
                      os.environ.get("BRAKE_BUTTONS", "1,3").replace(" ", "").split(",") if x)
# ==========================================

pygame.init()
pygame.joystick.init()

if pygame.joystick.get_count() == 0:
    print("❌ 电脑没识别到手柄！请插好接收器或蓝牙连接。")
    sys.exit()

joystick = pygame.joystick.Joystick(0)
joystick.init()
print(f"✅ 成功识别手柄: {joystick.get_name()}")
print(f"   按键数 {joystick.get_numbuttons()}，语音键 = button {VOICE_BUTTON}，急刹键 = button {BRAKE_BUTTONS}")
print(f"   按任意键会打印 [按键] button N，用这个数字校准 VOICE_BUTTON / BRAKE_BUTTONS")

client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client.connect((PI_IP, PI_PORT))
print(f"✅ 已连接到树莓派 {PI_IP}:{PI_PORT}")

last_btn = -1          # 上一帧“第一个按下的键”，仅用于打印校准
last_brake = False     # 上一帧 Y 键状态（独立边沿检测，不受其他键干扰）
try:
    while True:
        pygame.event.pump()

        # 读取左摇杆（Axis 0: 左右方向, Axis 1: 上下油门）
        x = joystick.get_axis(0)
        y = joystick.get_axis(1)

        # 死区（摇杆微小的抖动不发送，防止车乱动）
        if abs(x) < 0.15:
            x = 0.0
        if abs(y) < 0.15:
            y = 0.0

        # ---- 急刹：除语音键 X 以外，任意键按下都急刹 ----
        # 为什么不用固定索引：手柄型号不同，B/Y 的 button 编号对不上（Xbox 是 B=1/Y=3，
        # 但杂牌手柄可能是 0/1/4/5）。急刹是安全动作，放宽到"任意键"最稳：
        # 误按最多停一下，不会冲出去；而语音键必须排除，否则按 X 播报会顺带刹车。
        # 必须独立于"第一个按下的键"：否则先按着别的键再按刹车键会检测不到。
        if ANY_KEY_BRAKE:
            brake_now = any(joystick.get_button(b)
                            for b in range(joystick.get_numbuttons())
                            if b != VOICE_BUTTON)
        else:
            brake_now = any(joystick.get_button(b) for b in BRAKE_BUTTONS
                            if b < joystick.get_numbuttons())
        if brake_now and not last_brake:
            client.send(b"b\n")          # 车端进入急刹锁存
            print("\n🛑 已发送急刹指令 b")
        last_brake = brake_now
        if brake_now:
            y = 0.0                      # 刹车时不再推油门，松键即恢复

        # 结尾带换行：车上按行解析，能把 "x"/"b" 指令和摇杆数据流分开，
        # 否则会拼进上一条 "0.123,0.456" 里变成脏数据。
        client.send(f"{x:.3f},{y:.3f}\n".encode('utf-8'))

        # ---- X 键 -> 播报（边沿触发，按住只发一次）----
        pressed = -1
        for b in range(joystick.get_numbuttons()):
            if joystick.get_button(b):
                pressed = b
                break
        if pressed >= 0 and pressed != last_btn:
            print(f"[按键] button {pressed}")
        if pressed == VOICE_BUTTON and last_btn != VOICE_BUTTON:
            client.send(b"x\n")
            print("🔊 已发送语音指令 x")
        last_btn = pressed

        time.sleep(0.02)  # 50Hz

except KeyboardInterrupt:
    print("\n🛑 断开连接")
    client.close()
