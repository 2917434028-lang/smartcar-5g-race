#!/usr/bin/env python3
import os
import re

base_dir = "/home/pi/5G"
files_to_check = [
    "camera.py",
    "main.py",
    "vision/thread.py",
    "vision/pipeline.py",
    "mission/state_machine.py",
    "vision/signal.py"
]

print("🔍 正在排查代码...\n")

# 1. 查摄像头切换
print("=================== 1. 摄像头相关代码 ===================")
for f in ["camera.py", "main.py", "vision/thread.py", "vision/pipeline.py"]:
    path = os.path.join(base_dir, f)
    if not os.path.exists(path):
        print(f"❌ 找不到 {f}")
        continue
    with open(path, "r", encoding="utf-8") as file:
        lines = file.readlines()
    for i, line in enumerate(lines):
        if re.search(r"XWF|video2|switch_cam|open_cam|reopen|device", line):
            print(f"[{f}:{i+1}] {line.strip()}")

# 2. 查视觉调用
print("\n=================== 2. 视觉信号调用代码 ===================")
for f in ["vision/thread.py", "vision/pipeline.py"]:
    path = os.path.join(base_dir, f)
    if not os.path.exists(path): continue
    with open(path, "r", encoding="utf-8") as file:
        lines = file.readlines()
    for i, line in enumerate(lines):
        if re.search(r"detect_signal|signal_state|xwf_signal|cap.read", line):
            print(f"[{f}:{i+1}] {line.strip()}")

# 3. 查状态机斑马线逻辑
print("\n=================== 3. 状态机斑马线切巡航逻辑 ===================")
sm_path = os.path.join(base_dir, "mission/state_machine.py")
if os.path.exists(sm_path):
    with open(sm_path, "r", encoding="utf-8") as file:
        content = file.read()
    match = re.search(r"def _st_crosswalk_stop.*?(?=def |$)", content, re.DOTALL)
    if match:
        print(match.group(0).strip())
    else:
        print("❌ 没找到 _st_crosswalk_stop 函数")

# 4. 查 signal.py 里的红绿灯检测核心
print("\n=================== 4. vision/signal.py 文件内容前30行 ===================")
sig_path = os.path.join(base_dir, "vision/signal.py")
if os.path.exists(sig_path):
    with open(sig_path, "r", encoding="utf-8") as file:
        for i, line in enumerate(file.readlines()[:30]):
            print(f"[{i+1}] {line.rstrip()}")
else:
    print("❌ 找不到 vision/signal.py")
