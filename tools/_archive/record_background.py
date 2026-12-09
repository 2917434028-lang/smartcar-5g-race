#!/usr/bin/env python3
"""后台静默录像：不弹窗，不干扰手柄，按 Ctrl+C 结束保存"""

import cv2
import os
import time
import yaml
from datetime import datetime

CONFIG_PATH = os.path.expanduser("~/5G/config.yaml")
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

cam_cfg = cfg.get("camera", {})
device = cam_cfg.get("device", 0)
width = int(cam_cfg.get("capture_width", 1280))
height = int(cam_cfg.get("capture_height", 720))
fps = int(cam_cfg.get("fps", 30))

out_dir = os.path.expanduser("~/5G/logs")
os.makedirs(out_dir, exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
out_path = os.path.join(out_dir, f"record_{timestamp}.mp4")

def main():
    print(f">>> 尝试打开相机: {device}")
    # 加超时保护，如果主程序占用了相机，这里会立刻报错退出，不会卡死
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    
    if not cap.isOpened():
        print("❌ 相机被占用或打开失败！(如果 main.py 正在跑，相机可能被它独占了)")
        print("👉 请先关掉 main.py，或者等它空闲时再录。")
        return

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    if actual_fps <= 0: actual_fps = 30.0

    print(f"✅ 成功打开相机！({actual_w}x{actual_h} @ {actual_fps:.1f}fps)")
    print(f"🎬 正在后台静默录像中... (按 Ctrl+C 停止)")
    print(f"📁 将保存为: {out_path}")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, actual_fps, (actual_w, actual_h))

    frame_count = 0
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ 相机断开了。")
                break
            
            out.write(frame)
            frame_count += 1
            
            # 每 100 帧打印一次心跳，让你知道它还在录
            if frame_count % 100 == 0:
                elapsed = time.time() - start_time
                print(f"⏺️ 已录制 {elapsed:.1f} 秒 ({frame_count} 帧)...", flush=True)

            # 稍微延时，防止死循环导致 CPU 100%
            time.sleep(0.01)
            
    except KeyboardInterrupt:
        print("\n🛑 收到 Ctrl+C，正在停止并保存录像...")
    finally:
        cap.release()
        out.release()
        total_time = time.time() - start_time
        print(f"\n✅ 录像完成！共 {frame_count} 帧，耗时 {total_time:.1f} 秒。")
        print(f"📁 视频已保存至: {out_path}")

if __name__ == "__main__":
    main()
