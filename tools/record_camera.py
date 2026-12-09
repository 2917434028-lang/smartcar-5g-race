#!/usr/bin/env python3
"""XWF 摄像头独立录像工具：无弹窗，防倍速"""

import cv2
import os
import time
from datetime import datetime

# 强制锁定 XWF 摄像头
DEVICE = "/dev/video2" 
WIDTH = 1280
HEIGHT = 720
TARGET_FPS = 30.0

out_dir = os.path.expanduser("~/5G/logs")
os.makedirs(out_dir, exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
out_path = os.path.join(out_dir, f"xwf_record_{timestamp}.mp4")
tmp_path = os.path.join(out_dir, f"xwf_tmp_{timestamp}.mp4")

def main():
    print(f">>> 正在打开 XWF 摄像头: {DEVICE}")
    cap = cv2.VideoCapture(DEVICE, cv2.CAP_V4L2)
    
    if not cap.isOpened():
        print(f"❌ {DEVICE} 打开失败！请检查摄像头是否插好，或者被其他程序占用。")
        return

    # 设置 XWF 参数
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"✅ XWF 相机已启动: {actual_w}x{actual_h}")
    print(f"🎬 正在后台静默录像（请按 Ctrl+C 停止）...")
    print(f"📁 将保存为: {out_path}")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(tmp_path, fourcc, TARGET_FPS, (actual_w, actual_h))

    frame_count = 0
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            out.write(frame)
            frame_count += 1
            
            if frame_count % 100 == 0:
                elapsed = time.time() - start_time
                real_fps = frame_count / elapsed
                print(f"⏺️ 已录: {elapsed:.1f}s | 实际读取: {real_fps:.1f} fps", flush=True)

    except KeyboardInterrupt:
        print("\n🛑 收到 Ctrl+C，正在停止并处理视频...")
    finally:
        cap.release()
        out.release()
        
        total_time = time.time() - start_time
        real_avg_fps = frame_count / total_time if total_time > 0 else 30.0
        
        print(f"\n✅ 录像结束！共 {frame_count} 帧，真实耗时 {total_time:.1f} 秒。")
        print(f"👉 真实平均帧率: {real_avg_fps:.1f} fps")
        
        # 修正时间戳，彻底杜绝加速播放
        if os.path.exists(tmp_path) and frame_count > 0:
            print("⚙️ 正在修正视频时间戳（防倍速）...")
            cmd = f"ffmpeg -y -i {tmp_path} -r {real_avg_fps:.2f} -c:v libx264 {out_path} > /dev/null 2>&1"
            os.system(cmd)
            os.remove(tmp_path)
            print(f"📁 完美视频已保存至: {out_path}")

if __name__ == "__main__":
    main()
