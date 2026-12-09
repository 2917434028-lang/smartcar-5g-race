#!/usr/bin/env python3
"""使用录制的视频测试红绿灯识别（双灯为主，单大亮灯为辅）"""

import cv2
import os
import sys
import numpy as np

# 引入你的视觉模块
sys.path.insert(0, '/home/pi/5G')
from vision import signal

VIDEO_PATH = "/home/pi/5G/logs/record_20261106_195141.mp4"
OUT_PATH = "/home/pi/5G/logs/debug/test_traffic_result.mp4"

def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"❌ 找不到视频: {VIDEO_PATH}")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"🎬 开始测试视频: {VIDEO_PATH}")
    print(f"📏 分辨率: {w}x{h} @ {fps}fps")
    
    # 视频压缩一下方便播放
    out_w, out_h = 640, int(640 * h / w)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUT_PATH, fourcc, fps, (out_w, out_h))

    frames = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            frames += 1
            
            # 🔥 调用你的核心视觉逻辑
            # 注意：你的 signal.detect_signal 需要传入 BGR 图像和 cfg
            # 如果你 config 里有特殊的 signal 配置，可以在这里传，这里我们传个空字典
            dets, sig_state = signal.detect_signal(frame, {})

            # 画框
            disp = frame.copy()
            
            if sig_state.state != "unknown":
                # 画出红绿灯大框
                x1 = int((sig_state.cx - sig_state.w_box / 2) * w)
                y1 = int((sig_state.cy - sig_state.h_box / 2) * h)
                x2 = int((sig_state.cx + sig_state.w_box / 2) * w)
                y2 = int((sig_state.cy + sig_state.h_box / 2) * h)
                
                color = (0, 0, 255) if sig_state.state == "red" else \
                        (0, 255, 0) if sig_state.state == "green" else (0, 255, 255)
                
                cv2.rectangle(disp, (x1, y1), (x2, y2), color, 3)
                
                # 在大框上方写状态、灯孔数、高度
                text = f"{sig_state.state.upper()} | Lamps:{sig_state.num_lamps} | h:{sig_state.h:.2f}"
                cv2.putText(disp, text, (x1, max(20, y1 - 10)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                # 终端打印
                if frames % 30 == 0:
                    print(f"帧 {frames}: 状态={sig_state.state}, 灯孔数={sig_state.num_lamps}, 高度={sig_state.h:.3f}")
            else:
                cv2.putText(disp, "Searching...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            # 缩小画面写入视频
            show = cv2.resize(disp, (out_w, out_h))
            out.write(show)

    except KeyboardInterrupt:
        print("\n手动中断")
    finally:
        cap.release()
        out.release()
        print(f"\n✅ 测试结束！共处理 {frames} 帧。")
        print(f"👉 结果视频已保存: {OUT_PATH}")

if __name__ == "__main__":
    main()
