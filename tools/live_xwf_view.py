#!/usr/bin/env python3
import cv2
import yaml
import time
import sys

def main():
    try:
        with open("/home/pi/5G/config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except FileNotFoundError:
        print("❌ 找不到 config.yaml")
        return

    device = cfg.get("camera", {}).get("device", "/dev/video0")
    # 为了画面流畅，强制用 640x480 预览
    width = 640
    height = 480

    print(f"📸 正在打开相机: {device}")
    print(f"📏 预览分辨率: {width}x{height}")

    # 使用 V4L2 后端打开相机，这是树莓派上最稳定且最低延迟的方式
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        print("❌ 相机打开失败！请确保 main.py 已停止，且摄像头连接正常。")
        return

    # 设置相机参数
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("✅ 相机已就绪。按 'q' 键退出窗口。")

    # 用于计算 FPS
    prev_time = time.time()
    fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ 无法读取画面，可能掉线了。")
                break

            # 计算实时帧率
            current_time = time.time()
            dt = current_time - prev_time
            if dt > 0:
                fps = 1.0 / dt
            prev_time = current_time

            # 在画面上打印实时 FPS
            cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            # 显示窗口
            cv2.imshow("XWF Real-time View", frame)

            # 监听键盘输入，按 q 退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\n🛑 手动中断")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("✅ 已关闭预览窗口。")

if __name__ == "__main__":
    main()
