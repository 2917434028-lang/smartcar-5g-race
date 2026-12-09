import cv2
import yaml
import time

with open("/home/pi/5G/config.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
device = cfg.get("camera", {}).get("device", "/dev/video0")

cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# 预热
for _ in range(10): cap.read()
ret, frame = cap.read()
cap.release()

if ret:
    cv2.imwrite("/home/pi/5G/logs/debug/live_snap.jpg", frame)
    print("✅ 抓拍成功！去左侧 logs/debug/ 下载 live_snap.jpg")
