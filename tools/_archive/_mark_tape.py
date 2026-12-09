import os, sys, time
sys.path.insert(0, "/home/pi/5G"); os.chdir("/home/pi/5G")
import cv2, numpy as np, yaml
from vision.park_tape import detect_park_tape
cfg = yaml.safe_load(open("config.yaml")); cam = cfg["camera"]
crop_r = float(cam.get("lane_crop_ratio", 1.0) or 1.0)
cap = cv2.VideoCapture(cam["device"], cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30); cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
for _ in range(20): cap.read(); time.sleep(0.03)
ok, fr = cap.read(); cap.release()
cut = int(fr.shape[0] * crop_r)
img = cv2.resize(fr[:cut, :], (320, 240))
res = detect_park_tape(img)
big = cv2.resize(img, (960, 720), interpolation=cv2.INTER_NEAREST)
for d in res:
    x1 = int((d.cx - d.w / 2) * 960); x2 = int((d.cx + d.w / 2) * 960)
    y1 = int((d.cy - d.h / 2) * 720); y2 = int((d.cy + d.h / 2) * 720)
    cv2.rectangle(big, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(big, f"cy={d.cy:.2f} d={d.distance_m:.1f}m", (x1, max(14, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
# 标出车头遮挡线（画面底部 12%）与 1m 估计位置
cv2.line(big, (0, 700), (960, 700), (0, 0, 255), 2)
cv2.putText(big, "hood line", (10, 690), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
cv2.imwrite("/tmp/mark_tape.jpg", big)
print("检出", len(res), [(round(d.cx,2), round(d.cy,2), round(d.distance_m,2)) for d in res])
