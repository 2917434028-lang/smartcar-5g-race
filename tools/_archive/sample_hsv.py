#!/usr/bin/env python3
"""把挡板放到摄像头前，鼠标点挡板位置，实时打印 HSV。"""
import cv2
import numpy as np

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print(">>> 鼠标点挡板位置，终端打印 HSV；按 q 退出")

def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[y, x]
        b, g, r = frame[y, x]
        print(f"像素({x},{y}): H={h} S={s} V={v}  |  BGR=({b},{g},{r})")

cv2.namedWindow("sample")
cv2.setMouseCallback("sample", on_mouse)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow("sample", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
