"""H65 车道可用性探针（2026-11-19）：掉线兜底前的可行性验证。

问题：H65 是为红绿灯设计的（曝光/对焦/安装角度都不同），能不能看见车道线、
线宽在它视野里是多少 px，决定它能否当巡线兜底。
"""
import cv2
import numpy as np
import yaml
import sys
import os

sys.path.insert(0, "/home/pi/5G")
from vision.pipeline import HoughTracker  # noqa: E402

DEV_H65 = "/dev/v4l/by-id/usb-H65_USB_CAMERA_H65_USB_CAMERA-video-index0"

cfg = yaml.safe_load(open("/home/pi/5G/config.yaml", encoding="utf-8"))
v = dict(cfg["camera"])
v["lane_half_width_px"] = cfg["control"]["lane_half_width_px"]
v.update(cfg["vision"])
v["debug"] = False

cap = cv2.VideoCapture(DEV_H65, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
for _ in range(20):
    cap.read()

tr = HoughTracker(320, 240, v)
seen = 0
spans, errs = [], []
for i in range(40):
    ok, frame = cap.read()
    if not ok or frame is None:
        print("frame %d read fail" % i)
        continue
    small = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
    if i in (0, 20, 39):
        cv2.imwrite("/home/pi/5G/logs/h65_lane_%02d.jpg" % i, frame)
        cv2.imwrite("/home/pi/5G/logs/h65_lane_%02d_320.jpg" % i, small)
    info = tr.detect(small)
    if info.valid:
        seen += 1
        if info.left_px > 0 and info.right_px > 0:
            spans.append(info.right_px - info.left_px)
        errs.append(info.error_px)
        if i < 5:
            print("f%02d valid l=%.1f r=%.1f span=%.1f err=%.1f" % (
                i, info.left_px, info.right_px,
                (info.right_px - info.left_px) if info.right_px > 0 else -1, info.error_px))
    elif i < 5:
        print("f%02d invalid" % i)
cap.release()

print("-" * 60)
print("H65 车道检出: %d/40" % seen)
if spans:
    print("双线跨度: 中位 %.0f 范围 %.0f~%.0f" % (np.median(spans), min(spans), max(spans)))
if errs:
    print("err: 中位 %+.1f 范围 %+.1f~%+.1f" % (np.median(errs), min(errs), max(errs)))
