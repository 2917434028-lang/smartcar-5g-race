"""黄胶带现场诊断（2026-11-27）：逐级打印掩码/轮廓，定位卡在哪一步。

用法（车上，先把 main.py 停掉）：
    cd /home/pi/5G && python3 tools/diag_park_tape.py          # 读 5 帧
    python3 tools/diag_park_tape.py 10                          # 读 10 帧
"""
import os, sys, time
sys.path.insert(0, "/home/pi/5G"); os.chdir("/home/pi/5G")
import cv2, numpy as np, yaml
from vision import park_tape as PT
from vision.park_tape import detect_park_tape, _yellow_mask

cfg = yaml.safe_load(open("config.yaml"))
cam = cfg["camera"]
dev = cam.get("device")
crop_r = float(cam.get("lane_crop_ratio", 1.0) or 1.0)
W, H = 1280, 720

print(f"相机 {dev}  {W}x{H}  crop={crop_r}")
cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
if not cap.isOpened():
    print("!! 相机打不开（main.py 还在跑？）"); raise SystemExit(1)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
for _ in range(20):          # 丢掉自动曝光爬升的前几帧
    cap.read(); time.sleep(0.03)

n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
print(f"\n阈值: GB_MIN={PT.GB_MIN} MIN_AREA={PT.MIN_AREA} "
      f"MIN_LONG={PT.MIN_LONG_PX} MIN_THICK={PT.MIN_THICK_PX} "
      f"cx门=[{PT.TAPE_CX_MIN},{PT.TAPE_CX_MAX}] ROI_TOP={PT.ROI_TOP_RATIO}")
hits = 0
for i in range(n):
    ok, fr = cap.read()
    if not ok:
        print("读帧失败"); break
    cut = int(fr.shape[0] * crop_r)
    img = cv2.resize(fr[:cut, :], (320, 240))
    # 2026-11-27 11:52：同时用**未裁剪全幅**测一遍，判断近处胶带是不是被 crop 裁掉了
    img_raw = cv2.resize(fr, (320, 240))
    r_raw = detect_park_tape(img_raw)
    _m_raw = _yellow_mask(img_raw[int(240 * PT.ROI_TOP_RATIO):240, :])
    print(f"    [全幅] 黄像素 {int((_m_raw>0).sum())}  检出 {len(r_raw)}"
          + (f"  cy={r_raw[0].cy:.2f} d={r_raw[0].distance_m:.2f}m" if r_raw else ""))
    hh, ww = img.shape[:2]
    roi_top = int(hh * PT.ROI_TOP_RATIO)
    mask = _yellow_mask(img[roi_top:hh, :])
    px = int((mask > 0).sum())
    res = detect_park_tape(img)
    hits += 1 if res else 0
    _info = "  ".join(f"cy={d.cy:.2f} d={d.distance_m:.2f}m cx={d.cx:.2f}"
                      for d in res[:2])
    print(f"\n--- 帧{i}  黄像素 {px}  最终检出 {len(res)}  {_info} ---")
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:4]
    for c in cnts:
        area = cv2.contourArea(c)
        x, y, bw, bh = cv2.boundingRect(c)
        (_rc, (rw, rh), _ang) = cv2.minAreaRect(c)
        cx = (x + bw / 2.0) / ww
        why = []
        if area < PT.MIN_AREA: why.append("面积小")
        if max(rw, rh) < PT.MIN_LONG_PX: why.append("不够长")
        if min(rw, rh) < PT.MIN_THICK_PX: why.append("不够厚")
        if not (PT.TAPE_CX_MIN <= cx <= PT.TAPE_CX_MAX): why.append("横向越界")
        print(f"    area={area:6.0f} 长={max(rw,rh):5.1f} 厚={min(rw,rh):4.1f} "
              f"cx={cx:.2f} bbox=({x},{y},{bw},{bh})  {'通过' if not why else '滤:'+','.join(why)}")
    if i < 3:
        cv2.imwrite(f"/tmp/tape_img_{i}.jpg", img)
        cv2.imwrite(f"/tmp/tape_mask_{i}.jpg", mask)
        cv2.imwrite(f"/tmp/tape_full_{i}.jpg", cv2.resize(fr, (640, 360)))
cap.release()
print(f"\n=== {n} 帧中检出 {hits} 帧 ===")
