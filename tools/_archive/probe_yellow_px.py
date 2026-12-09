"""诊断：画面里到底有没有"偏黄"的像素，以及它的 BGR/HSV 落在哪（2026-11-27）。

回答"是不是反光把黄胶带照白了"：如果 G-B 只有 5~40、S 掉到 30~90，就是反光。
用法：cd /home/pi/5G && python3 tools/probe_yellow_px.py
"""
import os, sys, time
sys.path.insert(0, "/home/pi/5G"); os.chdir("/home/pi/5G")
import cv2, numpy as np, yaml

cfg = yaml.safe_load(open("config.yaml"))
cam = cfg["camera"]; dev = cam.get("device")
crop_r = float(cam.get("lane_crop_ratio", 1.0) or 1.0)
cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
if not cap.isOpened():
    print("相机打不开"); raise SystemExit(1)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30); cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
for _ in range(20):
    cap.read(); time.sleep(0.03)

for idx in range(3):
    ok, fr = cap.read()
    if not ok: break
    cut = int(fr.shape[0] * crop_r)
    img = cv2.resize(fr[:cut, :], (320, 240))
    b = img[:, :, 0].astype(np.int16); g = img[:, :, 1].astype(np.int16); r = img[:, :, 2].astype(np.int16)
    gb = g - b
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0].astype(np.int16), hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)

    print(f"\n=== 帧{idx} ===")
    print(f"整图亮度 V: 中位 {np.median(V):.0f}  过曝(V>=250) {(V>=250).mean()*100:.1f}%")
    print(f"G-B 分布: max {gb.max()}  P99 {np.percentile(gb,99):.0f}  P95 {np.percentile(gb,95):.0f}  中位 {np.median(gb):.0f}")
    for lo, hi in ((10,20),(20,30),(30,42),(42,60),(60,255)):
        m = (gb>=lo)&(gb<hi)
        print(f"   G-B {lo:3d}~{hi:3d}: {int(m.sum()):6d} px")

    # 最"黄"的一批像素长什么样
    flat = np.argsort(gb.ravel())[-8:]
    print("  最黄 8 个像素 (B,G,R / H,S,V):")
    for f in flat[::-1]:
        y, x = divmod(int(f), 320)
        print(f"    ({x:3d},{y:3d})  BGR=({img[y,x,0]:3d},{img[y,x,1]:3d},{img[y,x,2]:3d})  "
              f"HSV=({H[y,x]:3d},{S[y,x]:3d},{V[y,x]:3d})  G-B={gb[y,x]}")

    # 松弛判据：H 在黄区(15~45)、V 高、S 中等
    loose = (H>=15)&(H<=45)&(V>=120)&(S>=30)&(gb>=15)
    print(f"松弛判据(H15-45,V>=120,S>=30,G-B>=15): {int(loose.sum())} px")
    n, lab, stats, cent = cv2.connectedComponentsWithStats(loose.astype(np.uint8), 8)
    blobs = sorted([s for s in stats[1:] if s[4] >= 60], key=lambda s: -s[4])[:3]
    for s in blobs:
        x, y, bw, bh, area = s
        print(f"   连通域 area={area} bbox=({x},{y},{bw},{bh}) cx={(x+bw/2)/320:.2f} cy={(y+bh/2)/240:.2f}")

    cv2.imwrite(f"/tmp/ylo_{idx}.jpg", cv2.applyColorMap(
        np.clip(gb * 4 + 60, 0, 255).astype(np.uint8), cv2.COLORMAP_JET))
    cv2.imwrite(f"/tmp/yimg_{idx}.jpg", img)
cap.release()
print("\n已存 /tmp/ylo_*.jpg（G-B 热力图）和 /tmp/yimg_*.jpg")
