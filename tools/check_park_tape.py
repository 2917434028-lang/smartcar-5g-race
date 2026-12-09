"""扫录像看黄胶带能不能被检出（2026-11-27）。

用法（车上）：python3 tools/check_park_tape.py [录像路径...]
不传路径则扫 logs/debug 下最大的 3 个 mp4。
输出每个视频的：抽帧数 / 检出帧数 / 最大 cy / 最近距离。
"""
import os, sys, glob, statistics
sys.path.insert(0, "/home/pi/5G"); os.chdir("/home/pi/5G")
import cv2
from vision.park_tape import detect_park_tape

def scan(path, step=5, max_frames=4000):
    cap = cv2.VideoCapture(path)
    n = hit = 0
    cys, ds = [], []
    while True:
        ok, fr = cap.read()
        if not ok or n >= max_frames:
            break
        n += 1
        if n % step:
            continue
        h, w = fr.shape[:2]
        img = cv2.resize(fr[:, : w // 2], (320, 240))
        ts = detect_park_tape(img)
        if ts:
            hit += 1
            for t in ts:
                cys.append(float(getattr(t, "cy", 0.0)))
                d = float(getattr(t, "distance_m", -1) or -1)
                if d > 0:
                    ds.append(d)
    cap.release()
    return n, hit, (max(cys) if cys else -1), (min(ds) if ds else -1)

paths = sys.argv[1:]
if not paths:
    allv = sorted(glob.glob("logs/debug/*.mp4"), key=os.path.getsize, reverse=True)[:3]
    paths = allv
for p in paths:
    if not os.path.exists(p):
        print("跳过", p); continue
    n, hit, mcy, mdis = scan(p)
    print(f"{os.path.basename(p):32s} 帧{n:5d} 检出{hit:4d} 命中率{hit/max(1,n//5+1)*100:5.1f}% "
          f"最大cy={mcy:.2f} 最近={mdis:.2f}m")
