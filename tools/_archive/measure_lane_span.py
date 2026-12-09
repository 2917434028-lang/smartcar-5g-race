"""量真实车道跨度：读最新录像，跑 centroid 检测，统计 left/right 间距。"""
import sys, os, glob, statistics
sys.path.insert(0, "/home/pi/5G"); os.chdir("/home/pi/5G")
import numpy as np, cv2, yaml
from vision.lane_centroid import CentroidTracker

cfg = yaml.safe_load(open("config.yaml"))
v = dict(cfg["camera"]); v.update(cfg["vision"]); v["debug"] = False
v["lane_half_width_px"] = cfg["control"]["lane_half_width_px"]
tr = CentroidTracker(half_width_px=v.get("centroid_half_width_px", 70.0))

vids = sorted(glob.glob("logs/debug/run_*.mp4"), key=os.path.getmtime)
if not vids:
    print("没有录像"); raise SystemExit(1)
path = vids[-1]
print("录像:", path)
cap = cv2.VideoCapture(path)
spans, ls, rs, total, dual = [], [], [], 0, 0
i = 0
while True:
    ok, fr = cap.read()
    if not ok: break
    i += 1
    total += 1
    if i % 3: continue
    h, w = fr.shape[:2]
    img = fr[:, : w // 2]
    img = cv2.resize(img, (320, 240))
    ln = tr.detect(img)
    L, R = float(ln.left_px), float(ln.right_px)
    if L > 0: ls.append(L)
    if R > 0: rs.append(R)
    if L > 0 and R > 0:
        dual += 1
        spans.append(R - L)
cap.release()

print(f"总帧 {total}  双线 {dual}")
if spans:
    ss = sorted(spans)
    print(f"跨度 R-L: 中位 {statistics.median(spans):.0f}px  均值 {statistics.mean(spans):.0f}  "
          f"P10 {ss[len(ss)//10]:.0f}  P90 {ss[len(ss)*9//10]:.0f}  样本 {len(spans)}")
    print(f"当前 centroid_half_width_px = {v.get('centroid_half_width_px')}")
    print(f"建议 half = 中位/2 = {statistics.median(spans)/2:.0f}")
else:
    print("没有双线帧，无法量跨度")
if ls: print(f"左线 x 中位 {statistics.median(ls):.0f}   右线 x 中位 {statistics.median(rs) if rs else -1:.0f}")
