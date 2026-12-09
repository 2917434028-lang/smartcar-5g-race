#!/usr/bin/env python3
# 红绿灯检测 v9：黑面板定位 + 红绿颜色签名 + 镜头格白芯判亮
import cv2
import numpy as np
import os, glob, argparse

ROI_TOP, ROI_BOT = 0.0, 0.85
V_DARK = 80
V_WHITE, S_WHITE = 248, 50

def detect(frame):
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    roi = np.zeros((h, w), np.uint8); roi[int(h*ROI_TOP):int(h*ROI_BOT), :] = 255
    dark = ((V < V_DARK).astype(np.uint8)*255) & roi
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9,9),np.uint8))
    cs, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cs:
        x, y, bw, bh = cv2.boundingRect(c)
        a = cv2.contourArea(c)
        if a < 0.0006*w*h or bw*bh > 0.5*w*h: continue
        if not (1.6 <= bw/float(bh) <= 7.0): continue
        if a/(bw*bh) < 0.45: continue
        if x <= 0.03*w or x+bw >= 0.97*w: continue
        lens_r = int(bh*0.42)
        ok = True
        for i, ok_hue in ((0, lambda m: m<=45 or m>=150), (2, lambda m: 50<=m<=120)):
            cx = x + (i+0.5)*bw/3.0; cy = y + bh*0.5
            x0,x1 = max(0,int(cx-lens_r)), min(w,int(cx+lens_r))
            y0,y1 = max(0,int(cy-lens_r)), min(h,int(cy+lens_r))
            ch, cs_, cv_ = H[y0:y1,x0:x1], S[y0:y1,x0:x1], V[y0:y1,x0:x1]
            satm = (cs_>=60)&(cv_>=70)
            if satm.sum() < 8: ok = False; break
            med = float(np.median(ch[satm]))
            if not ok_hue(med): ok = False; break
        if not ok: continue
        if best is None or a > best[0]: best = (a, x, y, bw, bh)
    if best is None: return None, None, None
    _, hx, hy, hw, hh = best
    lens_r = hh*0.42
    cells = []
    for i in range(3):
        cx = hx + (i+0.5)*hw/3.0; cy = hy + hh*0.5
        x0,x1 = max(0,int(cx-lens_r)), min(w,int(cx+lens_r))
        y0,y1 = max(0,int(cy-lens_r)), min(h,int(cy+lens_r))
        cv_, cs_, ch_ = V[y0:y1,x0:x1], S[y0:y1,x0:x1], H[y0:y1,x0:x1]
        ca = max(1, cv_.size)
        wm = ((cv_>=V_WHITE)&(cs_<S_WHITE)).astype(np.uint8)
        nlab, _, stats, _ = cv2.connectedComponentsWithStats(wm, connectivity=8)
        biggest = int(stats[1:,cv2.CC_STAT_AREA].max()) if nlab>1 else 0
        satm = (cs_>=70)&(cv_>=90)
        med = float(np.median(ch_[satm])) if satm.sum()>=20 else -1
        cells.append((biggest, float(cv_.mean()), med, ca))
    lit = [i for i,(b,mv,mh,ca) in enumerate(cells) if b >= max(12, 0.015*ca)]
    label = None
    if lit:
        i = max(lit, key=lambda j: cells[j][0])
        mh = cells[i][2]
        if mh >= 0:
            if mh<=45 or mh>=150: label = "RED"
            elif 45<mh<=110: label = "GREEN"
    return (hx,hy,hw,hh), label, cells

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="")
    ap.add_argument("--dump", type=int, default=0)
    args = ap.parse_args()
    if args.video:
        path = os.path.expanduser(args.video)
    else:
        vids = glob.glob(os.path.expanduser("~/5G/logs/*.mp4"))
        if not vids:
            print("找不到视频"); return
        path = max(vids, key=os.path.getmtime)
    print("测试视频:", path)
    cap = cv2.VideoCapture(path)
    out_dir = os.path.expanduser("~/5G/logs/debug")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "test_only_result.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    fi = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        fi += 1
        box, label, cells = detect(frame)
        if box is not None:
            hx, hy, hw, hh = box
            cv2.rectangle(frame, (hx, hy), (hx+hw, hy+hh), (0, 255, 255), 2)
            for i, (big, mv, mh, ca) in enumerate(cells):
                cx = int(hx + (i+0.5)*hw/3.0); cy = int(hy + hh*0.5)
                r = int(hh*0.42)
                cv2.circle(frame, (cx, cy), r, (255, 200, 0), 1)
                cv2.putText(frame, "%d:%d" % (i, big), (cx-r, cy-r-4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1)
            if label:
                c = (0,0,255) if label == "RED" else (0,255,0)
                cv2.rectangle(frame, (hx, hy), (hx+hw, hy+hh), c, 3)
                cv2.putText(frame, label, (hx, hy-12),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, c, 3)
        if args.dump and fi % args.dump == 0:
            cv2.imwrite(os.path.join(out_dir, "v9_%05d.jpg" % fi), frame)
        out.write(frame)
    cap.release(); out.release()
    print("完成:", out_path)

if __name__ == "__main__":
    main()
