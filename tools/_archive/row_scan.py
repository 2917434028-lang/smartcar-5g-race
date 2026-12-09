#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''逐行白线真值扫描 + 流水线选线对拍（车不动，不发 PWM）'''
import sys, os, cv2, numpy as np, yaml
sys.path.insert(0, '/home/pi/5G')
from vision.pipeline import VisionPipeline

cfg = yaml.safe_load(open('/home/pi/5G/config.yaml', encoding='utf-8'))
vcfg = dict(cfg['camera'])
vcfg['lane_half_width_px'] = cfg['control'].get('lane_half_width_px', 115.0)
vcfg.update(cfg.get('vision', {}) or {})
vcfg['debug'] = False
pipe = VisionPipeline(vcfg)

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
for _ in range(2):
    cap.read()

ROWS = (120, 150, 180, 200, 220, 235)

def white_runs(row):
    '''一行里的白色线段中心 x 列表（白度 W=V-0.5S，行内自适应门限）'''
    thr = max(120.0, float(np.percentile(row, 85)))
    mask = row >= thr
    xs, inrun, st = [], False, 0
    for x in range(len(mask)):
        if mask[x] and not inrun:
            inrun, st = True, x
        elif not mask[x] and inrun:
            inrun = False
            if 2 <= x - st <= 30:
                xs.append((st + x - 1) // 2)
    if inrun and 2 <= len(mask) - st <= 30:
        xs.append((st + len(mask) - 1) // 2)
    return xs

for i in range(25):
    ok, frame = cap.read()
    if not ok:
        continue
    small = cv2.resize(frame, (320, 240))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    W = v.astype(np.int16) - (s.astype(np.int16) // 2)
    perc = pipe.process(frame)
    lane = perc.lane
    tr = pipe.last_trace or {}
    print('f%02d engine=%s py=%s l=%.1f r=%.1f err=%.1f hw=%.1f' % (
        i, tr.get('engine'), tr.get('py'), lane.left_px, lane.right_px,
        lane.error_px, float(tr.get('hw', 0) or 0)))
    for y in ROWS:
        print('   y=%3d whites at %s' % (y, white_runs(W[y])))
cap.release()
