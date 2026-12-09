#!/usr/bin/env python3
"""黑胶带专用探针：固定阈值提取 + 形态学强连断线（修复录像拼接Bug）。"""
from __future__ import annotations
import argparse, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

W, H = 640, 480
ROI_TOP = 0.65          
ROI_BOTTOM = 0.85       

def get_tape_mask(img):
    y1, y2 = int(H * ROI_TOP), int(H * ROI_BOTTOM)
    roi = img[y1:y2, :]
    
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 固定阈值！只要灰度低于 80（黑胶带），直接抓出来
    _, dark = cv2.threshold(blur, 80, 255, cv2.THRESH_BINARY_INV)
    
    # 形态学闭运算（把断掉的胶带强行粘起来）
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, k_close)
    
    # 轮廓过滤：过滤掉太细碎的噪点
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_dark = np.zeros_like(dark)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        if 3 <= w <= 150 and h > 10: 
            cv2.drawContours(clean_dark, [cnt], -1, 255, -1)
            
    return roi, clean_dark, y1, y2

def find_tape_centers(mask):
    col = mask.sum(axis=0).astype(np.float32) / 255.0
    
    left_limit = int(W * 0.40)  # 256
    right_limit = int(W * 0.60) # 384
    
    lx = int(np.argmax(col[:left_limit]))
    rx = int(np.argmax(col[right_limit:])) + right_limit
    
    if col[lx] < 10 or col[rx] < 10:
        return None, None
        
    return lx, rx

def follow(cap):
    l, r = W * 0.3, W * 0.7
    errs = []
    video_path = os.path.join(ROOT, "logs", "debug", "tile_probe_record.avi")
    os.makedirs(os.path.dirname(video_path), exist_ok=True)
    out_writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'MJPG'), 20.0, (W * 2, H))
    
    print("🔴 固定阈值版启动！看看右边的白线连上了没有！")
    try:
        while True:
            ret, fr = cap.read()
            if not ret: break
            
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            roi, mask, y1, y2 = get_tape_mask(fr)
            lx, rx = find_tape_centers(mask)
            
            if lx is not None and rx is not None:
                l = 0.2 * lx + 0.8 * l
                r = 0.2 * rx + 0.8 * r
                err = W * 0.5 - 0.5 * (l + r)
                errs.append(err)
                if len(errs) % 20 == 0:
                    a = np.array(errs[-100:])
                    print(f"  err={err:+6.1f}px  波动={a.std():5.1f}px  基准=({l:.0f},{r:.0f})")
            else:
                if len(errs) > 0 and len(errs) % 20 == 0:
                     print(f" ⚠️ 丢线")

            vis = fr.copy()
            # 涂黑裁剪掉的区域
            cv2.rectangle(vis, (0, 0), (W, y1), (0, 0, 0), -1)
            cv2.rectangle(vis, (0, y2), (W, H), (0, 0, 0), -1)
            # 画出检测区域的蓝框
            cv2.rectangle(vis, (0, y1), (W, y2), (255, 0, 0), 2)
            
            if lx is not None and rx is not None:
                cv2.line(vis, (lx, y1), (lx, y2), (0, 255, 0), 2)
                cv2.line(vis, (rx, y1), (rx, y2), (0, 255, 0), 2)
                cv2.line(vis, (W // 2, y1), (W // 2, y2), (0, 0, 255), 1)
            
            # 💡 修复核心 Bug：把只有 96 像素高的 mask，还原成 480 像素高的全图
            full_mask = np.zeros((H, W), dtype=np.uint8)
            full_mask[y1:y2, :] = mask
            
            # 拼接：左边原图，右边全尺寸还原后的二值化图
            combined = np.hstack((vis, cv2.cvtColor(full_mask, cv2.COLOR_GRAY2BGR)))
            out_writer.write(combined)
            
    except KeyboardInterrupt:
        print("\n中断。")
    finally:
        out_writer.release()
        cap.release()
        print(f"✅ 视频已保存: {video_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--follow", action="store_true")
    args = ap.parse_args()
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened(): raise SystemExit("摄像头打不开")
    if args.follow: follow(cap)
    cap.release()

if __name__ == '__main__':
    main()
