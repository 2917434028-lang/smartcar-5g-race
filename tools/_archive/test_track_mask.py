#!/usr/bin/env python3
"""测试循迹：左屏显示原图+巡线结果，右屏显示二值化掩码(Mask)"""
import cv2
import numpy as np
import argparse
import os
import sys

# 确保能导入 vision 模块
sys.path.insert(0, os.path.expanduser("~/5G"))
from vision.track import TrackDetector

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=os.path.expanduser("~/5G/logs/sp2.mp4"), help="视频路径或摄像头ID")
    ap.add_argument("--out", default=os.path.expanduser("~/5G/logs/debug/track_mask_test.mp4"))
    args = ap.parse_args()

    # 兼容摄像头输入
    src = int(args.video) if args.video.isdigit() else args.video
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"❌ 打不开视频源: {src}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = 320, 240
    
    # 初始化 TrackDetector (参数与 pipeline.py 保持一致)
    det = TrackDetector(
        width=W, height=H,
        half_width_px=96.0,
        lane_width_px=192.0,
        roi_top=0.35,          # 保留下方 65%
        thresh_c=16.0,
        white_v=150,
        geometry_check=True
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    # 输出视频宽度是两倍 (左原图 + 右掩码)
    out = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W * 2, H))

    frames = 0
    print(f">>> 开始测试循迹与掩码: {src}")
    print(f">>> 调试图将保存至: {args.out}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames += 1
            small = cv2.resize(frame, (W, H))

            # 1. 运行巡线检测
            info = det.detect(small)

            # 2. 获取二值化掩码 (TrackDetector 内部生成的白线掩码)
            try:
                raw_mask = det._mask(small)
                # 裁剪掉顶部非 ROI 区域，方便观看
                roi_y = int(H * det.roi_top)
                mask_roi = raw_mask[roi_y:, :]
                # 补齐顶部，方便左右对齐拼接
                mask_full = np.zeros_like(raw_mask)
                mask_full[roi_y:, :] = mask_roi
                mask_bgr = cv2.cvtColor(mask_full, cv2.COLOR_GRAY2BGR)
            except Exception as e:
                mask_bgr = np.zeros((H, W, 3), dtype=np.uint8)
                print(f"⚠️ 无法获取掩码: {e}")

            # === 绘制左屏 (原图 + 拟合结果) ===
            left = small.copy()
            
            if info.valid:
                # 画中心点
                cx = int(info.center_px)
                cv2.circle(left, (cx, H - 20), 5, (0, 0, 255), -1)
                # 画左右边界点
                if info.left_px >= 0:
                    cv2.circle(left, (int(info.left_px), H - 20), 3, (0, 255, 255), -1)
                if info.right_px >= 0:
                    cv2.circle(left, (int(info.right_px), H - 20), 3, (0, 255, 255), -1)
                
                # 画中心线
                cv2.line(left, (cx, H), (cx, int(H * det.roi_top)), (0, 0, 255), 1)
                
                cv2.putText(left, f"err:{info.error_px:+.0f} conf:{info.confidence:.2f}", 
                            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            else:
                cv2.putText(left, "LANE LOST", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            # 画 ROI 框
            cv2.rectangle(left, (0, int(H * det.roi_top)), (W, H), (255, 255, 0), 1)
            cv2.rectangle(mask_bgr, (0, int(H * det.roi_top)), (W, H), (255, 255, 0), 1)

            # 拼图
            combined = np.hstack((left, mask_bgr))
            out.write(combined)

            if frames % 30 == 0:
                print(f"[{frames:4d} 帧] valid={info.valid}, err={info.error_px:+.1f}, 中心={info.center_px:.0f}")

    except KeyboardInterrupt:
        print("\n⚠️ 用户中断")
    finally:
        cap.release()
        out.release()
        print(f"\n✅ 共处理 {frames} 帧")
        print(f"✅ 视频已保存: {args.out}")

if __name__ == "__main__":
    main()
