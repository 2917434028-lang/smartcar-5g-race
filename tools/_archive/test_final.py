import cv2
import numpy as np
import os
import time
import sys

# 确保能找到项目根目录
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vision.pipeline import VisionPipeline

class Config:
    video_path = "logs/xwf_record_20261111_131324.mp4" # 你可以换成 sp3.mp4
    output_root = "logs"

def main():
    if not os.path.exists(Config.video_path):
        print(f"❌ 找不到视频: {Config.video_path}")
        return

    # 构造配置，开启 track，关闭 lanefix 兜底防止导入报错
    cfg = {
        "width": 320,
        "height": 240,
        "lane_algo": "track",
        "debug": False,
        "enable_lanefix": False,
        "kill_shadow": True,
        "adaptive_light": True
    }

    # 实例化你的终极流水线
    pipe = VisionPipeline(cfg)
    
    save_dir = os.path.join(Config.output_root, "final_test_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(Config.video_path)
    if not cap.isOpened():
        print("无法打开视频")
        return

    total = 0
    lost = 0
    print(f"🚀 开始测试最终稳定版")
    print(f"📁 结果保存至: {save_dir}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
            
        total += 1
        
        # 确保尺寸正确
        frame = cv2.resize(frame, (cfg["width"], cfg["height"]), interpolation=cv2.INTER_AREA)
        
        # 送入流水线处理
        perception = pipe.process(frame)
        lane_info = perception.lane
        
        if not lane_info.valid:
            lost += 1

        # 每 3 帧保存一张拼图，避免占满硬盘
        if total % 3 == 0:
            vis = frame.copy()
            
            # 画出左线、右线
            if lane_info.left_px >= 0:
                cv2.line(vis, (int(lane_info.left_px), 240), (int(lane_info.left_px), 240-80), (0, 255, 0), 2)
            if lane_info.right_px >= 0:
                cv2.line(vis, (int(lane_info.right_px), 240), (int(lane_info.right_px), 240-80), (0, 255, 0), 2)
            
            # 画出中心点
            if lane_info.valid:
                cx = int(lane_info.center_px)
                cv2.line(vis, (cx, 240), (cx, 240-100), (0, 0, 255), 3)
                cv2.putText(vis, f"err:{lane_info.error_px:.0f} conf:{lane_info.confidence:.2f}", 
                            (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            else:
                cv2.putText(vis, "LOST", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            # 提取你代码中生成的内部掩码 (thresh)
            mask = pipe.track.last_mask
            if mask is None:
                mask = np.zeros((240, 320), dtype=np.uint8)
            
            # 拼图：上原图，下掩码
            combo = np.hstack([vis, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
            cv2.imwrite(os.path.join(save_dir, f"{total:04d}.jpg"), combo)

        if total % 100 == 0:
            print(f"已处理 {total} 帧...")

    cap.release()
    print("="*40)
    print(f"🎉 完成！总帧数: {total}，丢线帧数: {lost} ({lost/total*100:.2f}%)")
    print(f"结果目录: {save_dir}")

if __name__ == "__main__":
    main()
