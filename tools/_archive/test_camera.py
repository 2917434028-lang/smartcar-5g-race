import cv2
import numpy as np
import os
import time
import sys

# 确保能找到项目根目录
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vision.pipeline import VisionPipeline

def main():
    # 构造配置
    cfg = {
        "width": 320,
        "height": 240,
        "lane_algo": "track",
        "debug": False,
        "enable_lanefix": False,
        "kill_shadow": True,
        "adaptive_light": True
    }

    pipe = VisionPipeline(cfg)

    # 打开摄像头，默认设备号是 0。如果你的跑道相机是 1，请改成 1
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 无法打开摄像头，请检查设备号或连接！")
        return

    # 设置分辨率为 640x480（大部分摄像头的标准支持格式），流水线内部会自动缩放
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("🎥 摄像头已启动，按 'q' 键退出测试。")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("读取帧失败")
            break

        # 送入你的终极流水线
        perception = pipe.process(frame)
        lane_info = perception.lane

        # 获取原图（缩放到 320x240 用于显示）
        vis = cv2.resize(frame, (cfg["width"], cfg["height"]), interpolation=cv2.INTER_AREA)

        # 绘制左线、右线
        if lane_info.left_px >= 0:
            cv2.line(vis, (int(lane_info.left_px), 240), (int(lane_info.left_px), 240-80), (0, 255, 0), 2)
        if lane_info.right_px >= 0:
            cv2.line(vis, (int(lane_info.right_px), 240), (int(lane_info.right_px), 240-80), (0, 255, 0), 2)
        
        # 绘制中心点
        if lane_info.valid:
            cx = int(lane_info.center_px)
            cv2.line(vis, (cx, 240), (cx, 240-100), (0, 0, 255), 3)
            cv2.putText(vis, f"err:{lane_info.error_px:.0f} conf:{lane_info.confidence:.2f}", 
                        (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        else:
            cv2.putText(vis, "LOST", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # 提取掩码
        mask = pipe.track.last_mask
        if mask is None:
            mask = np.zeros((240, 320), dtype=np.uint8)
        
        # 拼接画面：左边原图，右边掩码
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        combo = np.hstack([vis, mask_bgr])

        # 实时显示拼接画面
        cv2.imshow("Lane Detection Test (Press 'q' to quit)", combo)

        # 刷新显示，按 'q' 退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("测试结束。")

if __name__ == "__main__":
    main()
