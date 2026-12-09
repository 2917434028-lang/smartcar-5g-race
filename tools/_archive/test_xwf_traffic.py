#!/usr/bin/env python3
import cv2, os, sys, glob
sys.path.insert(0, '/home/pi/5G')
from vision import signal

def main():
    video_files = glob.glob(os.path.expanduser("~/5G/logs/xwf_record_*.mp4"))
    if not video_files:
        print("❌ 找不到录像")
        return
    video_path = max(video_files, key=os.path.getmtime)
    print(f"🎬 测试视频: {video_path}")
    
    out_path = os.path.expanduser("~/5G/logs/debug/xwf_traffic_fixed.mp4")
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 🔥 统一处理分辨率为 640 x 360，写入尺寸和画面尺寸完全一致
    w, h = 640, int(640 * orig_h / orig_w)
    
    # 使用 mp4v 编码，直接写标准的 MP4
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    frames = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            frames += 1
            
            # 直接缩小画面再识别，省 CPU
            show = cv2.resize(frame, (w, h))
            
            dets, state = signal.detect_signal(show, {})
            
            for d in dets:
                # 因为 det 里存的是相对坐标(0~1)，所以这里用 640x360 算绝对坐标
                x1 = int((d.cx - d.w/2) * w)
                y1 = int((d.cy - d.h/2) * h)
                x2 = int((d.cx + d.w/2) * w)
                y2 = int((d.cy + d.h/2) * h)
                color = (0,0,255) if d.label == "signal_red" else (0,255,0)
                cv2.rectangle(show, (x1, y1), (x2, y2), color, 2)
                text = f"{d.label} | w:{d.w:.2f}"
                cv2.putText(show, text, (x1, max(20, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            state_str = getattr(state, 'state', 'unknown')
            w_box = getattr(state, 'w_box', 0.0)
            triggered = getattr(state, 'triggered', False)
            
            if state_str != "unknown":
                if frames % 30 == 0:
                    print(f"帧 {frames}: 状态={state_str}, 画幅={w_box:.2f}, 触发停车={triggered}")
                
                status_text = f"{state_str.upper()} | w:{w_box:.2f} | Triggered: {triggered}"
                color = (0, 0, 255) if state_str == "red" and triggered else (0, 255, 0)
                cv2.putText(show, status_text, (10, int(h*0.9)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            else:
                cv2.putText(show, "Searching...", (10, int(h*0.9)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            # 写入画面尺寸与初始化尺寸完全一致的视频
            out.write(show)
            
    finally:
        cap.release()
        out.release()
        print(f"\n✅ 处理结束，共 {frames} 帧。")
        print(f"👉 请直接双击打开: {out_path}")

if __name__ == "__main__":
    main()
