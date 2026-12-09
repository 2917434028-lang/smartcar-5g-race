"""纯循迹独立测试（左边原图，右边掩码）"""
import cv2
import numpy as np
import sys
sys.path.insert(0, '/home/pi/5G')
from vision.pipeline import PureStableTracker


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

    if not cap.isOpened():
        print("摄像头打不开")
        return

    tracker = PureStableTracker(320, 240)
    print("按 q 退出")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        err, valid = tracker.detect(frame)

        # ===== 左边：原图 + 结果 =====
        vis = frame.copy()
        cv2.line(vis, (0, tracker.roi_top), (320, tracker.roi_top), (0, 255, 255), 1)
        cv2.line(vis, (0, tracker.roi_bottom), (320, tracker.roi_bottom), (0, 255, 255), 1)

        if valid:
            cx = int(160 - err)
            cv2.line(vis, (cx, tracker.roi_bottom), (cx, tracker.roi_top), (0, 0, 255), 2)
            cv2.putText(vis, f"Err:{err:+d}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(vis, "LOST", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # ===== 右边：掩码图 =====
        mask_disp = np.zeros((240, 320, 3), dtype=np.uint8)
        roi = frame[tracker.roi_top:tracker.roi_bottom, :]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
        grad = np.abs(sobelx) + np.abs(sobely)
        grad = np.clip(grad * (255.0 / 2040.0), 0, 255).astype(np.uint8)
        _, m_sobel = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        m_white = cv2.inRange(hsv, np.array([0, 0, 80]), np.array([180, 180, 255]))
        m = cv2.bitwise_and(m_sobel, m_white)
        if cv2.countNonZero(m) < 100:
            m = m_sobel
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
        mask_disp[tracker.roi_top:tracker.roi_bottom, :, 0] = m
        mask_disp[tracker.roi_top:tracker.roi_bottom, :, 1] = m
        mask_disp[tracker.roi_top:tracker.roi_bottom, :, 2] = m

        combined = np.hstack((vis, mask_disp))
        cv2.imshow("Pure Track (Left: Result, Right: Mask)", combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
