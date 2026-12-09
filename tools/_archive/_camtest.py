import cv2
import numpy as np

DEV_XWF = "/dev/v4l/by-id/usb-XWF_1080P_PC_Camera_XWF_1080P_PC_Camera_240122004-video-index0"
DEV_H65 = "/dev/v4l/by-id/usb-H65_USB_CAMERA_H65_USB_CAMERA-video-index0"


def test(name, dev, out):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        print("%s: OPEN FAIL (%s)" % (name, dev))
        return
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    for _ in range(15):
        cap.read()
    ok, frame = cap.read()
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if ok and frame is not None:
        cv2.imwrite(out, frame)
        med = np.median(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        print("%s: OK %dx%d fps=%.1f gray_med=%.0f -> %s" % (name, w, h, fps, med, out))
    else:
        print("%s: opened but read failed" % name)


test("XWF-main-lane", DEV_XWF, "/home/pi/5G/logs/camtest_xwf.jpg")
test("H65-signal", DEV_H65, "/home/pi/5G/logs/camtest_h65.jpg")
