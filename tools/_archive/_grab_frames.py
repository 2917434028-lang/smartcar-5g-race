import sys, os
sys.path.insert(0, "/home/pi/5G"); os.chdir("/home/pi/5G")
import cv2
p = sys.argv[1]
cap = cv2.VideoCapture(p)
frames = []
while True:
    ok, fr = cap.read()
    if not ok: break
    frames.append(fr)
cap.release()
print("总帧", len(frames))
if not frames: raise SystemExit(1)
picks = [len(frames)//2, int(len(frames)*0.75), len(frames)-3]
for i, idx in enumerate(picks):
    fr = frames[min(idx, len(frames)-1)]
    out = f"/tmp/grab_{i}.jpg"
    cv2.imwrite(out, fr)
    print(out, fr.shape)
