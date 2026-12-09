"""相机采集模块 - 纯自动曝光版"""
import logging
import subprocess
import time
import cv2
import numpy as np
from common import Frame, Heartbeat, LatestSlot, StoppableThread

log = logging.getLogger("camera")

class CameraThread(StoppableThread):
    def __init__(self, cfg: dict, frame_slot: LatestSlot, heartbeat: Heartbeat, on_error=None) -> None:
        super().__init__("camera", on_error)
        c = cfg["camera"]
        self.cfg = cfg
        self.device = str(c["device"])
        # 2026-11-19：采集分辨率从 config 读（capture_width/height），不再写死 640x480。
        # 相机在非全分辨率下会换传感器模式：H65@640x480 与 @1280x720 视角完全不同
        # （巡线 640 下只剩 LOW_LIGHT，720p 下 HOUGH_DOUBLE 57/60）；XWF 同样。
        # 探测脚本（live_probe）也已改成同一口径，两边结论才能对上。
        self.width = int(c.get("capture_width", 1280))
        self.height = int(c.get("capture_height", 720))
        self.fps = int(c.get("fps", 30))
        self.fourcc = 'MJPG'
        
        self.frame_slot = frame_slot
        self.hb = heartbeat
        self.cap = None
        self.streaming = False
        self._placeholder = np.zeros((self.height, self.width, 3), np.uint8)
        self.fail_count = 0

    def _apply_v4l2(self, dev: str) -> None:
        """按 config 设置 V4L2 控件（曝光/增益/亮度）。

        2026-11-17 现场：暗光下 gain=0、exposure=313(31ms)，画面发黑，锥桶要到
        0.5m 才认出来。这里允许在 config 里写死手动曝光。
        """
        cam = self.cfg.get("camera", {}) or {}
        ctl = cam.get("v4l2_controls") or {}
        if not ctl:
            # 没有手动配置时必须**显式复位**：V4L2 控件是设备级持久状态，
            # 上一次 cam_tune 调过的高增益会带进正式 run（实测被留成 gain=32，
            # 画面 66% 过曝）。复位到驱动默认：自动曝光、gain=0、brightness=7。
            if bool(cam.get("v4l2_reset_auto", True)):
                try:
                    # 2026-11-18：brightness 可配（默认 7）。强光/阳光直射时自动曝光
                    # 仍会过曝，把目标亮度压到 4~5 能明显减少白线糊化。
                    br = int(cam.get("brightness", 7))
                    subprocess.run(["v4l2-ctl", "-d", self.device,
                                    f"--set-ctrl=auto_exposure=3,gain=0,brightness={br}"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   timeout=5, check=False)
                    log.info("相机复位: 自动曝光 gain=0 brightness=%d", br)
                except Exception:
                    pass
            return
        # auto_exposure 必须先设，否则 exposure_time_absolute 是 inactive
        order = ["auto_exposure", "exposure_time_absolute", "gain", "brightness"]
        parts = [f"{k}={ctl[k]}" for k in order if k in ctl]
        if not parts:
            return
        try:
            r = subprocess.run(["v4l2-ctl", "-d", dev, "--set-ctrl=" + ",".join(parts)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               timeout=5, check=False)
            if r.returncode == 0:
                log.info("相机控件: %s", ",".join(parts))
            else:
                log.warning("相机控件设置失败: %s",
                            (r.stdout or b"").decode("utf-8", "ignore").strip()[:120])
        except Exception as exc:
            log.warning("v4l2-ctl 不可用: %s", exc)

    def _open(self) -> bool:
        try:
            cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        except Exception:
            return False

        if not cap.isOpened():
            return False

        # 只设置格式和分辨率，不碰曝光
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        # 2026-11-20 实测：BUFFERSIZE=1 时 OpenCV 每次 read() 都要等一整帧
        # MJPG 传完 -> 65.6ms / 15.2fps（相机本身支持 30fps，v4l2-ctl 直读就是 30）。
        # 改成 2：纯采集 33.4ms / 30fps，采集+视觉 48.6ms / 20.6fps（原 14.7）。
        # 不要设 1；也不需要 4（和 2 等效，只增加延迟）。
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            return False
            
        self.cap = cap
        self.streaming = True
        self.fail_count = 0
        self._apply_v4l2(self.device)
        log.info("相机已打开: %s %dx%d (%s)", self.device, self.width, self.height,
                 "手动曝光" if (self.cfg.get("camera", {}) or {}).get("v4l2_controls")
                 else "纯自动曝光")
        return True

    def _close(self) -> None:
        self.streaming = False
        if self.cap is not None:
            try: self.cap.release()
            except Exception: pass
            self.cap = None

    def _read_v4l2(self) -> bool:
        ok, frame = self.cap.read()
        now = time.monotonic()
        if not ok or frame is None:
            self.fail_count += 1
            if self.fail_count >= 5: self._close()
            self.frame_slot.publish(Frame(self._placeholder, now, valid=False))
            return False

        self.fail_count = 0
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        self.frame_slot.publish(Frame(frame, now))
        self.hb.beat("camera", now)
        return True

    def run_loop(self) -> None:
        while not self.stopped:
            if self.cap is None:
                if not self._open():
                    self.fail_count += 1
                    if self.fail_count % 10 == 1:
                        log.warning("相机不可用，重试中...")
                    self.frame_slot.publish(Frame(self._placeholder, time.monotonic(), valid=False))
                    if self._stop_evt.wait(2.0): break
                    continue
            self._read_v4l2()
        self._close()
