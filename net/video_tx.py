"""5G 视频回传：RK3588 VPU 硬编 H.264 -> RTP/UDP。

用 gst-launch-1.0 + fdsrc 从标准输入吃原始 BGR 帧（不引入 gi/opencv-gst 依赖），
编码器按 mpp -> v4l2 -> x264 顺序探测；任一环节缺失只降级，不影响行驶。
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess

import cv2
import numpy as np

from common import Heartbeat, LatestSlot, StoppableThread

log = logging.getLogger("video")

# 树莓派 4B 优先用 bcm2835-codec 硬编（/dev/video11），没有则退软件 x264
_ENCODERS = {
    "v4l2": ("v4l2h264enc",
             "v4l2h264enc extra-controls=controls,video_bitrate={bitrate},"
             "h264_i_frame_period={gop},repeat_sequence_header=1"),
    "x264": ("x264enc",
             "x264enc bitrate={kbps} speed-preset=ultrafast tune=zerolatency key-int-max={gop}"),
    "mpp":  ("mpph264enc", "mpph264enc bps={bitrate} gop={gop}"),
}
_PREFERENCE = ("v4l2", "x264", "mpp")


class VideoSender(StoppableThread):
    def __init__(self, cfg: dict, frame_slot: LatestSlot, heartbeat: Heartbeat, on_error=None) -> None:
        super().__init__("video", on_error)
        n = cfg["network"]
        c = cfg["camera"]
        self.enable = bool(n.get("video_enable", True))
        self.host = str(n.get("video_host", "127.0.0.1"))
        self.port = int(n.get("video_port", 5000))
        self.bitrate = int(n.get("video_bitrate", 3000000))
        self.width = int(c.get("capture_width", c["width"]))
        self.height = int(c.get("capture_height", c["height"]))
        self.fps = int(c.get("fps", 30))
        self.keyframe_sec = float(n.get("video_keyframe_sec", 1))
        self.video_encoder = str(n.get("video_encoder", "auto")).lower()
        self.v4l2_device = str(n.get("video_v4l2_device", "/dev/video11"))
        self.frame_slot = frame_slot
        self.hb = heartbeat
        self.proc: "subprocess.Popen | None" = None
        self.encoder = ""
        self._encoder_cmd = ""
        self._start_fails = 0
        self._last_seq = 0
        self.sent = 0
        self.enabled = False
        self.restarts = 0
        self.retry_sec = float(n.get("video_retry_sec", 2.0))

    # ---------------------------------------------------------------
    def _pick_encoder(self) -> str:
        if shutil.which("gst-inspect-1.0") is None:
            return ""
        keys = (self.video_encoder,) if self.video_encoder in _ENCODERS else _PREFERENCE
        gop = max(1, int(self.fps * self.keyframe_sec))
        for key in keys:
            elem, template = _ENCODERS[key]
            if key == "v4l2" and not os.path.exists(self.v4l2_device):
                continue
            try:
                r = subprocess.run(
                    ["gst-inspect-1.0", elem], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3
                )
            except Exception:
                return ""
            if r.returncode == 0:
                cmd = template.format(bitrate=self.bitrate, kbps=max(100, self.bitrate // 1000), gop=gop)
                if key == "v4l2":
                    cmd += " ! video/x-h264,profile=baseline ! h264parse"
                return cmd
        return ""

    def _build_cmd(self, encoder: str) -> list:
        params = (
            f"width={self.width} height={self.height} format=bgr framerate={self.fps}/1"
        )
        pipeline = (
            f"fdsrc fd=0 blocksize={self.width * self.height * 3} ! "
            f"rawvideoparse {params} ! videoconvert ! video/x-raw,format=NV12 ! "
            f"{encoder} ! rtph264pay config-interval=1 pt=96 ! "
            f"udpsink host={self.host} port={self.port} sync=false async=false"
        )
        return ["gst-launch-1.0", "-q", "-e"] + pipeline.split(" ! ")

    # ---------------------------------------------------------------
    def _start(self) -> bool:
        if not self._encoder_cmd:
            self._encoder_cmd = self._pick_encoder()
        if not self._encoder_cmd:
            log.warning("未找到可用的 H.264 编码器或 gst-launch-1.0，视频回传关闭")
            return False
        cmd = self._build_cmd(self._encoder_cmd)
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:
            self._start_fails += 1
            if self._start_fails <= 3:
                log.warning("视频管线启动失败（第 %d 次）: %s", self._start_fails, exc)
            self.proc = None
            return False
        self.encoder = self._encoder_cmd.split()[0]
        log.info("视频回传启动: %s -> %s:%d %dx%d@%d %dbps", self.encoder, self.host, self.port, self.width, self.height, self.fps, self.bitrate)
        return True

    def run_loop(self) -> None:
        if not self.enable:
            log.info("视频回传已禁用（network.video_enable=false）")
            return
        if not self._pick_encoder():
            log.warning("未找到可用的 H.264 编码器或 gst-launch-1.0，视频回传关闭")
            return
        backoff = self.retry_sec
        while not self.stopped:
            if self.proc is None:
                if not self._start():
                    if self._stop_evt.wait(backoff):
                        break
                    backoff = min(10.0, backoff * 2)
                    continue
                self.enabled = True

            frame, _, seq = self.frame_slot.get()
            if frame is None or seq == self._last_seq:
                if self._stop_evt.wait(1.0 / self.fps):
                    break
                continue
            self._last_seq = seq
            if self._send(frame.image):
                backoff = self.retry_sec
                continue

            # 管线崩了（编码器异常/断网导致 udpsink 退出）：重启并退避，不拖垮主程序
            self.enabled = False
            self._close()
            self.restarts += 1
            log.warning("视频管线中断（第 %d 次），%.1fs 后重连", self.restarts, backoff)
            if self._stop_evt.wait(backoff):
                break
            backoff = min(10.0, backoff * 2)

        self.enabled = False
        self._close()

    def _send(self, image: np.ndarray) -> bool:
        if self.proc is None or self.proc.stdin is None:
            return False
        try:
            if image.shape[1] != self.width or image.shape[0] != self.height:
                image = cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            buf = np.ascontiguousarray(image).tobytes()
            self.proc.stdin.write(buf)
            self.proc.stdin.flush()
            self.sent += 1
            self.hb.beat("video")
            if self.proc.poll() is not None:
                log.warning("视频管线退出（code=%s），停止回传", self.proc.returncode)
                return False
            return True
        except (BrokenPipeError, OSError, ValueError) as exc:
            log.warning("视频发送失败: %s", exc)
            return False

    def _close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
            self.proc.terminate()
            self.proc.wait(timeout=1.0)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.proc = None
