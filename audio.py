"""语音播报线程：优先播放录制好的音频文件（ffplay 放大音量），espeak 朗读兜底。"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import subprocess
import time

from common import StoppableThread

log = logging.getLogger("audio")


class AudioPlayer(StoppableThread):
    def __init__(self, cfg: dict, on_error=None) -> None:
        super().__init__("audio", on_error)
        a = cfg.get("audio", {}) or {}
        self.enable = bool(a.get("enable", True))
        # ---- 录音播放模式 ----
        # 2026-11-21 11:33：支持**相对路径**（相对项目根，audio.py 就在根目录）。
        # 原来写死绝对路径 /home/pi/5G/sensor/ypin.m4a，导致 /home/pi/1/1/5G、
        # /home/pi/2/2/5G 这些副本启动时播的还是主目录那份录音 —— 改了各自
        # sensor/ 里的文件也不会生效。
        self.file = str(a.get("file", "sensor/ypin.mp3"))
        if not os.path.isabs(self.file):
            self.file = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), self.file)
        # 2026-11-21 11:52：配置指向的文件不存在时，**就地兜底**到同目录的
        # ypin.mp3 / ypin.m4a / ypin.wav。这样各副本目录可以放自己的录音：
        # 有 mp3 就用 mp3（5G 用的是新录的 5.4s 版），只有 m4a 就用 m4a
        # （1/1 是 6.96s、2/2 是 6.68s，都是各自录的），互不覆盖。
        if not os.path.isfile(self.file):
            _dir = os.path.dirname(self.file)
            for _n in ("ypin.mp3", "ypin.m4a", "ypin.wav"):
                _p = os.path.join(_dir, _n)
                if os.path.isfile(_p):
                    log.info("录音 %s 不存在，改用 %s", self.file, _p)
                    self.file = _p
                    break
        self.volume = str(a.get("volume", 3.0))   # 音量倍数，1.0=原始音量
        self.device = str(a.get("device", "plughw:1,0"))
        # ---- espeak 兜底模式 ----
        self.engine = str(a.get("engine", "espeak-ng"))
        self.voice = str(a.get("voice", "zh"))
        self.speed = str(a.get("speed", "150"))
        self._queue: "queue.Queue[str]" = queue.Queue(maxsize=4)
        self._busy = False
        self._ffplay = ""
        self._aplay = ""
        self._paplay = ""
        self._pwplay = ""
        self._ffmpeg = ""
        self._wav = ""
        self._file_ok = False
        self._engine_cmd = ""
        self._available = False

    # ---------------------------------------------------------------
    def _resolve_playback(self) -> None:
        """优先 ffplay + 录音文件；不满足则探测 espeak 兜底。"""
        self._ffplay = shutil.which("ffplay") or ""
        self._aplay = shutil.which("aplay") or ""
        # 2026-12-02：声卡被 pipewire 独占，aplay 直连会 "Device or resource busy"，
        # 而 paplay / pw-play 走 pipewire 实测能正常出声（rc=0）。见 _play_record 注释。
        self._paplay = shutil.which("paplay") or ""
        self._pwplay = shutil.which("pw-play") or ""
        self._ffmpeg = shutil.which("ffmpeg") or ""
        self._file_ok = os.path.isfile(self.file)

        # 2026-11-17 现场：ffplay 7.x 已经没有 -audio_dev 选项
        # （`Option not found`，返回码 1），所以"播放录音"从来没响过，
        # 但日志照样打了 🔊 —— 用户一直以为播了。
        # 改成 aplay + 预转换 wav（顺带把音量放大做进 wav 里，aplay 不支持调音量）。
        if self._aplay and self._file_ok:
            self._wav = self._make_wav()
            if self._wav:
                self._available = True
                _first = ("paplay" if self._paplay else
                          ("pw-play" if self._pwplay else "aplay"))
                log.info("语音模式: %s 播放录音 %s (volume=%s, dev=%s)",
                         _first, self._wav, self.volume, self.device)
                return

        if self._ffplay and self._file_ok:
            self._available = True
            log.info("语音模式: ffplay 播放录音 %s (volume=%s)", self.file, self.volume)
            return
        if self._ffplay and not self._file_ok:
            log.warning("录音文件不存在: %s，退回 espeak 朗读", self.file)
        elif not self._ffplay:
            log.warning("未找到 ffplay，退回 espeak 朗读")
        self._resolve_engine()
        self._available = bool(self._engine_cmd)
        if not self._available:
            log.warning("espeak 也不可用，语音播报降级为静默（不阻塞任务流程）")
        else:
            self._resolve_voice()
            log.info("语音引擎: %s -v %s -s %s", self._engine_cmd, self.voice, self.speed)

    def _make_wav(self) -> str:
        """把录音转成 aplay 能吃的 wav（音量放大已经做进去），缓存复用。"""
        if not (self._ffmpeg and self._file_ok):
            return ""
        # 文件名带音量倍数：改 volume 会自动重新生成，不会拿旧缓存
        base = "%s_v%s.wav" % (os.path.splitext(self.file)[0], str(self.volume))
        try:
            fresh = (os.path.isfile(base)
                     and os.path.getmtime(base) >= os.path.getmtime(self.file))
            if not fresh:
                r = subprocess.run(
                    [self._ffmpeg, "-y", "-loglevel", "error", "-i", self.file,
                     "-af", f"volume={self.volume}", "-ar", "44100", "-ac", "1",
                     "-acodec", "pcm_s16le", base],
                    timeout=120, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    check=False)
                if r.returncode != 0:
                    log.warning("录音转 wav 失败（ffmpeg code=%d）", r.returncode)
                    return ""
            return base if os.path.isfile(base) else ""
        except Exception as exc:
            log.warning("录音转 wav 异常: %s", exc)
            return ""

    def _voice_works(self, voice: str) -> bool:
        """用 `--voices=<name>` 探测：输出除了表头还有匹配行才算支持。"""
        try:
            r = subprocess.run(
                [self._engine_cmd, f"--voices={voice}"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=3, check=False,
            )
        except Exception:
            return False
        lines = (r.stdout or b"").decode("utf-8", "ignore").strip().splitlines()
        return len(lines) > 1

    def _resolve_voice(self) -> None:
        """espeak 认 cmn，espeak-ng 认 zh，实际装的版本不一定齐全，探测后挑一个能用的。"""
        if not self._engine_cmd:
            return
        cands = ["cmn", "zh", "zh-cn"]
        if self.voice not in cands:
            cands.insert(0, self.voice)
        for v in cands:
            if self._voice_works(v):
                if v != self.voice:
                    log.warning("语音 %s 不可用，改用 %s", self.voice, v)
                self.voice = v
                return
        log.warning("没有可用的中文语音，仍用 %s（可能读成英文）", self.voice)

    def _resolve_engine(self) -> None:
        """探测可用引擎。espeak-ng 装不上时退回旧版 espeak（Buster 常见）。"""
        want = self.engine
        if shutil.which(want):
            self._engine_cmd = want
            return
        for alt in ("espeak-ng", "espeak"):
            if alt == want or not shutil.which(alt):
                continue
            self._engine_cmd = alt
            if alt == "espeak" and self.voice.lower() in ("zh", "zh-cn", "zh_cn", "zh-tw"):
                self.voice = "cmn"
                log.info("旧版 espeak 不支持 zh，语音自动改为 cmn")
            log.warning("未找到 %s，改用 %s 播报", want, alt)
            return
        self._engine_cmd = ""

    @property
    def busy(self) -> bool:
        return self._busy or not self._queue.empty()

    def speak(self, text: str) -> None:
        if not text or not self.enable:
            return
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            log.warning("播报队列已满，丢弃: %s", text)

    # ---------------------------------------------------------------
    def _player_env(self) -> dict:
        """paplay / pw-play 需要 XDG_RUNTIME_DIR 才能连上 pipewire。

        SSH 交互 shell 启动 main.py 时这个变量通常已有；从 systemd 服务启动时可能没有，
        缺失时补一个（/run/user/<uid>），否则 paplay 会直接报连不上服务器。
        """
        env = dict(os.environ)
        if not env.get("XDG_RUNTIME_DIR"):
            try:
                env["XDG_RUNTIME_DIR"] = "/run/user/%d" % os.getuid()
            except Exception:
                pass
        return env

    def _play_record(self) -> None:
        """播放录音。**返回码必须检查**——以前 ffplay 参数写错，失败也不报。

        2026-12-02 现场实测（`aplay` / `pw-play` / `paplay` 三条命令各跑一次）：
          · `aplay -D plughw:1,0` -> rc=1 `audio open error: Device or resource busy`
            （声卡被 pipewire 独占：`fuser /dev/snd/*` 显示 pcmC1D0p 归 pipewire）
          · `pw-play` / `paplay`（走 pipewire）-> rc=0，正常出声
        所以顺序改成 **pipewire 优先、aplay 直连退后**。

        另一条更严重的：原来第二条 `aplay -q <wav>`（默认设备）会**阻塞到 timeout(60s)**，
        把 `busy` 卡死，人行道停车因此只能等 `max_stationary_sec(15s)` 才走
        （日志：播放录音后只有一条 aplay 失败，之后 60 秒内再无 audio 日志）。
        所有 timeout 统一收到 8s（录音只有 5.3s，够用），任何一条挂了都不会拖死状态机。
        """
        if not self._wav:
            return
        env = self._player_env()
        tried = []
        if self._paplay:
            tried.append(([self._paplay, self._wav], env, "paplay"))
        if self._pwplay:
            tried.append(([self._pwplay, self._wav], env, "pw-play"))
        if self._aplay:
            tried.append(([self._aplay, "-q", "-D", self.device, self._wav], None,
                          "aplay -D %s" % self.device))
            tried.append(([self._aplay, "-q", self._wav], None, "aplay"))
        for cmd, e, tag in tried:
            try:
                r = subprocess.run(cmd, timeout=8, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, check=False, env=e)
            except Exception as exc:
                log.warning("%s 异常: %s", tag, exc)
                continue
            if r.returncode == 0:
                return
            log.warning("%s 失败(code=%d)", tag, r.returncode)
        if tried:
            log.error("播报失败：paplay/pw-play/aplay 都播不出来（查喇叭/功放接线）")
            return

        # 兜底：老路径，但去掉不存在的 -audio_dev
        if self._ffplay:
            try:
                r = subprocess.run(
                    [self._ffplay, "-autoexit", "-nodisp", "-loglevel", "quiet",
                     "-af", f"volume={self.volume}", self.file],
                    timeout=8, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, check=False)
                if r.returncode != 0:
                    log.error("ffplay 播放失败(code=%d)", r.returncode)
            except Exception as exc:
                log.warning("ffplay 异常: %s", exc)

    def _speak_espeak(self, text: str) -> None:
        subprocess.run(
            [self._engine_cmd, "-v", self.voice, "-s", self.speed, text],
            timeout=15,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    def run_loop(self) -> None:
        self._resolve_playback()
        while not self.stopped:
            try:
                text = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            self._busy = True
            try:
                if not self._available:
                    time.sleep(0.2)
                elif self._ffplay and self._file_ok:
                    log.info("🔊 播放录音: %s (%s)", self.file, text[:20])
                    self._play_record()
                else:
                    self._speak_espeak(text)
            except Exception as exc:
                log.warning("播报失败: %s", exc)
            finally:
                self._busy = False
                self._queue.task_done()
