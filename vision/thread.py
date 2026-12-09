"""视觉线程：30 Hz 取最新帧、跑全部检测器、发布 Perception。"""
from __future__ import annotations
import logging
import time
import cv2
import os
from common import Heartbeat, LatestSlot, Perception, Rate, StoppableThread
from vision import debug as debug_view
from vision.pipeline import VisionPipeline

log = logging.getLogger("vision")

class VisionThread(StoppableThread):
    def __init__(self, cfg: dict, frame_slot: LatestSlot, perception_slot: LatestSlot, heartbeat: Heartbeat, logger=None, on_error=None, mission_slot=None) -> None:
        super().__init__("vision", on_error)
        # 任务输出槽：只用来读当前 phase（决定本帧跑哪些检测器）。可为 None（离线回放）。
        self.mission_slot = mission_slot
        vcfg = dict(cfg["camera"])
        vcfg["lane_half_width_px"] = cfg["control"].get("lane_half_width_px", 96.0)
        # 2026-11-20：比赛不跑锥桶（mission.cone_enable=false）时，直接不执行锥桶检测。
        # 白名单 PHASE_ALLOW[4] 里还留着 "cone"（锥桶任务逻辑要用），所以只在这里挡检测器。
        vcfg["cone_enable"] = bool((cfg.get("mission", {}) or {}).get("cone_enable", True))
        vcfg.update(cfg.get("vision", {}) or {})
        self.pipeline = VisionPipeline(vcfg)
        if not self.pipeline.distance_calibrated:
            warn = getattr(logger, "warning", None)
            if callable(warn):
                warn("距离未标定，用内置默认表。")
        self.pipeline.signal_cfg = cfg.get("signal", {}) or {}
        v = cfg.get("vision", {}) or {}
        self.pipeline.enable_qr = bool(v.get("enable_qr", False))
        self.debug = bool(v.get("debug", False))
        self.debug_period = 1.0 / max(0.1, float(v.get("debug_fps", 2.0)))
        self._last_debug = 0.0
        self._fps = 0.0
        self._fps_t = time.monotonic()
        self._fps_n = 0
        self.frame_slot = frame_slot
        self.perception_slot = perception_slot
        self.hb = heartbeat
        self.logger = logger
        self.fps = int(cfg["camera"].get("fps", 30))
        self._last_seq = 0
        self.frames = 0
        self.last_perception = None
        # 车道中心恒偏学习（发车前车静止时做一次，见 _maybe_learn_lane_offset）
        self._offset_samples: list = []
        self._offset_done = False

    def pipeline_last_frame(self):
        img = getattr(self, "_last_image", None)
        if img is None: return None
        return cv2.resize(img, (self.pipeline.width, self.pipeline.height), interpolation=cv2.INTER_AREA)

    def _apply_phase_allow(self) -> None:
        """按任务当前阶段设置"这一帧该跑哪些检测器"（2026-11-19）。

        原来 PHASE_ALLOW 只在状态机里过滤**结果**，检测器每帧全跑，
        所以白名单对帧率零贡献（PC 实测非巡线检测器占整帧 27%）。
        这里读任务上一帧输出的 phase，把 allow 塞给 pipeline，不用的检测器直接不执行。

        拿不到阶段（未启动 / 遥控 / 异常）时 allow=None = 全跑，绝不漏检。
        """
        slot = getattr(self, "mission_slot", None)
        if slot is None:
            return
        try:
            out, _stamp, _seq = slot.get()
            phase = getattr(out, "phase", None) if out is not None else None
        except Exception:
            phase = None
        if phase is None:
            self.pipeline.allow = None
            # 拿不到阶段时不能继续沿用上一帧的 phase 4 状态
            try:
                self.pipeline.skip_lane_offset = False
            except Exception:
                pass
            return
        from mission.state_machine import PHASE_ALLOW
        allow = PHASE_ALLOW.get(int(phase))   # 未定义的阶段 -> None=全跑
        # 2026-11-23：双摄分工（H65 巡线+黄胶带 / XWF 跑 crosswalk/cone/barrier/signal）。
        # 主相机(当前 H65)这条 pipeline 不再重复跑 XWF 已负责的检测器，
        # 省一层算力、也避免两路结果打架。
        # ⚠ 必须同时满足 aux_on(配置启用辅线检测) 且 on(辅线相机在线)：
        #   只判 on 会在 aux_detect=false 时把主相机检测器也剔掉 -> 直接漏检；
        #   只看 aux_on 会在 XWF 掉线时无人接管 -> 也漏检（主相机是 H65 口径的兜底）。
        _aux_live = bool(_DC.get("aux_on")) and bool(_DC.get("on"))
        if _aux_live and allow is not None:
            allow = tuple(x for x in allow if not any(
                str(x).startswith(k) for k in _DC_AUX_LABELS))
            # 剔空后必须给一个"永不匹配"的哨兵：pipeline._need 把空 tuple 当
            # `not a` = 全跑，会导致主相机又把四个检测器全跑一遍。
            if not allow:
                allow = ("__aux_only__",)
        self.pipeline.allow = allow
        # 2026-11-27 10:17 用户："刚刚的更改只在 phase 4 生效"。
        # 阶段 4 不补车道恒偏（PD 吃完整误差，防持续跑偏）；其余阶段照旧。
        try:
            self.pipeline.skip_lane_offset = (int(phase) == 4)
        except Exception:
            self.pipeline.skip_lane_offset = False

    def _maybe_learn_lane_offset(self, perce) -> None:
        """发车前（phase 0，车静止）学一次"车道中心恒偏"（2026-11-19）。

        为什么必须做：29 版行扫描把**画面中心**当车道中心。相机装偏时整幅读数
        带固定偏置 —— 车上实测 err 中位 +57.9px，换算成舵是 111+0.14×58 = 119°，
        车一启动就往左冲。而且这个偏置会同时污染任务层（锥桶按 center_px 判左右
        偏移），所以只能在视觉侧校正，不能只在前馈里减掉。

        安全门：
          · 只在 phase 0（发车前等待，车不动）采样，行驶中绝不改 offset
          · 只收双线 + conf>=0.80 的帧（单侧补全的 err 是几何外推，不能当基准）
          · 样本 >=15 帧且抖动 <8px 才采用；|中位|>80px 视为车没摆正，不采用
          · 只学一次（_offset_done），避免行驶中被"看起来偏了"改写
        """
        # 2026-11-27 10:13 用户："冲出跑道了"。现场日志的铁证：
        #   10:12:50 err=+15.7 但 ctl=+6 —— PD 只吃到 6px，差 9.7px 就是这里学的 +8.4。
        #   车实际一直偏右，PD 以为只偏 6px，修正量不够，越跑越右直到出界。
        # 这台车**本来就常偏右**（用户 2026-11-26 明确说过），静止时读到的 +8.4 是
        # 真实右偏，不是相机偏置；当成偏置抵消 = 让 PD 永远少修 8px。
        # 加开关：vision.learn_lane_offset=false 时完全不做静止学习（默认关）。
        if not bool((getattr(getattr(self, "pipeline", None), "vis_cfg", None) or {})
                    .get("learn_lane_offset", True)):
            return
        # 离开 phase 0（发车前等待）就允许下一次重新学习：
        # 原来 _offset_done 只置不清，整个进程只学一次 —— 跑完一趟回 REMOTE、
        # 搬车/调云台之后再发车，用的还是上一次的恒偏，等于没校准。
        # 只在 phase 0 才学，所以行驶中不会误改。
        slot = getattr(self, "mission_slot", None)
        if slot is None:
            return
        try:
            out, _s, _q = slot.get()
            phase = int(getattr(out, "phase", -1)) if out is not None else -1
        except Exception:
            return
        if phase != 0:
            self._offset_samples.clear()
            self._offset_done = False
            return
        if self._offset_done:
            return
        li = getattr(perce, "lane", None)
        if li is None or not bool(getattr(li, "valid", False)):
            return
        if float(getattr(li, "confidence", 0.0)) < 0.80:
            return
        if float(getattr(li, "left_px", -1.0)) <= 0 or float(getattr(li, "right_px", -1.0)) <= 0:
            return
        self._offset_samples.append(float(li.error_px))
        if len(self._offset_samples) < 15:
            return
        self._offset_done = True
        import statistics as _st
        win = self._offset_samples[-40:]
        med = float(_st.median(win))
        spread = float(_st.pstdev(win)) if len(win) > 1 else 0.0
        if spread > 8.0:
            log.warning("【车道中心】静止样本抖动 %.1fpx（%d 帧），不学恒偏", spread, len(win))
            return
        if abs(med) > 80.0:
            log.warning("【车道中心】静止 err 中位 %+.1fpx 超限，不学（车没摆正？）", med)
            return
        self.pipeline.lane_offset_px = med
        log.info("【车道中心】学到恒偏 %+.1fpx（%d 帧，抖动 %.1fpx），"
                 "已从 err 中抵消；下次可写 config vision.lane_offset_px", med, len(win), spread)

    def run_loop(self) -> None:
        rate = Rate(self.fps)
        while not self.stopped:
            frame, stamp, seq = self.frame_slot.get()
            if frame is not None and seq != self._last_seq:
                self._last_seq = seq
                if not frame.valid:
                    self.perception_slot.publish(Perception(stamp=stamp, healthy=False), stamp)
                    if not rate.wait(self._stop_evt): break
                    continue

                # 主视觉流程 (XWF)
                self._apply_phase_allow()
                perce = self.pipeline.process(frame.image, stamp)
                self._maybe_learn_lane_offset(perce)
                

                self._last_image = frame.image
                self.frames += 1
                self.last_perception = perce
                self.perception_slot.publish(perce, stamp)
                self.hb.beat("vision", time.monotonic())

                self._fps_n += 1
                now = time.monotonic()
                if now - self._fps_t >= 1.0:
                    self._fps = self._fps_n / (now - self._fps_t)
                    self._fps_n = 0
                    self._fps_t = now

                if self.logger is not None:
                    if self.debug and (stamp - self._last_debug) >= self.debug_period:
                        self._last_debug = stamp
                        overlay = debug_view.render(self.pipeline_last_frame(), perce, hud="", fps=self._fps)
                        self.logger.keyframe(stamp, overlay, tag="dbg", force=True)
                    else:
                        self.logger.keyframe(stamp, frame.image, tag="frame")

            if not rate.wait(self._stop_evt):
                break

# ===================== PATCH: 双摄（H65 专看红绿灯，XWF 专跑巡线） =====================
# 背景：主工程只有一路相机（config.camera.device）。红绿灯要么靠这一路，要么就是死变量
# _xwf_signal。这里不换主相机、不改分辨率、不动任何既有检测器，只做三件加法：
#   1) 另起一个独立线程读 H65，专跑 vision.signal.detect_signal；
#   2) 在 LatestSlot.publish 上挂一个钩子，把 H65 的 signal 覆盖进感知快照；
#   3) 全部幂等，找不到 H65 就静默不启用，主流程完全不受影响。
# 为什么不在视觉主线程里 read()：H65 掉线时 cv2.read() 会阻塞几百 ms，直接拖垮
# 30Hz 的巡线闭环。独立线程卡住只卡自己。
# 启用方式：config.yaml 的 camera 段加一行
#     signal_device: auto            # auto=自动挑一路非主相机；也可写死 by-id 全路径
#     或者干脆不写 -> 默认 auto
import logging as _dc_lg
import os as _dc_os
import threading as _dc_th
import time as _dc_tm

_dc_log = _dc_lg.getLogger("vision.dualcam")
_DC = {"reader": None, "sig": None, "sig_t": 0.0, "path": "", "on": False,
       "frame": None, "frame_t": 0.0,
       # 2026-11-23：XWF 辅线跑 crosswalk/cone/barrier（signal 仍走 sig/sig_t）。
       # dets = {label: Detection}，dets_t 用于新鲜度判断。
       "dets": {}, "dets_t": 0.0, "aux_on": False}

# XWF 辅线负责的检测器（主相机不再重复跑这些 label）。
# 前缀匹配：signal_red/signal_green 都算 signal。
_DC_AUX_LABELS = ("crosswalk", "cone", "barrier", "signal")


def _dc_find_device(cfg):
    """挑一路"不是主相机"的 UVC 作为红绿灯相机。"""
    cam = (cfg or {}).get("camera") or {}
    want = str(cam.get("signal_device", "auto") or "auto").strip()
    # 2026-11-19：必须先判"禁用"，再判路径——工作目录里真有个叫 "0" 的文件，
    # 旧顺序下 signal_device:"0" 会被 os.path.exists("0") 命中，reader 去开 "0" 每 3s 重试。
    if want.lower() in ("", "0", "false", "no", "none", "off"):
        return ""
    if want and want.lower() not in ("auto", "1", "true", "yes"):
        return want if _dc_os.path.exists(want) else ""
    if want.lower() != "auto":
        return ""
    main = str(cam.get("device", ""))
    cand = []
    d = "/dev/v4l/by-id"
    if _dc_os.path.isdir(d):
        for f in sorted(_dc_os.listdir(d)):
            if "video-index0" not in f:
                continue
            p = _dc_os.path.join(d, f)
            if p != main:
                cand.append(p)
    # 2026-11-23：主相机是 H65 时，辅线优先挑 XWF（视野高、看得远，负责远处检测）。
    for p in cand:
        if "XWF" in p.upper():
            return p
    for p in cand:                      # 没有 XWF 时退回挑 H65（老配置兼容）
        if "H65" in p.upper():
            return p
    return cand[0] if cand else ""


class _DcReader(_dc_th.Thread):
    """独立线程：读第二路相机，跑 XWF 辅线检测（人行道/红绿灯/锥桶/挡板）。

    2026-11-23 双摄分工后，辅线相机是 XWF（视野高、看得远），
    主相机 H65 只跑巡线 + 停车胶带。
    """

    def __init__(self, path, sig_cfg, w=320, h=240, fps=15, cw=1280, ch=720,
                 xwf_cfg=None, cone_enable=True):
        _dc_th.Thread.__init__(self, name="xwf-aux", daemon=True)
        self.path = path
        self.cfg = sig_cfg or {}
        self.xwf_cfg = xwf_cfg or {}
        self.cone_enable = bool(cone_enable)
        self._xa = None
        self._cone_mod = None
        self.w, self.h = int(w), int(h)
        # 2026-11-19：必须按全分辨率采集再降采样。实测 320x240 直采时相机
        # 做了裁切/换传感器模式，视角与 720p 不同（车道检出 0/60 vs 28/40）。
        self.cw, self.ch = int(cw), int(ch)
        self.period = 1.0 / max(1.0, float(fps))
        self.stop_evt = _dc_th.Event()
        self.frames = 0

    def run(self):
        try:
            import cv2
        except Exception as e:
            _dc_log.warning("双摄：没有 cv2，跳过 (%r)", e)
            return
        detect = None
        cap = None
        while not self.stop_evt.is_set():
            if cap is None:
                try:
                    cap = cv2.VideoCapture(self.path, cv2.CAP_V4L2)
                except Exception:
                    cap = None
                if cap is None or not cap.isOpened():
                    _dc_log.warning("双摄：H65 打开失败 %s，3s 后重试", self.path)
                    _DC["on"] = False
                    if self.stop_evt.wait(3.0):
                        break
                    cap = None
                    continue
                # MJPG 才能在 USB2 上跑到 640x480，否则会自动降到 5fps
                try:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cw)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.ch)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                _dc_log.info("双摄：H65 红绿灯相机已就绪 %s (%dx%d)", self.path, self.w, self.h)
                _DC["on"] = True
            ok, frame = cap.read()
            if not ok or frame is None:
                _DC["on"] = False
                try:
                    cap.release()
                except Exception:
                    pass
                cap = None
                if self.stop_evt.wait(0.5):
                    break
                continue
            if detect is None:
                try:
                    from .signal import detect_signal as detect
                except Exception:
                    try:
                        from vision.signal import detect_signal as detect
                    except Exception as e:
                        _dc_log.warning("双摄：拿不到 detect_signal (%r)", e)
                        return
                # 2026-11-23 双摄分工：XWF 辅线除红绿灯外，还负责人行道/锥桶/挡板。
                # 这几个用 xwf_aux（11-19 XWF 全幅口径 + 显式距离），不复用 H65 标定版。
                try:
                    from . import xwf_aux as _xa
                except Exception:
                    try:
                        from vision import xwf_aux as _xa
                    except Exception as e:
                        _dc_log.warning("双摄：拿不到 xwf_aux (%r)", e)
                        _xa = None
                try:
                    from . import cone as _cone_mod
                except Exception:
                    try:
                        from vision import cone as _cone_mod
                    except Exception:
                        _cone_mod = None
                self._xa = _xa
                self._cone_mod = _cone_mod
            # 2026-11-19：留全分辨率帧给"主相机掉线时的巡线兜底"（它自己降采样、
            # 需要 720p 的完整视角）；检测用降采样帧（检测器按 320 设计）。
            _DC["frame"] = frame
            _DC["frame_t"] = _dc_tm.monotonic()
            frame_sig = frame
            if frame.shape[1] != self.w or frame.shape[0] != self.h:
                frame_sig = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
            try:
                _dets, st = detect(frame_sig, self.cfg)
            except Exception as e:
                _dc_log.debug("双摄：红绿灯检测异常 %r", e)
                st = None
            # ---- 人行道 / 锥桶 / 挡板（XWF 全幅口径，11-19 时代参数）----
            aux_dets = {}
            if _DC.get("aux_on") and self._xa is not None:
                try:
                    xcfg = self.xwf_cfg or {}
                    for d in self._xa.detect_crosswalk_xwf(frame_sig, xcfg):
                        aux_dets[d.label] = d
                    # 2026-11-24 17:14 现场：锥桶段日志出现 `识别: barrier/cone_blue`
                    # ——锥桶和挡板都判成蓝色，HSV 区间重叠，靠近时锥桶面积过 300px
                    # 就被 barrier 也认了，害得泊车选位拿到假挡板（"泊车误检"）。
                    # 做法：先跑锥桶，凡是和锥桶框重叠的 barrier 一律丢弃。
                    _cones = []
                    if self._cone_mod is not None and self.cone_enable:
                        for d in self._cone_mod.detect_cones(frame_sig):
                            aux_dets.setdefault(d.label, d)
                            _cones.append(d)

                    def _overlaps(a, b):
                        # 中心点互为对方框内（放宽 0.6 倍），视为同一物体
                        dx = abs(a.cx - b.cx) * 320.0
                        dy = abs(a.cy - b.cy) * 240.0
                        aw = max(6.0, a.w * 320.0); bw = max(6.0, b.w * 320.0)
                        ah = max(6.0, a.h * 240.0); bh = max(6.0, b.h * 240.0)
                        return dx <= 0.6 * (aw + bw) / 2.0 and dy <= 0.6 * (ah + bh) / 2.0

                    for d in self._xa.detect_barrier_xwf(frame_sig):
                        if any(_overlaps(d, c) for c in _cones):
                            continue      # 和锥桶重叠 -> 是锥桶，不是挡板
                        aux_dets.setdefault(d.label, d)
                except Exception as e:
                    _dc_log.debug("双摄：辅线检测异常 %r", e)
            # 每帧都写（含空），目标离开画面才会立刻消失；靠 1s 新鲜度兜住线程抖动。
            if _DC.get("aux_on"):
                _DC["dets"] = aux_dets
                _DC["dets_t"] = _dc_tm.monotonic()
            if st is not None and getattr(st, "state", "unknown") != "unknown":
                _DC["sig"] = st
                _DC["sig_t"] = _dc_tm.monotonic()
                self.frames += 1
                
                # 🔥 H65 红绿灯自动拍照存证
                try:
                    board_w = float(getattr(st, "board_w", 0.0) or 0.0)
                    state_str = str(getattr(st, "state", "unknown"))
                    # 只要识别到状态，或者黑框有一定比例（>0.02），并且距离上次拍照超过 0.5 秒
                    if (state_str != "unknown" or board_w > 0.02):
                        now_t = _dc_tm.time()
                        if not hasattr(self, "_last_photo_t") or (now_t - self._last_photo_t > 0.5):
                            self._last_photo_t = now_t
                            photo_dir = _dc_os.path.expanduser("~/5G/logs/debug/h65_photos")
                            _dc_os.makedirs(photo_dir, exist_ok=True)
                            import cv2 as _cv
                            filename = _dc_os.path.join(photo_dir, f"h65_{now_t:.2f}_w{board_w:.3f}_{state_str}.jpg")
                            _cv.imwrite(filename, frame_sig)
                except Exception:
                    pass
            if self.stop_evt.wait(self.period):
                break
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        _DC["on"] = False

    def stop(self):
        self.stop_evt.set()


def _dc_start(cfg):
    if _DC.get("reader") is not None:
        return
    if not _dc_os.path.isdir("/dev/v4l"):
        _dc_log.info("双摄：无 /dev/v4l，跳过")
        return
    path = _dc_find_device(cfg)
    if not path:
        _dc_log.info("双摄：没找到第二路相机，单摄模式继续")
        return
    sig_cfg = (cfg or {}).get("signal") or {}
    cam = (cfg or {}).get("camera") or {}
    # 2026-11-23：辅线负责 人行道/锥桶/挡板/红绿灯 时，必须 320x240 采集——
    # 那几个检测器全按 320x240 标定。开启 aux 就强制 320 采集（否则检测全错）。
    _aux = bool(cam.get("aux_detect", True))
    _DC["aux_on"] = _aux
    _fb = bool(cam.get("h65_lane_fallback", False))
    # 辅线要跑全分辨率再降采样（720p 视角才对）；只有纯红绿灯才允许 320 直采。
    _full = _aux or _fb
    r = _DcReader(path,
                  sig_cfg,
                  w=320, h=240,
                  fps=float(cam.get("signal_fps", 20)),
                  cw=int(cam.get("capture_width", 1280) if _full else cam.get("signal_width", 320)),
                  ch=int(cam.get("capture_height", 720) if _full else cam.get("signal_height", 240)),
                  xwf_cfg=(cfg or {}).get("xwf_aux") or {},
                  cone_enable=bool((cfg.get("mission", {}) or {}).get("cone_enable", True)))
    _DC["reader"] = r
    _DC["path"] = path
    try:
        _h65_lane_init(cfg)
    except Exception as e:
        _dc_log.warning("双摄：巡线兜底初始化失败 %r（不影响辅线检测）", e)
    r.start()
    _dc_log.info("双摄：已启用，辅线(人行道/锥桶/挡板/红绿灯)走 %s，%s（主相机继续跑巡线）",
                 path, "含辅线检测" if _aux else "仅红绿灯")


# ---- H65 巡线兜底（2026-11-19）----
# 现场实测：H65 是远视角（地平线在画面 1/3），用 XWF 的底行口径 0/40 检出；
# 把探测行上移到 y≈0.75h（=180）后 28/40 有效、跨度 219（与 230 标定一致）。
# 它的 err 带 -30 左右的固定偏置（安装/横摆差）——主相机健康时用"主 err − H65 err"
# 在线学习这个偏置（慢速 EMA），主相机掉线后用它+偏置低权限兜底（限幅 ±20、conf 0.3）。
_H65L = {"tr": None, "cfg": None, "off": 0.0, "on": False, "n": 0, "valid": 0,
         "t": 0.0, "last": None, "period": 0.10}   # 节流：最多 10Hz，别吃满 CPU


def _h65_lane_init(cfg):
    try:
        from .pipeline import HoughTracker
    except Exception:
        from vision.pipeline import HoughTracker
    v = dict((cfg or {}).get("camera") or {})
    v["lane_half_width_px"] = (cfg or {}).get("control", {}).get("lane_half_width_px", 115.0)
    v.update((cfg or {}).get("vision") or {})
    v["debug"] = False
    _H65L["cfg"] = v
    # 虚拟高度 181：底行=180，正是 H65 视野里车道可用的探测行
    _H65L["tr"] = HoughTracker(320, 181, v)
    # 2026-11-19 15:21 run：720p 采集 + 10Hz 兜底检测把视觉压到 7~12fps，
    # 主链路（阶跃门/PD）吃不消 —— 默认关闭，需要时在 config 打开。
    _H65L["on"] = bool((cfg or {}).get("camera", {}).get("h65_lane_fallback", False))
    _dc_log.info("双摄：H65 巡线兜底%s（探测行 y=180）", "已启用" if _H65L["on"] else "关闭")


def _h65_lane_err(frame):
    """返回 H65 视角的 err（未加偏置）；无效返回 None。"""
    if not _H65L["on"] or _H65L["tr"] is None or frame is None:
        return None
    now = _dc_tm.monotonic()
    if now - _H65L["t"] < _H65L["period"]:
        return _H65L["last"]      # 节流窗口内复用上次结果
    _H65L["t"] = now
    try:
        import cv2
        small = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)[:181, :]
        info = _H65L["tr"].detect(small)
        _H65L["n"] += 1
        if not info.valid:
            _H65L["last"] = None
            return None
        _H65L["valid"] += 1
        _H65L["last"] = float(info.error_px)
        return _H65L["last"]
    except Exception as exc:  # noqa: BLE001 - 兜底不能拖垮主流程
        _dc_log.debug("双摄：H65 巡线异常 %r", exc)
        return None


def _dc_apply():
    """挂两个钩子：VisionThread.__init__ 启动 reader；LatestSlot.publish 覆盖 signal。"""
    if getattr(_dc_apply, "_done", False):
        return
    try:
        from common import Perception, LatestSlot
        _VT = globals().get("VisionThread")
        if _VT is None:
            _dc_log.warning("双摄：找不到 VisionThread，跳过")
            return

        _o_init = _VT.__init__

        def _init(self, cfg, *a, **kw):
            _o_init(self, cfg, *a, **kw)
            try:
                _dc_start(cfg)
            except Exception as e:
                _dc_log.warning("双摄：启动失败 %r（不影响单摄）", e)

        _VT.__init__ = _init

        _o_stop = getattr(_VT, "stop", None)
        if _o_stop is not None:
            def _stop(self):
                r = _DC.get("reader")
                if r is not None:
                    try:
                        r.stop()
                    except Exception:
                        pass
                return _o_stop(self)
            _VT.stop = _stop

        _o_pub = LatestSlot.publish

        def _pub(self, value, stamp=None):
            # 判据只看"有没有新鲜结果"，不看 reader 是否活着——reader 崩了但 1s 内的
            # 最后一帧结果仍然有效；单摄模式下 sig 恒 None，这里等于空转。
            if isinstance(value, Perception):
                st = _DC.get("sig")
                age = _dc_tm.monotonic() - _DC.get("sig_t", 0.0)
                # 只用新鲜的、非 unknown 的辅线结果覆盖；主视觉结果不许被空值冲掉
                if st is not None and age <= 1.0:
                    try:
                        value.signal = st
                    except Exception:
                        pass
                # ---- 2026-11-23 双摄分工：把 XWF 辅线的 人行道/锥桶/挡板 并进感知 ----
                # 主相机(H65)已不再跑这几个检测器（_apply_phase_allow 里剔除了），
                # 所以这里直接写入，不存在两路同 label 打架。
                try:
                    ax = _DC.get("dets") or {}
                    ax_age = _dc_tm.monotonic() - float(_DC.get("dets_t", 0.0) or 0.0)
                    if _DC.get("aux_on") and ax and ax_age <= 1.0:
                        dets = getattr(value, "detections", None)
                        if dets is None:
                            dets = {}
                            value.detections = dets
                        for lab, d in ax.items():
                            dets[lab] = d
                except Exception:
                    pass
                # ---- H65 巡线兜底（2026-11-19）----
                try:
                    lane = getattr(value, "lane", None)
                    main_ok = bool(lane is not None and getattr(lane, "valid", False))
                    fr = _DC.get("frame")
                    fage = _dc_tm.monotonic() - float(_DC.get("frame_t", 0.0) or 0.0)
                    if fr is not None and fage <= 0.5:
                        e65 = _h65_lane_err(fr)
                        if e65 is not None:
                            if main_ok:
                                # 主相机健康：在线学偏置（慢 EMA，限 ±60）
                                _H65L["off"] += 0.02 * (float(lane.error_px) - e65)
                                _H65L["off"] = max(-60.0, min(60.0, _H65L["off"]))
                            else:
                                from common import LaneInfo
                                lim = 20.0
                                err65 = max(-lim, min(lim, e65 + _H65L["off"]))
                                w2 = float(getattr(value, "width", 320) or 320) / 2.0
                                value.lane = LaneInfo(
                                    valid=True, error_px=err65, confidence=0.30,
                                    center_px=w2 - err65)
                except Exception as e:
                    _dc_log.debug("双摄：巡线兜底异常 %r", e)
            return _o_pub(self, value, stamp)

        LatestSlot.publish = _pub
        _dc_apply._done = True
        _dc_log.info("双摄：钩子已挂（publish 覆盖 signal）")
    except Exception as e:
        _dc_log.warning("双摄：挂钩失败 %r", e)


_dc_apply()
# ===================== PATCH END =====================


# ===================== 停车拍照（XWF 高清） =====================
# 2026-12-03：用户要求"最后停完车之后用 XWF 拍一张高清照片"。
# 不复用 VideoCapture 另开一路——XWF 已被辅线线程独占，二次打开必然 -EBUSY。
# 辅线线程本来就把**全分辨率原始帧**存在 _DC["frame"]（未降采样，1280x720），
# 直接取这份帧写盘即可：零额外 USB 带宽、零额外解码开销。
def snapshot_aux(path_dir: str = "", tag: str = "park", max_age_sec: float = 2.0) -> str:
    """把辅线相机（XWF）当前帧存成 jpg，返回文件路径；失败返回空串。

    max_age_sec：帧超过这个时间就认为相机掉线/卡住，不存旧帧。
    """
    frame = _DC.get("frame")
    if frame is None:
        _dc_log.warning("拍照：辅线相机没有帧（XWF 未启用或掉线）")
        return ""
    age = _dc_tm.monotonic() - float(_DC.get("frame_t", 0.0) or 0.0)
    if age > float(max_age_sec):
        _dc_log.warning("拍照：辅线帧已过期 %.1fs，跳过（相机可能掉线）", age)
        return ""
    try:
        import cv2
    except Exception as exc:
        _dc_log.warning("拍照：没有 cv2 (%r)", exc)
        return ""
    d = path_dir or _dc_os.path.expanduser("~/5G/logs/photo")
    try:
        _dc_os.makedirs(d, exist_ok=True)
    except Exception:
        pass
    name = "%s_%s.jpg" % (tag, _dc_tm.strftime("%Y%m%d_%H%M%S"))
    dst = _dc_os.path.join(d, name)
    try:
        ok = cv2.imwrite(dst, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    except Exception as exc:
        _dc_log.warning("拍照：写盘失败 %r", exc)
        return ""
    if not ok:
        _dc_log.warning("拍照：imwrite 返回失败 %s", dst)
        return ""
    h, w = frame.shape[0], frame.shape[1]
    _dc_log.info("拍照：已保存 %s（XWF %dx%d，帧龄 %.2fs）", dst, w, h, age)
    return dst
# ===================== 停车拍照 END =====================
