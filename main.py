#!/usr/bin/env python3
"""裸机 5G 远程驾驶无人车 · 入口（无 ROS，单进程多线程，带录像防卡版）。"""

from __future__ import annotations

import argparse
import logging
import os
import re
import signal
import sys
import threading
import time
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from audio import AudioPlayer
from camera import CameraThread
from config import ConfigError, load_config
from common import VERSION, Heartbeat, LatestSlot, ModeManager
from control.loop import ControlThread
from control.pwm import PwmActuator
from logger import RunLogger, setup_logging
from mission.thread import MissionThread
from net.teleop_rx import TeleopLink
from net.video_tx import VideoSender
from vision.thread import VisionThread
from sensor.imu import ImuReader
from watchdog import WatchdogThread

log = logging.getLogger("main")


class App:
    def __init__(self, cfg: dict, dry_run: bool = False) -> None:
        self.cfg = cfg
        self.stop_event = threading.Event()
        self.fatal: "Exception | None" = None
        self.modes = ModeManager()
        self.hb = Heartbeat()
        self.frame_slot = LatestSlot()
        self.perception_slot = LatestSlot()
        self.signal_slot = LatestSlot()
        self.mission_slot = LatestSlot()
        self.teleop_slot = LatestSlot()
        self.imu_slot = LatestSlot()

        self.run_logger = RunLogger(cfg)
        self.run_logger.open()
        self.audio = AudioPlayer(cfg, on_error=self._on_thread_error)
        self.actuator = PwmActuator(cfg, dry_run=dry_run)
        self.imu = ImuReader(cfg, self.imu_slot, on_error=self._on_thread_error)
        self.threads = []

        self.camera = CameraThread(cfg, self.frame_slot, self.hb, on_error=self._on_thread_error)
        self.vision = VisionThread(
            cfg, self.frame_slot, self.perception_slot, self.hb, logger=self.run_logger,
            on_error=self._on_thread_error, mission_slot=self.mission_slot,
        )
        self.mission = MissionThread(
            cfg, self.perception_slot, self.mission_slot, self.signal_slot, self.modes, self.hb,
            audio=self.audio, logger=self.run_logger, on_error=self._on_thread_error,
        )
        self.control = ControlThread(
            cfg, self.actuator, self.perception_slot, self.mission_slot, self.teleop_slot,
            self.imu_slot, self.modes, self.hb, on_error=self._on_thread_error,
        )
        self.watchdog = WatchdogThread(cfg, self.actuator, self.hb, self.modes, on_error=self._on_thread_error)
        self.teleop = TeleopLink(cfg, self.teleop_slot, self.modes, self.hb, on_error=self._on_thread_error)
        self.video = VideoSender(cfg, self.frame_slot, self.hb, on_error=self._on_thread_error)
        
        self.video_writer = None  # 录像句柄

    def _on_thread_error(self, name: str, exc: Exception) -> None:
        log.exception("线程 %s 异常退出: %s", name, exc)
        self.fatal = exc
        self.modes.estop()
        try:
            self.actuator.brake()
        except Exception:
            log.exception("故障停机时刹车失败")
        finally:
            self.stop_event.set()

    def start(self) -> None:
        self.actuator.brake()
        for t in (self.audio, self.camera, self.vision, self.mission, self.control, self.watchdog, self.teleop, self.video, self.imu):
            t.start()
            self.threads.append(t)
        log.info("全部线程已启动（默认 REMOTE + 刹车） version=%s", VERSION)

    def install_signals(self) -> None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, self._on_signal)
            except Exception:
                pass

    def _on_signal(self, signum, _frame) -> None:
        log.warning("收到信号 %s，正在停车退出", signum)
        self.stop_event.set()

    def run(self) -> int:
        self.start()
        self.install_signals()

        debug_dir = os.path.expanduser("~/5G/logs/debug")
        os.makedirs(debug_dir, exist_ok=True)

        # 2026-11-17：jpg 存图跟着 vision.debug 开关走。存图会抢 SD 卡 IO，
        # 实测把视觉压到 14.7fps（目标 30）；不开 debug 时连 main_debug.jpg 也不写。
        save_jpg = bool((self.cfg.get("vision", {}) or {}).get("debug", False))

        # 视频保存配置：每秒 15 帧，确保树莓派不卡
        video_path = os.path.join(debug_dir, f"run_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        log.info("录像: %s（5fps 左=原图+中心线 右=掩码） | jpg 存图: %s",
                 video_path, "开" if save_jpg else "关（看 run.log 的 [锥桶]/[泊车] 行）")
        
        next_log = time.monotonic()
        self._t0 = time.monotonic()      # 日志里的相对时间基准（秒）
        # 日志事件状态（只在变化时打，避免 1Hz 刷屏；grep 【 就能看到所有异常）
        prev_state = ""
        prev_reason = "ok"
        fps_warned = False
        last_video = 0.0
        # 2026-12-03：停车入位后拍一张 XWF 高清照（见 vision.thread.snapshot_aux）。
        # 延迟 0.8s 拍，等刹车脉冲走完、车身停稳；只拍一次。
        photo_at = 0.0
        photo_done = False
        while not self.stop_event.is_set():
            now = time.monotonic()

            # 停车照片：到点就拍（帧来自辅线线程缓存的全分辨率原图）
            if photo_at and now >= photo_at:
                photo_at = 0.0
                try:
                    from vision.thread import snapshot_aux
                    _p = snapshot_aux(tag="park")
                    if _p:
                        log.info("【拍照】停车照片已保存: %s", _p)
                    else:
                        log.warning("停车照片未保存（XWF 无可用帧，可能掉线）")
                except Exception as _exc:
                    log.warning("停车拍照异常: %r", _exc)

            # 快照每 50ms 取一次（LatestSlot 只读，开销可忽略）。原来这三个只在
            # 1Hz 日志分支里取，导致录像段只能拿到 1 秒前的旧帧。
            out, _, _ = self.mission_slot.get()
            perce, _, _ = self.perception_slot.get()
            frame_obj, _, _ = self.frame_slot.get()

            if now >= next_log:
                next_log = now + 1.0

                if out is not None:
                    self.run_logger.log_frame(
                        now, out.state, out.mode, out.note,
                        self.control.last_steer, out.speed_pwm, perce,
                        bias=float(getattr(self.control, "last_bias_total", 0.0) or 0.0),
                        err_ctrl=float(getattr(self.control, "last_err_ctrl", 0.0) or 0.0),
                        limit_px=float(getattr(self.control, "last_limit_px", 0.0) or 0.0),
                    )

                if out is not None and perce is not None:
                    lane = perce.lane
                    pipe = getattr(self.vision, "pipeline", None)
                    tr = getattr(pipe, "last_trace", None) or {}
                    eng = str(tr.get("engine", "?"))
                    hw = float(tr.get("hw", 0) or 0)
                    lost = int(getattr(pipe, "lost_keep_frames", 0) or 0)
                    fps = float(getattr(self.vision, "_fps", 0.0) or 0.0)
                    reason = str(getattr(getattr(self.control, "trust", None),
                                         "last_reason", "ok"))
                    dets_map = perce.detections or {}
                    dets = " ".join(
                        f"{k}({d:.1f}m)" if (d := float(getattr(v_, 'distance_m', 0) or 0)) > 0
                        else f"{k}(??)"
                        for k, v_ in dets_map.items()
                    ) or "无"
                    # 红绿灯：detect_signal 的判据体现在 dets 里（signal_red / signal_green），
                    # 而 SignalState.state 在"没成对灯"时仍是 unknown。两者都要看，
                    # 否则日志会出现"检出 signal_red 但 sig=unknown"的自相矛盾。
                    sig_state = str(getattr(getattr(perce, "signal", None), "state", "unknown"))
                    if "signal_red" in dets_map:
                        sig = f"{sig_state}/红"
                    elif "signal_green" in dets_map:
                        sig = f"{sig_state}/绿"
                    else:
                        sig = f"{sig_state}/-"
                    err = lane.error_px if lane.valid else float("nan")

                    # ---- 单行状态（1Hz）：一行装下定位问题需要的全部字段 ----
                    # 字段：时间 状态 油门 舵角 | 巡线(err/置信度/引擎/学到的半车道宽/丢线帧) |
                    #       bias(实际生效偏置，已过几何限幅) ctl_err(控制误差) |
                    #       检测(名称+距离) | 红绿灯状态 | 视觉fps | 信任门原因
                    log.info(
                        "[%7.1fs] %-13s v=%-5.0f 舵=%3.0f° | err=%+6.1f conf=%.2f %-18s hw=%3.0f 丢=%d"
                        " | bias=%+.0f ctl=%+.0f"
                        " | det: %s | sig=%s | %.1ffps | %s",
                        now - self._t0, str(out.state), out.speed_pwm, self.control.last_steer,
                        err if lane.valid else 0.0, lane.confidence, eng, hw, lost,
                        float(getattr(self.control, "last_bias_total", 0.0) or 0.0),
                        float(getattr(self.control, "last_err_ctrl", 0.0) or 0.0),
                        dets, sig, fps, reason,
                    )

                    # ---- 事件日志：只在状态变化/异常时打，正常跑的时候不出声 ----
                    if str(out.state) != prev_state:
                        if prev_state:
                            log.warning("【切换】%s -> %s (%s)",
                                        prev_state, out.state, out.note)
                        prev_state = str(out.state)
                        # 停车入位 -> 0.8s 后拍 XWF 高清照（只拍一次）
                        if str(out.state) == "PARKED" and not photo_done:
                            photo_done = True
                            photo_at = now + 0.8
                    if lost and lost % 15 == 0:
                        log.warning("【丢线】连续 %d 帧（约 %.1fs）找不到车道线，引擎 %s",
                                    lost, lost / max(1e-6, fps), eng)
                    if reason != prev_reason:
                        log.warning("【信任门】%s (conf=%.2f err=%+.0f 舵=%.0f°)",
                                    reason, lane.confidence, err if lane.valid else 0.0,
                                    self.control.last_steer)
                        prev_reason = reason
                    if 0 < fps < 8.0 and not fps_warned:
                        log.warning("【性能】视觉只有 %.1ffps，低于 8fps：查 CPU 温度/占用", fps)
                        fps_warned = True
                    elif fps >= 8.0:
                        fps_warned = False


            if frame_obj is not None and frame_obj.image is not None and (now - last_video) >= 0.2:
                last_video = now
                # 缩小原图防止卡顿
                img_raw = cv2.resize(frame_obj.image, (320, 240))
                
                # ==========================================================
                # 2026-11-20 录像改成"检测视角"：
                #   左 = 实际喂给行扫描的图（crop 0.75 后）+ ROI + 左/右线 + 中心
                #   右 = 白线掩码 + ROI + 中心
                # 原来左半用全幅 img_raw，和检测输入不是同一张图（crop 差异被藏住），
                # 复盘时经常"看着有线却丢线"，就是这个错位造成的。
                # ==========================================================
                _pipe = getattr(self.vision, "pipeline", None)
                lane_img = getattr(_pipe, "last_lane_img", None)
                if lane_img is None:
                    lane_img = img_raw                      # track 引擎或其他情况回落
                # 2026-12-05 19:45 用户："把 XWF 画面也保存，替代 H65 那个"。
                #   录像左半改成 XWF 辅线视角 + 实时检测框：挡板/锥桶/胶带/人行道
                #   都在 XWF 上跑，之前录像只有 H65 巡线画面，复盘时根本看不到
                #   挡板到底有没有检出来。XWF 掉线时自动回落到 H65 画面。
                _ln = perce.lane if perce is not None else None
                _valid = bool(_ln is not None and getattr(_ln, "valid", False))
                try:
                    from vision import lane as _lane_mod
                    _roi_y = int(float(_lane_mod.ROI_TOP_RATIO) * 240)
                except Exception:
                    _roi_y = 100
                _use_xwf = False
                _xdc = None
                try:
                    from vision.thread import _DC as _xdc
                    _xf = _xdc.get("frame")
                    _use_xwf = (_xf is not None
                                and float(_xdc.get("frame_t", 0.0) or 0.0) > 0.0)
                except Exception:
                    _xf, _use_xwf = None, False
                if _use_xwf:
                    left = cv2.resize(_xf, (320, 240)).copy()
                    for _lab, _d in (_xdc.get("dets") or {}).items():
                        _bx1 = int((_d.cx - _d.w / 2.0) * 320)
                        _by1 = int((_d.cy - _d.h / 2.0) * 240)
                        _bx2 = int((_d.cx + _d.w / 2.0) * 320)
                        _by2 = int((_d.cy + _d.h / 2.0) * 240)
                        _col = (0, 255, 0) if _lab == "barrier" else (0, 255, 255)
                        cv2.rectangle(left, (_bx1, _by1), (_bx2, _by2), _col, 1)
                        cv2.putText(left, _lab, (_bx1, max(10, _by1 - 2)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, _col, 1)
                    cv2.putText(left, "XWF aux", (3, 11),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
                else:
                    left = cv2.resize(lane_img, (320, 240)).copy()
                    cv2.line(left, (0, _roi_y), (319, _roi_y), (110, 110, 110), 1)
                    cv2.line(left, (160, 0), (160, 239), (0, 0, 255), 1)   # 画面中线
                    if _valid:
                        for _x, _c in ((getattr(_ln, "left_px", 0), (255, 255, 0)),
                                       (getattr(_ln, "right_px", 0), (255, 0, 255))):
                            if _x and _x > 0:
                                cv2.line(left, (int(_x), _roi_y), (int(_x), 239), _c, 1)
                        cv2.line(left, (int(_ln.center_px), _roi_y),
                                 (int(_ln.center_px), 239), (0, 255, 0), 1)
                        _span = int(_ln.right_px - _ln.left_px) if getattr(_ln, "left_px", 0) > 0 else -1
                        cv2.putText(left, "err%+.0f c%.2f span%d" % (_ln.error_px, _ln.confidence, _span),
                                    (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 255), 1)

                mask = getattr(_pipe, "last_mask", None)
                if mask is None and lane_img is not None:
                    # pipeline 的 last_mask 在 pure 分支不一定有值（多个分支会重置它），
                    # 这里自己算一张"白线掩码"给眼睛看：低饱和 + 高亮度。
                    # 红跑道 S≈200 被 S<=60 排除，白线 S 低 V 高保留。
                    try:
                        _h = cv2.cvtColor(lane_img, cv2.COLOR_BGR2HSV)
                        mask = cv2.inRange(_h, (0, 0, 140), (180, 60, 255))
                    except Exception:
                        mask = None
                if mask is not None:
                    mask_bgr = (cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                                if len(mask.shape) == 2 else mask.copy())
                    right = cv2.resize(mask_bgr, (320, 240))
                    cv2.line(right, (0, _roi_y), (319, _roi_y), (110, 110, 110), 1)
                    if _valid:
                        cv2.line(right, (int(_ln.center_px), _roi_y),
                                 (int(_ln.center_px), 239), (0, 255, 0), 1)
                    cv2.putText(right, "whitemask", (3, 11), cv2.FONT_HERSHEY_SIMPLEX,
                                0.33, (0, 255, 0), 1)
                    combined = np.hstack((left, right))
                else:
                    combined = np.hstack((left, left))

                # ==========================================
                # 🔥 视频写入逻辑（极速版）
                # ==========================================
                if self.video_writer is None:
                    self.video_writer = cv2.VideoWriter(video_path, fourcc, 5.0, (640, 240))
                
                if self.video_writer.isOpened():
                    self.video_writer.write(combined)

                # 可选：单张 jpg 覆盖（5Hz），只在 vision.debug=true 时写
                if save_jpg:
                    cv2.imwrite(os.path.join(debug_dir, "main_debug.jpg"), combined)

            self.stop_event.wait(0.05)

        self.shutdown()
        return 1 if self.fatal is not None else 0

    def shutdown(self) -> None:
        log.info("开始停机")
        for t in self.threads:
            t.stop()
        try:
            self.actuator.brake()
        except Exception:
            pass
        for t in self.threads:
            if t.is_alive():
                t.join(timeout=1.0)
        
        if self.video_writer is not None:
            self.video_writer.release()
            
        self.vision.pipeline.close()
        self.actuator.close()
        self.run_logger.close()
        log.info("已停机，录像已保存")


def print_blessing():
    art = r"""
    ✨ 启动法阵加载中 ✨

                 _ooOoo_
                o8888888o
                88" . "88
                (| -_- |)
                O\  =  /O
             ____/`---'\____
           .'  \\|     |//  `.
          /  \\|||  :  |||//  \
         /  _||||| -:- |||||-  \
         |   | \\\  -  /// |   |
         | \_|  ''\---/''  |   |
         \  .-\__  `-`  ___/-. /
       ___`. .'  /--.--\  `. . __
    ."" '<  `.___\_<|>_/___.'  >'"".'
   | | :  `- \`.;`\ _ /`;.`/ - ` : | |
   \  \ `-.   \_ __\ /__ _/   .-` /  /
======`-.____`-.___\_____/___.-`____.-'======
                   `=---='

           ☯ 乾 ☰        坤 ☷ ☯
             ☲ 离      坎 ☵
               ☳ 震  巽 ☴
                 ☶ 艮

    【佛祖保佑】南无阿弥陀佛 / 不撞车 / 不卡死 / 视觉全跑通
    """
    print(art)


def main(argv=None) -> int:
    print_blessing()

    # 2026-11-30 16:28 用户要求紧凑写法：`--s5`（红灯停 5s）、`--s5c2`（红灯 5s + 锥桶左右对调）。
    # argparse 不支持 "--s5" 这种粘在一起的短选项，所以先在这里剥掉，剩下的再交给 argparse。
    #   --sN    红灯停 N 秒（不加 = 用 config 的 signal_max_stop_sec，现在 7）
    #   c1      = 常规摆法（第 1 锥在右、车往左避）—— 默认
    #   c2      = 锥桶左右对调（第 1 锥在左、车往右避）
    raw = list(sys.argv[1:] if argv is None else argv)
    _compact_sig = None
    _compact_cone = None
    _compact_park = None
    _rest = []
    for _a in raw:
        # 支持 --s5 / --s5c2 / --s5p1 / --s5c2p1 连写
        _m = re.match(r"^--s(\d+(?:\.\d+)?)(?:c(\d+))?(?:p([12]))?$", _a)
        if _m:
            _compact_sig = float(_m.group(1))
            if _m.group(2):
                _compact_cone = int(_m.group(2))
            if _m.group(3):
                _compact_park = "LEFT" if _m.group(3) == "1" else "RIGHT"
            continue
        # 2026-12-01 16:01：`--p1` = 停左边，`--p2` = 停右边（强制方向，跳过视觉判侧）
        _p = re.match(r"^--p([12])$", _a)
        if _p:
            _compact_park = "LEFT" if _p.group(1) == "1" else "RIGHT"
            continue
        _rest.append(_a)

    parser = argparse.ArgumentParser(description="5G 远程驾驶无人车 · 裸机程序")
    parser.add_argument("-c", "--config", default=os.path.join(BASE_DIR, "config.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="不写 sysfs PWM，仅打印（桌面联调）")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--check", action="store_true", help="只校验配置后退出")
    parser.add_argument("--edge-px", type=float, default=None,
                        help="测试：沿车道一侧定距行驶（px，+右 / -左），0=关闭。"
                             "只做循迹+固定偏置，跳过锥桶/泊车/红绿灯")
    parser.add_argument("--edge-speed", type=float, default=None,
                        help="测试：edge 模式的速度（PWM 值，默认用 speed.cruise）")
    parser.add_argument("--phase", type=int, default=None,
                        help="测试用：直接从该阶段开始（4=只测锥桶+泊车，跳过人行道/红绿灯）")
    parser.add_argument("--s", dest="sig_sec", type=float, default=None,
                        help="红灯停几秒（也支持紧凑写法 --s5）。不填用 config 的值")
    parser.add_argument("--cone", dest="cone_mode", type=int, choices=(1, 2), default=None,
                        help="锥桶摆法：1=常规（第1锥在右），2=左右对调（第1锥在左）")
    args = parser.parse_args(_rest)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"配置错误: {exc}", file=sys.stderr)
        return 2
    _sig = _compact_sig if _compact_sig is not None else args.sig_sec
    _cone = _compact_cone if _compact_cone is not None else args.cone_mode
    if _sig is not None:
        cfg.setdefault("mission", {})["signal_max_stop_sec"] = float(_sig)
        print(f"[红灯] 停 {_sig:g}s（覆盖 config 的 signal_max_stop_sec）")
    if _cone is not None:
        _flip = (_cone == 2)
        cfg.setdefault("mission", {})["cone_dir_flip"] = _flip
        print(f"[锥桶] 摆法 c{_cone}：第 1 锥在{'左（往右避）' if _flip else '右（往左避）'}"
              f"   cone_dir_flip={_flip}")
    if _compact_park is not None:
        cfg.setdefault("mission", {})["park_force_side"] = _compact_park
        print(f"[泊车] 强制停{'左' if _compact_park == 'LEFT' else '右'}边"
              f"（跳过视觉判侧）   park_force_side={_compact_park}")
    if args.phase is not None:
        cfg.setdefault("mission", {})["start_phase"] = int(args.phase)
        print(f"[测试模式] start_phase={args.phase}（4 = 跳过人行道/红绿灯，只测锥桶+泊车）")
    if args.edge_px is not None:
        cfg.setdefault("mission", {})["edge_drive_px"] = float(args.edge_px)
        if args.edge_speed is not None:
            cfg["mission"]["edge_drive_speed"] = float(args.edge_speed)
        print(f"[边缘测试] edge_drive_px={args.edge_px:+.0f}px"
              f"（{args.edge_px * 0.5:+.0f}cm）；只跑循迹，跳过锥桶/泊车/红绿灯")
    if args.check:
        print(f"配置通过校验: {args.config}")
        return 0
    os.chdir(os.path.dirname(os.path.abspath(args.config)) or ".")
    setup_logging(cfg.get("log", {}).get("dir", "./logs"), getattr(logging, args.log_level.upper(), logging.INFO))

    try:
        app = App(cfg, dry_run=args.dry_run)
    except Exception as exc:
        log.exception("初始化失败: %s", exc)
        return 2
    return app.run()


if __name__ == "__main__":
    sys.exit(main())