#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5G 车上代码版本体检：逐项核对关键改动标记 + 配置生效值 + 运行时实际状态。

用法：
  python3 tools/check_version.py                  # 只报告，不判失败
  python3 tools/check_version.py --expect auto     # 断言按场地自动选（推荐，明天红底）
  python3 tools/check_version.py --expect lite     # 断言强制 lite（室内白瓷砖）
  python3 tools/check_version.py --expect struct   # 断言强制原版 struct
  python3 tools/check_version.py --short          # 只打印 MISS/WARN

判据是"改动标记"，不是文件 hash —— 车上手工调过参数不会误报，
但漏打补丁 / 配置没写 / 代码装了没启用，都会被抓出来。
"""
from __future__ import annotations

import argparse
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

R = []
OK, MISS, WARN, INFO = "OK", "MISS", "WARN", "INFO"


def rec(group, name, status, detail="", hint=""):
    R.append((group, name, status, detail, hint))


def src(rel):
    p = os.path.join(ROOT, rel)
    if not os.path.isfile(p):
        return None
    try:
        return io.open(p, encoding="utf-8", errors="replace").read()
    except Exception:
        return None


def has(rel, *marks):
    s = src(rel)
    if s is None:
        return False, "文件不存在"
    miss = [m for m in marks if m not in s]
    return (not miss), ("缺 " + "/".join(miss) if miss else "")


def check(group, name, rel, marks, hint="", level=MISS):
    ok, detail = has(rel, *marks)
    rec(group, name, OK if ok else level, detail, "" if ok else hint)


def either(group, name, options, hint="", level=MISS):
    """二选一/多选一：补丁方案与追加块方案都算最新。"""
    for rel, marks, tag in options:
        ok, _ = has(rel, *marks)
        if ok:
            rec(group, name, OK, "来源: " + tag)
            return
    rec(group, name, level, "两种方案都没找到", hint)


# ---------------------------------------------------------------- 1) 代码标记
def code_checks():
    g = "视觉"
    check(g, "pure 滑动窗口巡线", "vision/track.py", ("def detect_pure",),
          "缺锁自己车道的算法，会跳车道（err 恒定大偏）")
    check(g, "脚下车道播种", "vision/track.py", ("_pure_miss",),
          "首帧基准是写死 0.3w/0.7w，摄像头偏就瞄错车道")
    check(g, "track 尾部函数完整", "vision/track.py",
          ("def draw", "def steer_from_error"),
          "队友全文件替换会删掉这两个，vision/debug.py 导入会崩")
    check(g, "信号灯用未擦除原图", "vision/pipeline.py", ("img_raw",),
          "remove_crosswalk 误触发时会把灯箱埋掉（sp2 44s 实测）")
    check(g, "斑马线擦除 ROI 下限", "vision/pipeline.py", ("0.35 * h",))
    check(g, "pure 已接入 pipeline", "vision/pipeline.py", ("detect_pure",),
          "算法在但没接，主程序仍跑旧循迹")
    check(g, "SignalState.board_w 字段", "common.py", ("board_w",),
          "状态机读不到黑箱宽度，视觉提前刹车失效")
    check(g, "箱级结构验证", "vision/signal.py", ("_board_evidence", "BOARD_V_MAX"))
    check(g, "纯色块误报防护", "vision/signal.py", ("CORE_DENSITY_MAX",),
          "红色大圆/红机器人会误判成红灯")
    either(g, "lite 红绿灯检测器", [
        ("vision/signal.py", ("def _lite_raw",), "追加块方案"),
        ("vision/signal.py", ("def detect_signal_lite",), "补丁/母版方案"),
    ], "实车白瓷砖场地绿灯识别靠它，缺了会全程 CRUISE 闯红灯")
    either(g, "过灯闩锁", [
        ("vision/signal.py", ("_LITE_LATCH",), "追加块方案"),
        ("vision/pipeline.py", ("_lite_passed",), "补丁/母版方案"),
    ], "过灯后杂物会被误判成红灯，车会二次刹停")
    either(g, "红底场地自动避让", [
        ("vision/signal.py", ("_ground_kind", "_SITE"), "v2 追加块"),
    ], "明天红色操场靠它在发车前自动切 struct；没有就赛前手动改 mode: struct",
        level=WARN)

    g = "状态机"
    check(g, "完整状态枚举", "mission/state_machine.py", ("ESTOP", "SLALOM_RETURN"))
    check(g, "等不到绿灯兜底", "mission/state_machine.py", ("signal_passed_timeout",),
          "灯坏/逆光时 phase3 会永久卡死，锥桶停车区全丢")
    check(g, "视觉距离用 board_w", "mission/state_machine.py", ("_vision_dist_w",),
          "读灯组 w(0.03~0.05) 永远够不着刹车门")
    check(g, "宽度门 slow/stop", "mission/state_machine.py",
          ("signal_slow_w", "signal_stop_w"))
    check(g, "board_w 跨帧保持", "mission/state_machine.py", ("_board_w_hold",),
          "黑箱闪断会让减速/刹停反复横跳")
    check(g, "绿灯放行不被红框否决", "mission/state_machine.py", ("xwf_green",),
          "未点亮红镜片会一票否决绿灯，只能等 18s 超时")
    check(g, "日志有识别结果且不刷屏", "mission/thread.py",
          ("_last_log_key", "视觉灯"), "日志只有状态变化才打一行")

    g = "控制/主线程"
    check(g, "循迹零点偏置", "control/loop.py", ("base_bias",))
    check(g, "速度斜坡", "control/loop.py", ("speed_slew",))
    check(g, "启动防窜(预置已在刹车)", "control/pwm.py", ("self._braking = True",),
          "main 启动第一次刹车会打反转脉冲，静止的车窜一下")
    check(g, "语音播录音", "audio.py", ("ffplay", "_play_record"))
    check(g, "shutdown 分步容错", "main.py", ("关闭视觉管线失败",))

    g = "发车复位"
    either(g, "过灯闩锁发车复位", [
        ("vision/thread.py", ("_latch_epoch", "reset_signal_latch"), "epoch 钩子方案"),
        ("mission/state_machine.py", ("reset_lite_latch",), "reset() 调用方案"),
    ], "同一进程切第二次 AUTO 会带着已过灯闩锁冲红灯；每趟重启 main.py 可绕过",
        level=WARN)


# ---------------------------------------------------------------- 2) 配置生效值
def cfg_checks(expect):
    g = "配置"
    try:
        import yaml
        cfg = yaml.safe_load(io.open(os.path.join(ROOT, "config.yaml"), encoding="utf-8")) or {}
    except Exception as exc:
        rec(g, "config.yaml 可读", MISS, str(exc))
        return None

    cam = cfg.get("camera") or {}
    vis = cfg.get("vision") or {}
    sig = cfg.get("signal") or {}
    mis = cfg.get("mission") or {}
    ctl = cfg.get("control") or {}
    aud = cfg.get("audio") or {}
    spd = cfg.get("speed") or {}
    veh = cfg.get("vehicle") or {}

    v = str(cam.get("lane_algo", "(未写)"))
    rec(g, "camera.lane_algo", OK if v == "pure" else MISS, v,
        "" if v == "pure" else "缺这行 pipeline 默认走会跳车道的 rowscan")

    mode_sig = str(sig.get("mode", "struct"))
    mode_vis = str(vis.get("signal_mode", "struct"))
    if mode_sig == "auto":
        effective = "auto"
    elif mode_sig == "lite" or mode_vis == "lite":
        effective = "lite"
    else:
        effective = "struct"
    rec(g, "红绿灯通道生效值", INFO,
        "signal.mode=%s / vision.signal_mode=%s -> %s" % (mode_sig, mode_vis, effective))
    if expect:
        rec(g, "期望通道 --expect %s" % expect,
            OK if effective == expect else MISS, "实际 " + effective,
            "" if effective == expect else
            ("把 config.yaml 的 signal: 段改成  mode: %s" % expect))

    for k, sec, why in (("signal_slow_w", mis, "视觉减速门"),
                        ("signal_stop_w", mis, "视觉提前刹停门"),
                        ("steer_bias_px", ctl, "循迹零点偏置")):
        ok = k in sec
        rec(g, "%s" % k, OK if ok else WARN, str(sec.get(k, "(未写)")),
            "" if ok else why + "未显式配置，用代码默认值")

    f = str(aud.get("file", ""))
    rec(g, "audio.file 存在", OK if f and os.path.isfile(f) else WARN, f or "(未写)",
        "" if f and os.path.isfile(f) else "录音找不到会退回 espeak")
    rec(g, "audio.device", INFO, str(aud.get("device", "(未写)")))
    rec(g, "audio.volume", INFO, str(aud.get("volume", "(默认)")))
    rec(g, "speed.cruise", INFO, str(spd.get("cruise", "(未写)")))
    rec(g, "servo_center_us", INFO, str(veh.get("servo_center_us", "(未写)")))
    rv = veh.get("brake_reverse_sec", None)
    if rv is not None and float(rv) > 0.5:
        rec(g, "brake_reverse_sec", WARN, str(rv),
            "室内慢速测试反转急刹太猛，建议 0.15 或 0")
    else:
        rec(g, "brake_reverse_sec", OK, str(rv))
    return cfg


# ---------------------------------------------------------------- 3) 运行时
def runtime_checks(cfg):
    g = "运行时"
    files = ["common.py", "audio.py", "main.py",
             "vision/signal.py", "vision/track.py", "vision/pipeline.py",
             "vision/thread.py", "mission/state_machine.py", "mission/thread.py",
             "control/loop.py", "control/pwm.py"]
    bad = []
    for f in files:
        s = src(f)
        if s is None:
            bad.append(f + "(缺)")
            continue
        try:
            compile(s, f, "exec")
        except SyntaxError as exc:
            bad.append("%s:%s" % (f, exc.lineno))
    rec(g, "关键文件语法编译", OK if not bad else MISS, "; ".join(bad))

    try:
        import importlib
        for m in ("vision.signal", "vision.track", "vision.pipeline",
                  "mission.state_machine", "control.loop"):
            importlib.import_module(m)
        rec(g, "关键模块 import", OK, "5/5")
    except Exception as exc:
        rec(g, "关键模块 import", MISS, "%s: %s" % (type(exc).__name__, exc))

    try:
        from vision import signal as sig
        s = src("vision/signal.py") or ""
        n = s.count("def detect_signal(")
        if "_STRUCT_DETECT_V2" in s and n > 2:
            rec(g, "追加块重复", WARN, "detect_signal 定义 %d 处" % n,
                "追加块贴了多次；功能无害但文件变脏")
        else:
            rec(g, "追加块重复", OK, "detect_signal 定义 %d 处" % n)
        rec(g, "detect_signal 分流", INFO,
            "追加块方案" if hasattr(sig, "_STRUCT_DETECT_V2") else "母版/补丁方案")
        site = getattr(sig, "_SITE", None)
        if site is not None:
            rec(g, "场地判定状态", INFO, str(site.get("name") or "(未定/待发车)"))
        rec(g, "lite 检测器可调用", OK if hasattr(sig, "detect_signal_lite") else MISS,
            "" if hasattr(sig, "detect_signal_lite") else "signal.py 缺 detect_signal_lite")
    except Exception as exc:
        rec(g, "signal 模块自检", MISS, str(exc))

    if cfg is None:
        return
    try:
        from vision.pipeline import VisionPipeline
        v = dict(cfg.get("camera") or {})
        v["lane_half_width_px"] = (cfg.get("control") or {}).get("lane_half_width_px", 96.0)
        v.update(cfg.get("vision") or {})
        p = VisionPipeline(v)
        la = getattr(p, "lane_algo", "(无)")
        rec(g, "pipeline 实际 lane_algo", OK if la == "pure" else MISS, str(la),
            "" if la == "pure" else "配置写了但没生效，检查 vision/thread.py 是否透传 cfg['vision']")
        sm = getattr(p, "signal_mode", "(无此字段)")
        rec(g, "pipeline 实际 signal_mode", INFO, str(sm))
        if hasattr(p, "close"):
            p.close()
    except Exception as exc:
        rec(g, "pipeline 实例化", MISS, "%s: %s" % (type(exc).__name__, exc))


# ---------------------------------------------------------------- 输出
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect", choices=("auto", "lite", "struct"), default="")
    ap.add_argument("--short", action="store_true")
    a = ap.parse_args()

    code_checks()
    cfg = cfg_checks(a.expect)
    runtime_checks(cfg)

    print("=" * 68)
    print("5G 代码版本体检  目录:", ROOT)
    print("=" * 68)
    last = ""
    for group, name, st, detail, hint in R:
        if a.short and st in (OK, INFO):
            continue
        if group != last:
            print("[%s]" % group)
            last = group
        print("  %-5s %-28s %s" % (st, name, detail))
    n_ok = sum(1 for x in R if x[2] == OK)
    n_miss = sum(1 for x in R if x[2] == MISS)
    n_warn = sum(1 for x in R if x[2] == WARN)
    print("-" * 68)
    print("结论: %d OK / %d MISS / %d WARN / %d INFO  ->  %s" %
          (n_ok, n_miss, n_warn, sum(1 for x in R if x[2] == INFO),
           "全部最新" if n_miss == 0 else "有 %d 处不是最新" % n_miss))
    hints = [(x[1], x[4]) for x in R if x[2] in (MISS, WARN) and x[4]]
    if hints:
        print("-" * 68)
        print("待办:")
        for name, h in hints:
            print("  - %s: %s" % (name, h))
    print("=" * 68)
    return 1 if n_miss else 0


if __name__ == "__main__":
    sys.exit(main())
