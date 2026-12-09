#!/usr/bin/env python3
"""检查车上这份代码是不是最新的（逐个文件比对"版本特征"）。

为什么需要它：改完代码用 scp/tar 同步时，很容易漏传一两个文件，
而漏传的症状往往是运行时报 ImportError 或"参数不认识"——排查成本很高。
这个脚本用"每个文件独有的特征字符串"来判断版本，不依赖时间戳或 md5。

    python3 tools/verify_install.py
    python3 tools/verify_install.py --dir ~/5G     # 检查别的目录
"""
from __future__ import annotations

import argparse
import os
import sys

# (相对路径, 该文件独有的特征字符串, 缺失时给人的提示)
CHECKS = [
    ("vision/signal.py", "OVER_V", "红绿灯新版（先找过曝亮斑再判色）"),
    ("vision/crosswalk.py", "_count_stripes", "横道新版（投影扫描 + 竖条纹）"),
    ("vision/crosswalk.py", "MAX_WHITE_RATIO", "横道（整片发白拒绝）"),
    ("vision/cone.py", "MAX_DISTANCE_M", "锥桶（距离窗口）"),
    ("vision/barrier.py", "MIN_SOLIDITY", "挡板"),
    ("vision/track.py", "TrackDetector", "纯巡线（lane_algo: track）"),
    ("vision/common.py", "configure_distance", "距离模型可标定（vision.distance）"),
    ("control/pwm.py", "LgpioPwm", "软件 PWM（可与音响共存）"),
    ("control/pwm.py", "steer_trim_us", "硬件偏右补偿"),
    ("control/pwm.py", "def hold", "上电/收车写空挡（不抽动）"),
    ("control/rt.py", "set_cv_threads", "OpenCV 单线程 + 绑核 + 实时调度（降抖动）"),
    ("tools/check_jitter.py", "JitterStats", "抖动测量工具"),
    ("tools/check_pwm_precision.py", "回算 us", "PWM 脉宽精度检查"),
    ("tools/fix_config.py", "DEFAULT_UNITS", "配置自检/修复（单位换算、enable、device）"),
    ("tools/fix_v2.py", "MOTOR_FREQ", "电机参数回滚到 200Hz/1500us/1000us"),
    ("tools/fix_car.py", "do_config", "现场一键修复（电机/刹车/看门狗/音频）"),
    ("tools/check_barrier.py", "detect_barrier", "蓝色挡板检测诊断"),
    ("tools/find_neutral.py", "parse_range", "扫描找电调中位"),
    ("tools/replay_video.py", "imwrite_unicode", "视频回放（帧喂相机+轨迹记录）"),
    ("tools/replay_to_track.py", "load_segments", "回放结果转赛道文件"),
    ("audio.py", "_prepare_media", "支持自己录的音频（m4a -> wav）"),
    ("keyboard_car.py", "MOTOR_FREQ", "键盘节点电调 200 Hz"),
    ("tools/check_pwm_conflict.py", "FIXED_ROLE", "引脚冲突预检"),
    ("sensor/imu.py", "FrameParser", "IMU/GPS 串口解析"),
    ("sensor/gps.py", "GpsHelper", "GPS 辅助（越界/停车区距离/起点侧）"),
    ("vision/thread.py", "_fill_gps", "GPS 接进感知快照"),
    ("tools/sim_hardware.py", "sim_race", "硬件与赛道仿真"),
    ("audio.py", "_synth", "语音预合成（比赛零延迟）"),
    ("vision/cone.py", "max_distance_m", "锥桶距离上限跟随 config"),
    ("tools/calibrate_distance.py", "fit_distance_points", "距离标定工具"),
    ("vision/undistort.py", "Undistorter", "去畸变"),
    ("control/pwm.py", "touch_motor", "PWM 通道隔离（测舵机不碰电调）"),
    ("control/pwm.py", "enable_output", "PWM 两路一起使能"),
    ("tools/check_element.py", "barrier", "元素检测工具（crosswalk/signal/cone/barrier）"),
    ("tools/check_element.py", "--relax", "横道放宽开关"),
    ("tools/calibrate_pwm.py", "touched_motor", "标定工具通道隔离"),
    ("tools/acceptance_check.py", "check_pwm_audio_conflict", "音频/PWM 冲突检测"),
    ("tools/extract_frames.py", "def main", "视频抽帧工具"),
    ("tools/follow_line.py", "roi-top", "纯巡线调参工具"),
    ("camera.py", "CAP_PROP_BUFFERSIZE", "相机线程"),
    ("audio.py", "_resolve_engine", "语音引擎自动回退"),
    ("config.py", "video_backend", "配置校验（视频后端）"),
]

OPTIONAL = {"vision/undistort.py", "tools/extract_frames.py"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="检查代码是否为最新版")
    ap.add_argument("--dir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help="项目根目录（默认本脚本上一级）")
    args = ap.parse_args(argv)

    root = os.path.abspath(args.dir)
    print(f"检查目录: {root}\n")

    missing_file = []
    stale = []
    ok = 0
    for rel, needle, desc in CHECKS:
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            if rel in OPTIONAL:
                print(f"  SKIP  {rel:32}  可选文件未安装（{desc}）")
            else:
                print(f"  FAIL  {rel:32}  文件不存在（{desc}）")
                missing_file.append(rel)
            continue
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except Exception as exc:
            print(f"  FAIL  {rel:32}  读不了: {exc}")
            missing_file.append(rel)
            continue
        if needle in text:
            print(f"  OK    {rel:32}  {desc}")
            ok += 1
        else:
            print(f"  STALE {rel:32}  是旧版，缺少 {needle!r}（{desc}）")
            stale.append(rel)

    print()
    if stale or missing_file:
        print(f"结果: {ok} 项通过，{len(stale)} 个文件是旧版，{len(set(missing_file))} 个文件缺失")
        if stale:
            print("需要重新同步: " + " ".join(sorted(set(stale))))
        if missing_file:
            print("缺失文件: " + " ".join(sorted(set(missing_file))))
        print("\n同步命令（在电脑上执行）:")
        print("  cd <本地项目目录>")
        print("  tar -czf - vision tools control audio.py camera.py config.py | ssh pi@pi \"cd ~/5G && tar -xzf -\"")
        return 1

    print(f"全部 {ok} 项通过，代码是最新的。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
