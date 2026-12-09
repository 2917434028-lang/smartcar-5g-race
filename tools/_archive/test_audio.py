#!/usr/bin/env python3
"""语音播报自检：不放车、不开相机，直接播一遍录音。听到声音才算过。

用法（车上）：
    python3 tools/test_audio.py            # 播一次
    python3 tools/test_audio.py -n 2       # 播两次

为什么要这个工具：
    2026-11-17 发现 ffplay 7.1.5 已经不认 `-audio_dev` 参数（报 Option not found，
    返回码 1），所以"播放录音"其实一直失败，但日志照样打 🔊 —— 只看日志会以为播了。
    现在改成 aplay + 预转 wav，并且**检查返回码**，播放失败会打 ERROR。
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import yaml  # noqa: E402

from audio import AudioPlayer  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(add_help=True, description="语音播报自检")
    ap.add_argument("-n", "--times", type=int, default=1, help="播放次数")
    ap.add_argument("-c", "--config", default=os.path.join(ROOT, "config.yaml"))
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(message)s")
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))

    a = AudioPlayer(cfg)
    a._resolve_playback()
    print(f"可用: {a._available} | wav: {a._wav or '-'} | 录音: {a.file}")
    if not a._available:
        print("不可用：aplay/ffmpeg/录音文件至少缺一个；看上面的 WARNING。")
        return 2

    for i in range(max(1, args.times)):
        print(f"--- 第 {i + 1} 次播放 ---")
        a._play_record()

    print("播放结束。听到声音 = 正常；没听到就查：")
    print("  1) 喇叭/功放有没有通电、插在哪个口")
    print("  2) aplay -l 看 card 1 是否在（USB Audio）")
    print("  3) 直接试：aplay -D plughw:1,0 " + (a._wav or "/home/pi/5G/sensor/ypin.wav"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
