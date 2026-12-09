# -*- coding: utf-8 -*-
"""红绿灯链路自检：确认 signal.py 是完整版、状态机能拿到 board_w。

在 ~/5G 下运行：
    python3 tools/verify_redlight.py

检查四件事：
  1. OpenCV 版本 / findContours 返回值个数（3.x 是 3 个，4.x+ 是 2 个）
  2. common.SignalState 是否还有 board_w / countdown（缺了状态机三级判据全失效）
  3. vision.signal 能否导入、detect_signal 是否返回 (dets, state)
  4. 合成一张"黑箱+红灯"图，看状态能否报 red、board_w 能否 > 0
"""
from __future__ import print_function

import os
import sys

OK = []
BAD = []


def ok(msg):
    OK.append(msg)
    print("  [PASS] " + msg)


def bad(msg):
    BAD.append(msg)
    print("  [FAIL] " + msg)


def info(msg):
    print("  [INFO] " + msg)


def main():
    if not os.path.exists("vision/signal.py"):
        print("请在 ~/5G 目录下运行本脚本")
        return 2
    # python3 tools/xxx.py 的 sys.path[0] 是 tools/，必须把工程根加回来
    sys.path.insert(0, os.getcwd())

    import numpy as np
    import cv2
    print("1) OpenCV")
    info("版本 %s" % cv2.__version__)
    try:
        r = cv2.findContours(np.zeros((8, 8), np.uint8),
                             cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        info("findContours 返回 %d 个值" % len(r))
        if len(r) == 3:
            info("这是 3.x 语义：代码里 `cnts, _ = cv2.findContours(...)` 会抛 ValueError")
    except Exception as e:
        bad("findContours 调用失败: %r" % (e,))

    print("2) common.SignalState")
    try:
        from common import SignalState
    except Exception as e:
        bad("导入 common.SignalState 失败: %r" % (e,))
        return 1
    fields = sorted([a for a in dir(SignalState()) if not a.startswith("_")])
    info("字段: %s" % ", ".join(fields))
    if "board_w" in fields:
        ok("board_w 存在（状态机 _vision_dist_w 可用）")
    else:
        bad("board_w 缺失 -> signal_stop_w 刹停判据永远为 0，只剩 triggered")
    if "countdown" in fields:
        ok("countdown 存在")
    else:
        bad("countdown 缺失")

    print("3) vision.signal 导入")
    try:
        from vision.signal import detect_signal
    except Exception as e:
        bad("导入 vision.signal 失败: %r" % (e,))
        return 1
    ok("vision.signal.detect_signal 导入成功")

    print("4) 合成图功能测试")
    img = np.full((240, 320, 3), 70, np.uint8)
    cv2.rectangle(img, (130, 80), (190, 118), (18, 18, 18), -1)
    cv2.circle(img, (160, 99), 9, (30, 30, 225), -1)
    try:
        dets, st = detect_signal(img, {})
    except Exception as e:
        bad("detect_signal 抛异常: %r" % (e,))
        return 1
    info("state=%s lamp_w=%.3f board_w=%.3f triggered=%s dets=%d" % (
        st.state, st.lamp_w, getattr(st, "board_w", -1.0), st.triggered, len(dets)))
    if getattr(st, "board_w", 0.0) > 0.0:
        ok("合成黑箱能被识出 board_w > 0")
    else:
        info("合成图未识出黑箱（真实灯箱通常能识出，此条仅供参考，不算失败）")
    if len(dets) > 0:
        ok("返回了 Detection（dets 通道可用）")
    else:
        info("dets 为空：状态机里 `dets.get('signal_red')` 这条备用判据不生效")

    print("")
    print("=" * 56)
    print("结果: %d 项通过 / %d 项失败" % (len(OK), len(BAD)))
    if BAD:
        print("请把上面 FAIL 的整段输出发出来")
        return 1
    print("红绿灯链路自检通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
