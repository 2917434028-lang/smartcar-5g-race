#!/usr/bin/env python3
"""锥桶 + 停车区 专项测试入口（跳过人行道、红绿灯）。

用法（车上和本地一样）：
    python3 tools/test_cone_park.py              # 只测锥桶 + 停车区
    python3 tools/test_cone_park.py --dry-run    # 不写 PWM，只跑逻辑
    python3 tools/test_cone_park.py --phase 5    # 只测停车区（跳过锥桶）

原理：main.py --phase 4 把状态机的起始阶段设成 4（锥桶段）。
阶段白名单会顺带把 crosswalk / signal_* 一起过滤掉，所以：
    发车（蓝色挡板）-> 巡线 -> 锥桶 2 个 -> 停车区 -> PARKED
人行道和红绿灯既不会识别、也不会停车。

⚠ 仍然要放蓝色挡板发车（WAIT_BARRIER_SEEN -> GONE），这是防误触发的发车握手，
   和"跳过红绿灯"是两件事。
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "-h" in argv or "--help" in argv:
        print(__doc__)
        return 0

    # 没显式给 --phase 就默认 4（锥桶 + 停车区）
    if "--phase" not in argv:
        argv = ["--phase", "4"] + argv

    phase = argv[argv.index("--phase") + 1]
    if phase == "4":
        print("=" * 66)
        print(" 专项测试：锥桶 + 停车区（跳过人行道 / 红绿灯）")
        print(" 流程：挡板发车 -> 巡线 -> 2 个锥桶 -> 停车区 -> PARKED")
        print(" 看日志：grep -a '锥桶\\|泊车\\|【' logs/run.log | tail -n 40")
        print("=" * 66)
    elif phase == "5":
        print("=" * 66)
        print(" 专项测试：只测停车区（跳过锥桶 / 人行道 / 红绿灯）")
        print("=" * 66)

    import main as app_main  # noqa: PLC0415  （延迟导入，保证 --help 不加载相机）
    return app_main.main(argv)


if __name__ == "__main__":
    sys.exit(main())
