"""让测试直接从 baremetal/ 根导入模块。"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ---------------------------------------------------------------------------
# 2026-11-14：隔离 2026-10-27 旧架构的验收用例。
#
# 这些文件写于旧状态机/旧执行器时代，引用了已经删除或不复存在的接口：
#   - MjpegSplitter（camera.py 已无此类）
#   - State.LANE_CHANGE_WATCH / SIGNAL_CREEP / _park_target / _cone_passed
#   - ControlThread 旧构造签名（缺 imu_slot）
#   - PwmActuator 旧中位换算、限速前的行为
#   - 旧距离表节点（现在用 vision.distance 的解析标定）
# 全量 pytest 时它们会在 import / 断言阶段炸掉，掩盖真正有用的结果。
# 新的无硬件回归在 test_offline_tracking.py / test_offline_mission.py，
# 或直接在车上跑 `python3 tools/offline_drive_check.py`。
# 要恢复旧用例：先按现在的接口移植，再从下面列表里删掉对应文件名。
# ---------------------------------------------------------------------------
collect_ignore = [
    "test_camera_rpi.py",
    "test_control_loop.py",
    "test_pwm.py",
    "test_race_simulation.py",
    "test_replay_and_debug.py",
    "test_state_machine.py",
    "test_threads.py",
    "test_vision_samples.py",
]
