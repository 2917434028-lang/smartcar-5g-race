"""把本地修复同步到树莓派 ~/5G（先备份被覆盖的文件）。

用法：
    python tools/pi_push.py --dry     # 只打印计划
    python tools/pi_push.py           # 备份 + 上传
"""
from __future__ import annotations

import argparse
import os
import posixpath
import sys
from pathlib import Path

import paramiko

# 目标板信息全部由环境变量提供，仓库内不含任何 IP / 用户名 / 密码。
HOSTS = [h.strip() for h in os.environ.get("PI_HOST", "").split(",") if h.strip()]
USER = os.environ.get("PI_USER", "pi")
PWD = os.environ.get("PI_PASS", "")
REMOTE_ROOT = "/home/pi/5G"
LOCAL_ROOT = Path(__file__).resolve().parent.parent
STAMP = "20261114_2316"

FILES = [
    "main.py",                       # 2026-11-15 加：录像叠加层画 center_px 的 bug 在这里（漏推=改了白改）
    "common.py",
    # 2026-11-17 加：main.py 现在给 log_frame 传 bias/ctl_err/limit_px，
    # 车上还是旧签名会直接 TypeError 打挂主循环（漏推=改了必崩）
    "logger.py",
    "vision/barrier.py",            # 2026-11-17 补：挡板识别（之前不在清单里，改了推不上去）
    "vision/common.py",
    "vision/crosswalk.py",
    "vision/xwf_aux.py",            # 2026-11-23 双摄分工：XWF 辅线检测（人行道/挡板）
    "vision/thread.py",
    "audio.py",
    "camera.py",
    "watchdog.py",
    "mission/thread.py",
    "net/teleop_rx.py",
    "sensor/imu.py",
    "vision/pipeline.py",
    "vision/track.py",
    "vision/cone.py",
    "vision/signal.py",
    "vision/park_tape.py",
    "vision/lineguard.py",          # 新增：线级白度物理校验
    "vision/lane.py",
    "vision/lane_centroid.py",      # 2026-11-20 加：lane_algo=centroid 时真正干活的引擎
                                    # （漏在清单外 = 改了推不上去，车上跑的还是旧版）
    "control/pd.py",
    "control/pwm.py",                # 2026-11-15 加：舵机机械零偏 steer_trim_deg 在这里生效
    "control/loop.py",
    "control/trust.py",
    "mission/state_machine.py",
    "config.yaml",
    # 2026-11-19：手动驾驶接收端（手柄 X 键播报语音）。之前不在清单里，
    # 改了推不上去——和 logger.py 那次同样的坑。
    "pi_receiver.py",
    "tools/offline_drive_check.py",
    "tools/lane_frame_audit.py",     # 新增：逐帧审计
    "tools/closed_loop_fault_inject.py",  # offline_drive_check 依赖它
    # 2026-11-19：H65 云台被搬车碰歪后的角度校准（不带 --save-ref 只做体检）
    "tools/calib_h65_angle.py",
    "tools/lane_shot.py",
    "tools/barrier_shot.py",     # 2026-11-20：挡板/胶带现场抓帧体检（不带 PWM）
    "tools/barrier_pipe_probe.py",  # 2026-11-20：用真实 Pipeline 复现丢检路径
    "tools/check_lost_slow.py",      # 丢线降速端到端验证
    "tools/preflight.py",            # 2026-11-15 加：发车自检（不推=车上永远是旧检查规则）
    "tools/render_video.py",
    "tools/live_probe.py",           # 原地看 err/引擎/probe_y（不发 PWM）
    "tools/row_scan.py",             # 逐行白线真值扫描 + 流水线对拍（默认读 config 主相机）
    "tools/exp_probe.py",            # 曝光参数 A/B
    "现场预案.md",
    "现场测试预案_20261117.md",      # 2026-11-17 现场排查手册（症状→日志→处理）
    "tools/offline_replay.py",
    "tools/test_cone_park.py",
    "tools/cone_calibrate.py",  # 现场锥桶框高<->距离标定
    "tools/test_audio.py",     # 语音播报自检（不放车）
    "tools/cam_tune.py",       # 相机补光调参（曝光/增益）
    "tools/test_vision.py",    # 锥桶/停车区视觉检测测试       # 相机补光调参（曝光/增益）     # 语音播报自检（不放车）  # 现场锥桶框高<->距离标定     # 2026-11-17：锥桶+停车区专项测试入口
    # 2026-11-30 加：停车区尽头白牌探针（黄胶带在近处是盲区，改用它当距离尺）
    # 不在清单里 = 推不上去，车上永远是"文件不存在"
    "tools/qr_plate_probe.py",
    # 2026-11-30 加：直线急刹测试（顶部 6 个常量直接改）
    "tools/brake_test.py",
    "pytest.ini",
    "tests/conftest.py",
    "tests/test_offline_tracking.py",
    "tests/test_offline_mission.py",
    "tests/test_control_guard.py",  # 2026-11-17 加：横向限幅口径（恒偏不吃横移）
    "tests/test_post_signal_clamp.py",  # 2026-11-19：过灯起步 3s 后收紧到 15px
    "tests/test_closed_loop_trust.py",
]


def connect(host: str = "") -> paramiko.SSHClient:
    """按顺序试 HOSTS，返回第一个连通的连接。"""
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    last = None
    for h in ([host] if host else HOSTS):
        try:
            cli.connect(h, username=USER, password=PWD, timeout=8,
                        banner_timeout=10, auth_timeout=10,
                        look_for_keys=False, allow_agent=False)
            if h != HOSTS[0]:
                print(f"[NET] 主 IP 不通，已切到 {h}")
            return cli
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(f"[NET] {h} 连不上: {type(exc).__name__}")
    raise SystemExit(f"[ABORT] 所有 IP 都不通，最后错误：{last}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--host", default="", help="指定 IP，默认自动在 HOSTS 里挑")
    a = ap.parse_args()
    if not PWD:
        print("[ABORT] 请先设置 PI_PASS 环境变量（本仓库不保存密码）", file=sys.stderr)
        return 2
    if not HOSTS and not a.host:
        print("[ABORT] 请设置 PI_HOST 环境变量或指定 --host", file=sys.stderr)
        return 2

    missing = [f for f in FILES if not (LOCAL_ROOT / f).exists()]
    if missing:
        print("[ABORT] 本地缺文件:", ", ".join(missing))
        return 1

    for f in FILES:
        print(f"  {f:38s} {len((LOCAL_ROOT / f).read_bytes()):7d} B")
    if a.dry:
        print("[DRY] 未上传")
        return 0

    cli = connect(a.host)
    try:
        sftp = cli.open_sftp()
        # 1) 备份车上同名文件
        backup_cmd = "; ".join(
            f'[ -f "{REMOTE_ROOT}/{f}" ] && cp -a "{REMOTE_ROOT}/{f}" '
            f'"{REMOTE_ROOT}/{f}.bak.{STAMP}"' for f in FILES
        )
        _in, out, err = cli.exec_command(backup_cmd)
        out.channel.recv_exit_status()
        e = err.read().decode("utf-8", "replace").strip()
        if e:
            print("[bak stderr]", e[:400])

        # 2) 建目录 + 上传
        def _mkdirs(path: str) -> None:
            parts = path.strip("/").split("/")
            cur = ""
            for p in parts:
                cur += "/" + p
                try:
                    sftp.stat(cur)
                except IOError:
                    sftp.mkdir(cur)

        for f in FILES:
            remote = posixpath.join(REMOTE_ROOT, f)
            rdir = posixpath.dirname(remote)
            _mkdirs(rdir)
            sftp.put(str(LOCAL_ROOT / f), remote)
            print(f"  [PUT] {f}")
        sftp.close()
    finally:
        cli.close()
    print(f"[DONE] 已同步 {len(FILES)} 个文件，备份后缀 .bak.{STAMP}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
