"""极简 SSH 执行器（仅用于本地调试树莓派），用法：
    python tools/pi_ssh.py "命令"
    PI_HOST=192.168.1.50 PI_PASS=xxx python tools/pi_ssh.py "命令"
密码从环境变量 PI_PASS 或命令行 --pass 读取，代码中不保存任何凭据。
"""
from __future__ import annotations

import argparse
import os
import sys

import paramiko

# 目标板地址由环境变量提供；多个地址用逗号分隔，按顺序重试。
HOSTS = [h.strip() for h in os.environ.get("PI_HOST", "").split(",") if h.strip()]


def run(host: str, user: str, pwd: str, cmd: str, timeout: float = 60.0) -> tuple[int, str, str]:
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(host, port=22, username=user, password=pwd,
                timeout=10, banner_timeout=15, auth_timeout=15,
                look_for_keys=False, allow_agent=False)
    try:
        _in, out, err = cli.exec_command(cmd, timeout=timeout)
        o = out.read().decode("utf-8", "replace")
        e = err.read().decode("utf-8", "replace")
        rc = out.channel.recv_exit_status()
        return rc, o, e
    finally:
        cli.close()


def get(host: str, user: str, pwd: str, remote: str, local: str) -> None:
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(host, port=22, username=user, password=pwd,
                timeout=10, banner_timeout=15, auth_timeout=15,
                look_for_keys=False, allow_agent=False)
    try:
        with cli.open_sftp() as sftp:
            sftp.get(remote, local)
    finally:
        cli.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="echo hello; uname -a")
    ap.add_argument("--get", nargs=2, metavar=("REMOTE", "LOCAL"), help="下载远端文件")
    ap.add_argument("--host", default=os.environ.get("PI_HOST", ""), help="不填则按 PI_HOST 顺序自动挑")
    ap.add_argument("--user", default=os.environ.get("PI_USER", "pi"))
    ap.add_argument("--pass", dest="pwd", default=os.environ.get("PI_PASS", ""), help="默认读 PI_PASS")
    ap.add_argument("--timeout", type=float, default=60.0)
    a = ap.parse_args()

    hosts = [h.strip() for h in a.host.split(",") if h.strip()] if a.host else HOSTS
    if not hosts:
        print("[ABORT] 请指定 --host 或设置 PI_HOST 环境变量", file=sys.stderr)
        return 2
    last = None
    for host in hosts:
        try:
            if a.get:
                get(host, a.user, a.pwd, a.get[0], a.get[1])
                print(f"[OK] {host}: {a.get[0]} -> {a.get[1]}")
                return 0
            rc, o, e = run(host, a.user, a.pwd, a.cmd, a.timeout)
        except Exception as exc:  # noqa: BLE001
            last = exc
            if len(hosts) > 1:
                print(f"[NET] {host} 连不上: {type(exc).__name__}，试下一个", file=sys.stderr)
            continue
        if len(hosts) > 1 and host != hosts[0]:
            print(f"[NET] 已切到 {host}", file=sys.stderr)
        if o:
            sys.stdout.write(o)
        if e:
            sys.stderr.write(e)
        return rc
    print(f"[CONNECT-FAIL] {type(last).__name__}: {last}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
