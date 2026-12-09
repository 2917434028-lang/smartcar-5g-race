#!/usr/bin/env python3
"""操作端/台架用的遥控发包工具（替代手柄，方便单机联调）。

    python tools/teleop_send.py --cmd auto
    python tools/teleop_send.py --steer 118 --throttle 12500 --mode 1 --seconds 3
    python tools/teleop_send.py --cmd estop
    python tools/teleop_send.py --cmd reset

注意：mode 是驱动模式（0=coast 1=drive 2=brake），cmd 是模式切换（auto/reset/estop）。
AUTO 之后控制包会被车端丢弃，这是规则要求，不是 bug。
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="遥控发包工具")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--cmd", choices=["auto", "reset", "estop", ""], default="")
    ap.add_argument("--steer", type=float, default=111.0, help="舵角 86~130")
    ap.add_argument("--throttle", type=float, default=5600.0, help="电调 0~40000")
    ap.add_argument("--mode", type=int, default=2, choices=[0, 1, 2])
    ap.add_argument("--rate", type=float, default=20.0, help="发送频率 Hz")
    ap.add_argument("--seconds", type=float, default=1.0, help="持续时间；cmd 单发时为重复次数")
    args = ap.parse_args(argv)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    seq = 0

    if args.cmd:
        pkt = {"seq": seq, "t": time.time(), "cmd": args.cmd}
        repeats = max(1, int(args.seconds * 2))
        for _ in range(repeats):  # 连发几包，抵消 UDP 首包丢失
            sock.sendto(json.dumps(pkt).encode(), (args.host, args.port))
            seq += 1
            pkt["seq"] = seq
            time.sleep(0.05)
        print(f"已发送 cmd={args.cmd} x{repeats} -> {args.host}:{args.port}")
        return 0

    period = 1.0 / max(1.0, args.rate)
    deadline = time.monotonic() + max(0.05, args.seconds)
    sent = 0
    try:
        while time.monotonic() < deadline:
            pkt = {
                "seq": seq,
                "t": time.time(),
                "steer": round(args.steer, 2),
                "throttle": round(args.throttle),
                "mode": args.mode,
            }
            sock.sendto(json.dumps(pkt).encode(), (args.host, args.port))
            seq += 1
            sent += 1
            time.sleep(period)
    except KeyboardInterrupt:
        pass
    print(f"已发送 {sent} 包 -> {args.host}:{args.port}（steer={args.steer} throttle={args.throttle} mode={args.mode}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
