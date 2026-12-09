"""GPS 现场检查工具（2026-11-27）。

用法（车上）：
    cd /home/pi/5G
    sudo python3 tools/gps_check.py          # 默认读 10 秒
    sudo python3 tools/gps_check.py 30       # 读 30 秒（室外冷启动建议 60+）

它做的事：
  1. 打开 IMU/GPS 共用串口（默认 /dev/ttyUSB0 @9600），按 WitMotion 协议解析
  2. 统计 6 种帧的出现次数 —— 判断"模块有没有在输出"
  3. 打印 0x57（经纬度）/ 0x58（速度/航向/海拔）
  4. 给出三种结论：没收到 GPS 帧 / 收到但全 0（未定位）/ 已定位

为什么值得单独有一个工具：
  主程序日志里的 `GPS=无` 只说明"没定位"，看不出是**模块没输出**还是**没搜到星**，
  现场排查时这两条路的处理完全不同。
"""
from __future__ import annotations

import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/home/pi/5G")

try:
    import serial  # type: ignore
except Exception:
    print("没有 pyserial（sudo apt install python3-serial）")
    raise SystemExit(1)

from sensor.imu import FrameParser  # noqa: E402

PORT = os.environ.get("GPS_PORT", "/dev/ttyUSB0")
BAUD = int(os.environ.get("GPS_BAUD", "9600"))


def main() -> int:
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    print(f"打开 {PORT} @ {BAUD}，采集 {secs:.0f}s ...")
    try:
        ser = serial.Serial(PORT, BAUD, timeout=0.1)
    except Exception as e:
        print(f"串口打不开: {e}")
        return 1

    parser = FrameParser(gps_enable=True)
    cnt: Counter = Counter()
    raw = 0
    bad0 = parser.bad
    lon = lat = None
    spd = hdg = alt = None
    first_fix_at = None
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs:
        data = ser.read(256)
        if not data:
            continue
        raw += len(data)
        for flag, val in parser.feed(data):
            cnt[hex(flag)] += 1
            if flag == 0x57:
                lon, lat = val
                if first_fix_at is None and (abs(lon) > 1e-6 or abs(lat) > 1e-6):
                    first_fix_at = time.monotonic() - t0
            elif flag == 0x58:
                spd, hdg, alt = val
    ser.close()

    total = sum(cnt.values())
    print(f"\n=== 采样 {secs:.0f}s ===")
    print(f"字节 {raw}  有效帧 {total}  坏帧 {parser.bad - bad0}")
    print(f"帧类型: {dict(sorted(cnt.items()))}")
    print("  0x51 加速度 / 0x52 角速度 / 0x53 角度 / 0x57 经纬度 / 0x58 GPS状态")

    print("\n=== GPS 数据 ===")
    print(f"  经度 {lon}   纬度 {lat}")
    print(f"  速度 {spd} m/s   航向 {hdg}°   海拔 {alt} m")

    has57 = cnt.get("0x57", 0) > 0
    fixed = (lon is not None and lat is not None
             and (abs(float(lon)) > 1e-6 or abs(float(lat)) > 1e-6))
    print()
    if not has57:
        print("结论：**没收到 0x57 帧** —— 模块没在输出 GPS。检查 GPS 天线/模块配置。")
        return 2
    if not fixed:
        print("结论：**收到 GPS 帧但经纬度全 0 —— 未定位。**")
        print("  · 室内/遮挡处收不到星，属正常")
        print("  · 室外冷启动首次定位常需 30s~3min，天线尽量朝天、面朝开阔方向")
        print("  · 建议：sudo python3 tools/gps_check.py 60（室外）")
        return 3
    print(f"结论：**GPS 已定位**（第 {first_fix_at:.1f}s 出首帧定位）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
