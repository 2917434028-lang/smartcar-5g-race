#!/usr/bin/env python3
"""舵机方向 / 行程 / PWM 回读核对（车不动，电机全程刹车）。

为什么重写（2026-11-15 11:55）：
  旧版只打 118° -> 104° -> 111°，也就是 **±7°**。按 servo_us_per_deg=11.1、
  转向连杆大约 2:1 减速算，轮角只有 5~7°，轮缘位移不到 3mm —— 肉眼看起来
  就是"几乎没动"。所以"没动"不能说明舵机坏了，只能说明**这个测试的幅度
  太小**，看不出方向。

这一版做三件事：
  1) **大幅摆动**：130°（左）-> 111°（中）-> 92°（右），幅度 ±19~25°，
     轮缘位移 2~3cm，站在车头一眼能看出来；
  2) **回读硬件**：每次写完都读 /sys/class/pwm/.../duty_cycle，确认板子
     真的收到了新占空比（不是写失败还静默）；
  3) **重复两轮**：第一轮看方向，第二轮确认可重复。

用法（车上，车放地上，油门别碰）：
    python3 tools/servo_dir_check.py
看前轮，然后回答：130° 时前轮往左还是往右？
"""
from __future__ import annotations

import os
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from control.pwm import PwmActuator  # noqa: E402


def read_duty(act: "PwmActuator") -> str:
    """回读硬件占空比（ns）。写失败会在这里暴露成 '读失败'。"""
    p = os.path.join(act.servo._path, "duty_cycle")
    try:
        with open(p, "r", encoding="ascii") as f:
            return f.read().strip()
    except Exception as exc:  # noqa: BLE001
        return f"读失败({exc})"


def hold(act: "PwmActuator", deg: float, label: str, sec: float) -> None:
    us = act.deg_to_us(deg)
    act.apply(deg, act.brake_pwm, 2)          # mode=2 刹车，车不会动
    time.sleep(0.15)                          # 等 PWM 生效
    duty = read_duty(act)
    print(f"\n  ▶ {label}：命令 {deg:5.1f}°  脉宽 {us:6.1f}us  "
          f"硬件 duty_cycle={duty} ns", flush=True)
    time.sleep(sec)


def main() -> int:
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
    trim = float(cfg["control"].get("steer_trim_deg", 0.0) or 0.0)
    cdeg = float(cfg["control"]["center_deg"])
    act = PwmActuator(cfg)

    print("=" * 62)
    print(f"trim = {trim:+.1f}°   center_deg = {cdeg:.0f}°   "
          f"us_per_deg = {act.us_per_deg}")
    print(f"PWM 路径 = {act.servo._path}   period = {act.servo.period_ns} ns")
    print("行程：脉宽应随角度线性变化；duty_cycle 不变 = 写没进去")
    print("=" * 62)

    sweep = "--sweep" in sys.argv
    if sweep:
        # 连续慢扫：111 -> 130 -> 92 -> 111，每秒一步，来回 3 遍。
        # 目的：人不用"掐着点看"，什么时候抬头都能看到前轮在动。
        print("\n连续慢扫模式：111 -> 130 -> 92 -> 111，每秒一步，共 3 遍")
        for rnd in range(3):
            print(f"  第 {rnd+1} 遍", flush=True)
            for deg in list(range(111, 131, 4)) + list(range(130, 89, -4)) + list(range(92, 112, 4)):
                act.apply(float(deg), act.brake_pwm, 2)
                print(f"    {deg:3d}°  脉宽 {act.deg_to_us(deg):6.1f}us", flush=True)
                time.sleep(1.0)
        act.apply(cdeg, act.brake_pwm, 2)
        print("\n已回中位，退出。")
        act.close()
        return 0

    # 幅度必须大：±7° 在轮上只有 3mm，看不出方向
    for rnd in (1, 2):
        print(f"\n--- 第 {rnd} 轮 ---")
        hold(act, 111.0, "中位", 1.0)
        hold(act, 130.0, "左打死（按约定 >111 应往左）", 2.5)
        hold(act, 111.0, "回中", 1.0)
        hold(act, 92.0, "右打死（按约定 <111 应往右）", 2.5)
        hold(act, 111.0, "回中", 1.0)

    act.apply(cdeg, act.brake_pwm, 2)
    print("\n已回中位，退出。")
    act.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
