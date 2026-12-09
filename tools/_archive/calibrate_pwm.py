#!/usr/bin/env python3
"""PWM 标定工具（安全修复版，杜绝测舵机时电调乱转）"""
from __future__ import annotations
import argparse, os, sys, time, yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from control.pwm import PwmActuator

def _load(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--servo", type=float)
    ap.add_argument("--center-us", type=float)
    ap.add_argument("--motor", type=float)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--neutral", action="store_true")
    ap.add_argument("--brake", action="store_true")
    ap.add_argument("--wheels-up", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    cfg = _load(args.config)
    act = PwmActuator(cfg, dry_run=args.dry_run or args.check)
    
    if args.center_us:
        act.center_us = float(args.center_us)
        print(f"临时中位: {act.center_us} us")

    print(f"舵机中位: {act.center_us}us, 灵敏度={act.us_per_deg}us/deg")
    
    if args.check: return 0
    if args.motor is not None and not args.wheels_up:
        print("拒绝执行：电机输出必须显式加 --wheels-up", file=sys.stderr)
        return 2

    try:
        if args.servo is not None:
            act.set_steer(args.servo)
            print(f"舵机 -> {act.deg_to_us(args.servo):.2f} us")
            time.sleep(0.5)

        if args.neutral:
            act.set_throttle(cfg["vehicle"]["neutral_pwm"])
            print(f"电调 -> 中位")
            time.sleep(max(1.0, args.seconds))

        if args.motor is not None:
            us = args.motor * 0.125
            print(f"电调 -> {args.motor:.0f}（{us:.0f}us，{args.seconds:.1f}s）")
            act.set_throttle(args.motor)
            time.sleep(max(0.1, args.seconds))
            act.brake()
            print("已刹车")

        if args.brake:
            act.brake()
            print("电调 -> 刹车值")
            
    except KeyboardInterrupt:
        print("\n中断")
    finally:
        # 【核心修复】只有你测了电机或刹车，才去动电机通道！测舵机时绝对不碰！
        if any([args.motor is not None, args.neutral, args.brake]):
            act.brake()
        act.close()
    return 0

if __name__ == "__main__":
    sys.exit(main())
