#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 只补 config.yaml：缺则加 signal_green_launch / signal_green_confirm_sec，confirm 统一 0.45（幂等）
import os, re, sys, shutil, time
CFG = os.path.expanduser("~/5G/config.yaml")
src = open(CFG, encoding="utf-8").read()
out = src

m1 = re.search(r"^(?:[ \t]*)signal_green_confirm_sec:[ \t]*([0-9.]+)", out, re.M)
old = m1.group(1) if m1 else "-"
if m1 and old != "0.45":
    out = out[:m1.start(1)] + "0.45" + out[m1.end(1):]

add = []
if "signal_green_confirm_sec" not in out:
    add.append("signal_green_confirm_sec: 0.45")
if "signal_green_launch" not in out:
    add.append("signal_green_launch: true  # 绿灯确认后直接起步（phase4+巡航速度）；false=旧的先蠕行 2s")
if add:
    m = re.search(r"^([ \t]*)signal_green_confirm_sec:[^\n]*\n", out, re.M)
    if m:
        ind, pos = m.group(1), m.end()
    else:
        m = re.search(r"^mission:[ \t]*\n", out, re.M)
        if not m:
            sys.exit("[中止] config.yaml 里既没有 mission: 也没有 signal_green_confirm_sec")
        ind, pos = "  ", m.end()
    out = out[:pos] + "".join(ind + l + "\n" for l in add) + out[pos:]
if out == src:
    print("config.yaml 无需改动（已是目标状态）")
else:
    shutil.copy2(CFG, CFG + ".bak.gl." + time.strftime("%Y%m%d_%H%M%S"))
    open(CFG, "w", encoding="utf-8", newline="\n").write(out)
    print("CFG_OK  signal_green_confirm_sec: %s -> 0.45" % old)

try:
    import yaml
    yaml.safe_load(open(CFG, encoding="utf-8"))
    print("YAML_OK")
except ImportError:
    print("YAML_SKIP(无 pyyaml)")
except Exception as e:
    print("[失败] YAML 解析错误: %r" % e); sys.exit(1)

for l in open(CFG, encoding="utf-8"):
    if "signal_green_launch" in l or "signal_green_confirm_sec" in l:
        print("  " + l.split("#")[0].strip())
