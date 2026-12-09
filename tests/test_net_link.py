"""遥控链路测试：包解析、模式锁、序号丢包统计、急停。"""

from __future__ import annotations

import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import MODE_AUTO, MODE_REMOTE, Cmd, Heartbeat, LatestSlot, ModeManager  # noqa: E402
from net.teleop_rx import TeleopLink  # noqa: E402
from net.video_tx import VideoSender  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))


def make_link():
    slot = LatestSlot()
    modes = ModeManager()
    hb = Heartbeat()
    link = TeleopLink(CFG, slot, modes, hb)
    return link, slot, modes


def send(link, pkt):
    link._handle_packet(json.dumps(pkt).encode())


def test_control_packet_applied_in_remote():
    link, slot, modes = make_link()
    modes.request_reset()
    send(link, {"seq": 1, "t": 0, "steer": 120.0, "throttle": 12800, "mode": 1})
    cmd, _, _ = slot.get()
    assert isinstance(cmd, Cmd)
    assert cmd.steering_deg == 120.0
    assert cmd.throttle_pwm == 12800
    assert cmd.mode == 1


def test_out_of_range_values_clamped():
    link, slot, modes = make_link()
    send(link, {"seq": 1, "steer": 300, "throttle": 999999, "mode": 9})
    cmd, _, _ = slot.get()
    assert cmd.steering_deg == 130.0
    assert cmd.throttle_pwm == 40000.0
    assert cmd.mode == 2  # 非法 mode 回落刹车


def test_auto_drops_control_packets():
    link, slot, modes = make_link()
    send(link, {"seq": 1, "cmd": "auto"})
    assert modes.mode == MODE_AUTO
    assert slot.get()[0].mode == 2  # 切 AUTO 时先刹车

    slot.publish(Cmd(mode=1, steering_deg=111.0, throttle_pwm=13000))  # 放一个哨兵
    before = slot.get()[2]
    send(link, {"seq": 2, "steer": 125.0, "throttle": 13200, "mode": 1})
    after, _, seq = slot.get()
    assert seq == before, "AUTO 后不得覆盖遥控指令"
    assert after.mode == 1
    assert link.dropped_auto == 1


def test_estop_and_reset():
    link, slot, modes = make_link()
    send(link, {"seq": 1, "cmd": "auto"})
    send(link, {"seq": 2, "cmd": "estop"})
    assert modes.mode == "ESTOP"
    assert slot.get()[0].mode == 2

    send(link, {"seq": 3, "cmd": "reset"})
    assert modes.mode == MODE_REMOTE


def test_sequence_gap_counted():
    link, slot, modes = make_link()
    send(link, {"seq": 1, "steer": 111, "throttle": 12000, "mode": 1})
    send(link, {"seq": 5, "steer": 111, "throttle": 12000, "mode": 1})
    assert link.lost == 3


def test_bad_packets_ignored():
    link, slot, modes = make_link()
    link._handle_packet(b"not json")
    link._handle_packet(b"[1,2,3]")
    link._handle_packet(json.dumps({"steer": "abc"}).encode())
    assert slot.get()[0] is None


def test_video_pipeline_command_contains_key_elements():
    from common import LatestSlot as Slot

    sender = VideoSender(CFG, Slot(), Heartbeat())
    cmd = sender._build_cmd("mpph264enc bps=3000000 gop=30")
    joined = " ".join(cmd)
    assert cmd[0] == "gst-launch-1.0"
    assert "rawvideoparse" in joined
    assert f"width={sender.width}" in joined and f"height={sender.height}" in joined
    assert "rtph264pay" in joined
    assert f"udpsink host={sender.host}" in joined
