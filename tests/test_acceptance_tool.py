"""赛前自检工具的纯逻辑部分（不依赖真实硬件）。"""

from __future__ import annotations

import importlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _tool():
    return importlib.import_module("tools.acceptance_check")


def test_config_check_passes_on_shipped_config():
    tool = _tool()
    tool._rows.clear()
    cfg = tool.check_config()
    assert cfg, "仓库自带 config.yaml 应通过校验"
    assert any(level == "PASS" and "配置" in name for level, name, _ in tool._rows)


def test_cjk_padding():
    tool = _tool()
    assert tool._width("相机") == 4
    assert tool._width(tool._pad("相机", 10)) == 10
    assert tool._width(tool._pad("camera", 10)) == 10
