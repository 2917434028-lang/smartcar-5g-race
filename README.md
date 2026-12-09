# smartcar-5g-race · 5G 远程驾驶无人车（完全视觉版）

面向大学生 5G 自动驾驶赛项二（室外 60m 直道）的树莓派无人车代码。本仓库是**完全视觉版**：不写死锥桶绕行方向、不屏蔽人行道/红绿灯视觉、不强制停车侧，所有赛项元素都靠双目视觉识别与状态机决策完成。

> **本项目为全国大学生 5G 自动驾驶竞赛全国二等奖作品开源代码**，原样公开，供学习交流。

## 能做什么

- **巡线**：H65 主摄，四种巡线引擎（CENTROID / 行扫描 / PRED / 单线），丢线保护与航向保护
- **人行道**：XWF 辅摄视觉检测 + 定时兜底，停车 10s 并播报
- **红绿灯**：XWF 视觉判灯 + 兜底停车，等待裁判指定时长后放行
- **锥桶**：视觉判侧 + 简单序列绕行（先左后右），两锥间距 3m
- **自动泊车**：挡板距离闭环 + 时间预算兜底，横移进格后四轮入位

## 硬件

| 部件 | 型号 / 参数 |
|---|---|
| 主控 | 树莓派 4B |
| 底盘 | 舵机转向 + 电调调速（**非四轮差速**） |
| 主摄 | H65 USB CAMERA，巡线 + 黄色停车胶带 |
| 辅摄 | XWF 1080P，人行道 / 锥桶 / 挡板 / 红绿灯 |
| IMU | `/dev/ttyUSB0` @ 9600 |
| 音频 | 板载 3.5mm 有源音箱，播报音频在 `sensor/` |

> **两摄分工容易搞混**：黄色胶带走 **H65**，不是 XWF。

## 快速开始

```bash
# 1. 安装依赖（Python 3.8+）
pip3 install -r requirements.txt

# 2. 不接硬件也能跑的自检：应为 25 PASS / 0 FAIL
python3 tools/offline_drive_check.py -v

# 3. 配置校验
python3 main.py --check

# 4. 发车（不加 --p1/--p2，让视觉自己判侧）
python3 main.py

# 单项测试
python3 main.py --phase 4     # 从锥桶段起跑
python3 main.py --phase 5     # 从泊车段起跑
python3 main.py --s 5         # 指定红灯等待 5s

# 5. 单元测试
python3 -m pytest tests/ -q
```

部署到车机时把 `5G/` 目录内容放到 `/home/pi/5G/` 即可。相机输出固定 320×240，不要改。

## 目录结构

```
├── main.py                 线程装配 / 启动参数 / 录像
├── config.yaml             全部可调参数（1300+ 行带注释）
├── config.py / common.py   配置加载 / 共享数据结构
├── logger.py / watchdog.py 日志 / 心跳超时强制刹车
├── audio.py / camera.py    播报 / 相机采集
├── vision/                 双摄感知：巡线、锥桶、人行道、挡板、红绿灯、胶带
├── mission/                状态机与泊车全流程（state_machine.py 最重要）
├── control/                PD、丢线保护、PWM 输出
├── net/                    UDP 遥控
├── sensor/                 IMU / GPS / 播报音频
├── tools/                  自检、标定、录像回放、SSH 部署
│   └── _archive/           历史一次性调试脚本（不参与测试）
└── tests/                  pytest 用例
```

## 数据流

```
H65 → 巡线引擎 → err_px ─┐
                         ├→ PD + 丢线保护 → 舵机/电调
XWF → 锥桶/人行道/挡板/灯 ┘
        ↓
   mission/state_machine.py → 状态切换 → 速度/偏置/停车决策
```

## 现场必看

1. [`docs/01_完整使用说明.md`](docs/01_完整使用说明.md)：硬件、代码地图、参数表、标定流程、故障排查、部署纪律
2. [`docs/02_比赛当天速查.md`](docs/02_比赛当天速查.md)：一页打印版，赛道距离账与症状处置
3. [`docs/03_完全视觉版说明.md`](docs/03_完全视觉版说明.md)：本版参数配置、已知风险

上车前三件事：`offline_drive_check.py -v` → `main.py --check` → 备份车机代码。

## 已知限制（别重复踩坑）

- **黄色胶带白天误检严重**：操场草坪黄绿边、白色分道线、画面底部截断边缘都会被当成胶带；`cy`、`S`、长宽比、面积等判据都试过，与真胶带样本重叠，无效。新场地先跑录像验证，检不到就别指望胶带兜底。
- **视觉判侧受车偏影响**：车偏左时锥桶/挡板在画面里的位置会误导判侧，判侧前应先把车身摆正。
- **红绿灯灯箱偏高**：车到约 1.8m 时会被画面上边缘切掉，`signal_stop_w: 0.12` 是折中值，漏检时靠 `signal_force_stop_sec` 兜底。
- **挡板距离标定**：车在 1.5m 处用 `tools/barrier_gate_probe.py --frames 15 --save /tmp`，应报 1.5±0.1m；偏差大改 `vision/barrier.py` 的 `_K_DIST`。

## 凭据与隐私

仓库内**不含任何密码、Tailscale 地址或实验室局域网 IP**。部署工具通过环境变量读取：

```bash
export PI_HOST=192.168.1.50       # 多个地址用逗号分隔，按顺序重试
export PI_USER=pi
export PI_PASS='your-password'
python3 tools/pi_ssh.py "uname -a"
```

`tools/_archive/` 是历史脚本归档，仅作过程记录，不保证在当前代码上可直接运行。

## 许可证

**未指定开源许可证，保留所有权利。** 仓库公开仅用于学习交流；未经作者书面许可，不得复制、修改或用于商业用途。若需要授权请联系仓库所有者。
