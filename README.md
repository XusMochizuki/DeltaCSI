# DeltaCSI

用 ESP32-C6 记录 Wi-Fi 信道状态信息（CSI），再用同一套 Python 工具检查丢包、对齐接收端、分析相位和验证室内定位模型。这里汇集了 **Xcsi 的收发固件、DeltaAX 的采集与标注工具、Analyzer 的训练框架**。

如果你刚加入课题组，建议先亲手回答三个问题。一个丢包会影响哪些训练窗？同一包的相位差稳定，能否推出位置更准？人站着不动时，定位器应不应该给出坐标？

[无板实验](docs/first-lab.md) · [硬件与采集](docs/hardware.md) · [格式与切窗](docs/pipeline.md) · [训练与对照](research/ablation/README.md) · [实验结论](docs/findings.md) · [下一轮采集](docs/protocol.md)

## 第一次运行

安装 [Git](https://git-scm.com/) 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。项目固定 Python 3.12，第一次同步需要联网或已有依赖缓存。以下命令可在 PowerShell 或 Bash 逐行运行，不会打开串口。

```sh
git clone https://github.com/XusMochizuki/DeltaCSI.git
cd DeltaCSI
uv sync --frozen
uv run --frozen python examples/offline.py runs/demo
uv run --frozen deltacsi inspect runs/demo
uv run --frozen deltacsi unpack runs/demo --interp linear --out runs/demo/npy
uv run --frozen deltacsi windows runs/demo/npy --activity 1 --out datasets/demo
uv run --frozen --extra plot python tools/csi_plot.py runs/demo/npy --sc 20 --out runs/demo/overview.png
```

检查 `runs/demo/npy/info.json` 里的 `all_received` 是否为 **394**。训练张量应为 **[3, 3, 64, 484]**，依次是窗口数、接收端数、每窗包数和 242 个复数的交错字节。示例和主流程拒绝覆盖目标目录，重跑时给输入和输出换一个名字。

<details>
<summary>查看这组模拟信号的预期图形</summary>

![三路合成信号的幅度、缺包、频谱和接收端间相位差](docs/demo.png)

图中竖线标出了六次缺包。补出的曲线连续，实收标志仍保留缺口。原始 I/Q 和硬件指标均由程序生成。

</details>

## 按手上的设备选入口

| 你手里有什么 | 建议的第一步 | 可检查的结果 |
|---|---|---|
| 只有电脑 | [运行合成样本](docs/first-lab.md) | 从二进制记录一路追到训练窗 |
| 一发一收 ESP32-C6 | [编译固件，录制一段静态数据](docs/hardware.md) | CRC、包序号和单路幅值 |
| 一发三收或共晶振板 | [确认天线顺序并测同包相位差](docs/hardware.md) | 三路共同实收率、重启前后变化 |
| 旧版二进制文件 | [核对七种磁盘布局](docs/pipeline.md) | 序号对齐、有效位和标签一致性 |
| 一批有标签的定位数据 | [按采集批次留出验证](research/ablation/README.md) | 幅值与相位、直接定位与双头的成对结果 |
| 想继续做硬件研究 | [复核原实验](docs/findings.md) 和 [重新采集](docs/protocol.md) | 区分同段拟合、跨批次表现和硬件贡献 |

## 先读懂标签

早期网络以 `activity > 0` 判定有目标。历史 3 × 4 点阵实验按有人静止、小动态、大动态解释，第 0 类也有位置。**请先确认你的 0 表示什么。** 如果只是静止，使用 [有人条件下的定位实验](research/ablation/holdout.py)，避免静止窗在定位损失中消失。真正的空场需要单独采集和标注。

旧数据里，同包相位差在短时间内很集中。轻量 CNN 在同一段录制后部的定位误差有所降低，留出整个位置后则升高。[完整对照与适用范围](docs/findings.md) 说明了为什么目前还不能据此宣称共晶振硬件优于独立板卡。

## 代码地图

| 层次 | 入口 |
|---|---|
| 板端 | [发射](firmware/csi_send) · [接收](firmware/csi_recv) · [线帧定义](firmware/csi_recv/main/csi_frame.h) |
| 采集 | [命令行](deltacsi/cli.py) · [Xcsi 本机网页](tools/csi_web.py) · [DeltaAX 旧版桌面](deltacsi/desktop/monitor.py) |
| 数据 | [协议](deltacsi/recordings.py) · [对齐](deltacsi/align.py) · [切窗](deltacsi/windows.py) |
| 学习 | [历史模型](deltacsi/learning) · [对照实验](research/ablation) · [实验计划](research/ablation/protocol.py) |
| 射频 | [PLL 与 IQ 复测](research/repro/README.md) · [历史相位记录](docs/phase.md) · [IQ 研究](research/README_RESEARCH.md) |
| 维护 | [整合说明与排错](docs/migration.md) · [代码来源与使用范围](docs/sources.md) |

## 测试与数据边界

```sh
uv run --frozen python -m pytest -q
uv run --frozen --all-extras python -m pytest -q tests research/tests
uv run --frozen ruff check deltacsi examples tests research/ablation
```

基础安装只需 NumPy、pySerial 和开发工具。第一条会跳过依赖可选包的测试。第二条含 PyTorch、桌面和研究依赖，下载量较大。收发两端编译环境为 ESP-IDF 6.0.1，实际射频表现须在自己的台架上复测。

仓库提供源码、合成示例和汇总指标。实验原始录制、人员信息、设备表和训练权重留在本地。固件沿用 [Apache-2.0](firmware/LICENSE)，其他文件的使用范围见 [来源说明](docs/sources.md)。
