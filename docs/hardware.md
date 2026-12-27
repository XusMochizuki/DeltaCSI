# 从一对 ESP32-C6 到三路采集

先用一发一收跑通帧和序号，再增加两路。三路共晶振板用来研究接收端之间的相位关系，单路回放、丢包和幅度分析均可独立完成。

## 1　连接和识别

```text
                              ┌─ RX A  ─ USB ─┐
TX ESP32-C6 ── HE20 广播 ─────┼─ RX B  ─ USB ─┼─ 电脑，三个独立串口
                              └─ RX C  ─ USB ─┘
TX 另接 USB 供电和控制。使用各芯片原生 USB-Serial-JTAG。
```

- 发射固件默认在信道 1 使用 HE20，目标发包率为 100 Hz。接收端按约定的源地址过滤。固件里的 `1a:00:00:00:00:00` 是实验协议使用的地址，登记设备时应读取各自的 USB 序列号。
- 原三路接收板使用同一晶振和外置 FPC 天线。从 PCB 一侧看为 **B 左、A 中、C 右**，相邻间距 61 mm。处理时将输入固定为 A、B、C。两种顺序不同，请拍照或画图记下观察方向。
- 列出串口时逐块插拔确认身份。若只看见外置 USB 转 UART，检查是否接到了原生 USB 口。项目未附定制板原理图、PCB 和晶振分配电路，普通开发板可以验证收发与处理流程，共参考时钟的表现需要相应硬件才能测量。

```sh
uv run --frozen python research/repro/setup_bench.py
```

不带参数时，这个命令只列设备。`--check` 会重启设备并触发重锁，等确认身份后再用。记录 USB 序列号、板位、端口和天线编号。端口重枚举后重新核对。

## 2　编译与烧录

在已激活的 [ESP-IDF 环境](https://docs.espressif.com/projects/esp-idf/en/stable/esp32c6/get-started/) 中运行。当前收发端用 6.0.1 完成编译，原台架使用 6.0.2。接收端所需的增益组件由组件管理器解析，首次构建可能需要联网。请在新工作树中首次设置芯片目标，已有自定义配置时先保留自己的配置文件。

```sh
idf.py -C firmware/csi_send set-target esp32c6
idf.py -C firmware/csi_send build
idf.py -C firmware/csi_recv set-target esp32c6
idf.py -C firmware/csi_recv build
```

烧录会改写目标板固件。以下端口为示例，请替换后再执行。给每块接收板重复第二条，烧录时先关闭占用端口的监视器。

```sh
idf.py -C firmware/csi_send -p COM6 flash
idf.py -C firmware/csi_recv -p COM3 flash
```

收发端当前使用未加密的实验广播。开始前核对两端的 `CONFIG_WIFI_COUNTRY_CODE`（示例为 US）、信道与本地允许的实验条件。保持默认信道即可完成入门。历史 PLL 测试会调用非公开的 PHY 接口、改频或重启板卡，须先核实实验场地、射频条件和固件兼容性。

## 3　先录十秒

单接收端可先只保留第一项 `--port`。下面用三路演示，位置键 537 代表点 (1,1)，活动 0 表示已确认有人静止。让参与者先到位，整段保持同一状态。主机按给出的顺序写入 `rx1.bin`、`rx2.bin`、`rx3.bin`。

```sh
uv run --frozen deltacsi capture --protocol xcsi --port COM3 --port COM4 --port COM5 --seconds 10 --label 537 --out runs/p11
uv run --frozen deltacsi inspect runs/p11
uv run --frozen deltacsi unpack runs/p11 --out runs/p11/npy
uv run --frozen --extra plot python tools/csi_plot.py runs/p11/npy --out runs/p11/overview.png
uv run --frozen deltacsi windows runs/p11/npy --activity 0 --out datasets/p11
```

单路请省去最后一步的 `--activity 0`，得到通用窗口。只有在对应点位确实有人时才用本例标签。空场录制请省去 `--label`，在 [试次表](protocol.md) 单独记录 `是否有人=0`。

检查 `meta.json` 中的 `complete` 和设备身份，再看 `npy/info.json` 的 `received`、`missing`、`crc_errors`、`longest_gap`、`all_received`。同一段稳态信号中，`tx_seq` 跳号而 `frame_seq` 连续时优先查空口和接收前端。两者一起跳时也要查队列、USB、主机读取和重启。CRC 错误提示字节流受损。这些线索需要交叉验证，单凭跳号无法确定故障点。

## 4　登记自己的设备与使用网页

[设备表示例](../research/repro/bench.example.json) 中都是虚构标识。把下面四个 ID 替换成实际 USB 序列号，格式为六组冒号分隔的十六进制数。该命令会写入本地 `research/repro/bench.json`，重新执行时将覆盖旧表。读数据前先检查 A、B、C 的排列。

```sh
uv run --frozen python research/repro/setup_bench.py --tx TX_ID --rx RX_A RX_B RX_C --names A B C
uv run --frozen python tools/csi_web.py --device COM3=RX_A --device COM4=RX_B --device COM5=RX_C
```

网页打开 [127.0.0.1:8000](http://127.0.0.1:8000)，保持仅本机访问。Windows 需要给出 `--device`，Linux 和 WSL 不带它时会扫描匹配的 Espressif 端口，有其他开发板时请显式指定。网页按 USB 序列号命名文件，解包可读取本地设备表。也可把 `DELTACSI_BENCH` 指向另一份本地 JSON 供解析器和网页使用。独立复测脚本用 `--bench` 指定文件。

一条串口留给一个程序。先停 CLI、网页或串口监视器再启动另一个。旧版 DeltaAX 桌面应用会发送另一套控制指令，不能用于 Xcsi 固件。

## 5　相位复测顺序

先确认每路电平和丢包，固定天线并记录 AGC，选同包同频点做共轭乘积。之后才比较同一次启动的两段、不同冷启动和不同日期。将换天线、换芯片、换板位作为分开的试验。历史上 B 路弱信号随板位移动，排查到射频匹配元件，见 [换位实录](phase.md) 和 [丢包记录](issues.md)。

[复测脚本](../research/repro/README.md) 包含可单独运行的无板 IQ 自测和会控制真实设备的实验。每次先读对应脚本的参数与副作用。
