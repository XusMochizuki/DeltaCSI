# 从串口到数据集

> 先核实标签。按键 0、活动 0、未标记和空场是不同概念。历史模型把活动 0 视为无目标，若它表示有人静止，使用 [按批次留出的定位实验](../research/ablation/README.md)。位置键见 [采集表](protocol.md)。

## 先区分线帧和磁盘记录

所有多字节整数按小端读取。Xcsi 原始记录自带帧头和 CRC。DeltaAX 在写盘前剥掉串口首尾标志并前置一个 4 字节标签。CSI1 保留线帧，并在它前面加上有符号标签。

| --format | 线帧字节 | 磁盘记录字节 | 数据与索引 | 适用范围 |
|---|---:|---:|---|---|
| xcsi | 564¹ | 564¹ | 256 个复数，tx_seq | 当前收发固件、网页与 loss_test |
| old528 | 535 | 528 | 256 个复数，rx_id | 早期设备 ID、发送者 ID、RSSI、信道 |
| delta528 | 535 | 528 | 256 个复数，rx_id | 后期 RSSI、AGC、FFT、信道 |
| delta500 | 508 | 500 | 242 个复数，rx_id | 508 字节线帧，桌面监视器 |
| delta504 | 未确认 | 504 | 242 个复数，双序号 | 4 月离线实验，两个序号必须相等 |
| mini244 | 240 | 244 | 112 个复数，文件行号 | CSI1，长度字段 224 |
| mini248 | 244 | 248 | 114 个复数，文件行号 | CSI1，长度字段 228 |

¹ 表中是 HE20 常用长度。底层 Xcsi 解析器按帧头的 CSI 长度检查 CRC，上层统一解包只接受 512 字节 CSI 载荷。线帧定义见 [csi_frame.h](../firmware/csi_recv/main/csi_frame.h)。旧 528 B 的线帧长度从历史上位机的标记长度推算。

- DeltaAX 和 Xcsi 按虚部、实部的有符号字节对还原。500 与 504 格式的 484 字节来自原始载荷切片 `[12:254]` 和 `[260:502]`。解包时回填 HE20 对应的 242 个频点，其余位置为 NaN。528 和 Xcsi 保留所有 256 个原始频点。训练时统一按 `2 ≤ |k| ≤ 122` 取有效频点。
- CSI1 依据 MiniAnaly 的格式说明默认按实部、虚部读取，可用 `--mini-order ir` 反转。它没有共同的发送序号，不能凭文件顺序对齐多路，频点轴只表示压缩数组下标。这里没有推断它的物理频率或相位方向。
- 两种 528 字节记录没有魔数。自动识别会检查样本序号、信道和头部特征。单帧、极端 RSSI 或未识别的历史布局请手工指定格式。若选错 528 变体，增益和 RSSI 会被误读。无 CRC 的历史文件无法检测所有内容错误。
- 自动识别 Xcsi 时只探测前 64 KiB。启动日志较长可显式加 `--format xcsi`。不完整的尾包默认报错，核实原因后才使用 `--allow-tail`。

## 同一次采集的设备放在一起

```sh
uv run --frozen deltacsi inspect path/to/recordings
uv run --frozen deltacsi unpack path/to/recordings --group 1700000000 --format delta500 --out runs/a/npy
uv run --frozen deltacsi unpack a.bin b.bin c.bin --out runs/b/npy --interp linear --max-gap 10
```

目录输入默认检查 `CSI_<时间>_<设备>.bin` 的采集组，遇到多个时间组会要求选择。原采集器偶尔会在整秒边界写出相差一秒的文件名。确定文件属于同一次实验后，可以显式传入各路文件，参数顺序就是天线顺序。已登记的 Xcsi MAC 采用 A、B、C 的板位顺序，其他目录按文件名自然排序。三个接收端必须对应相同的发射源。

| 文件 | 形状或用途 |
|---|---|
| csi.npy | complex64，设备 × 帧 × 频点 |
| valid.npy | 设备 × 帧，只有真实收到的数据为真 |
| tx_seq.npy / rx_id.npy / frame_index.npy | 按具体协议写入其中一项，共同时轴或 CSI1 本地索引 |
| ts_us.npy | 接收端独立计时，展开 32 位回绕，不作为跨设备同步依据 |
| tone_mask.npy、subcarrier.npy | 频点选择和坐标 |
| device_labels.npy、labels.npy | 各设备原始标记、合并标记。没有标签或各路冲突记为 −1 |
| rssi.npy、agc.npy、fft_gain.npy 等 | 缺失的元数据为 NaN。Xcsi 额外保留 flags、frame_seq 和 lo_mhz |
| info.json | 设备顺序、接收数、缺失数、最长缺口、CRC 错误、重复包、标签冲突及录制元数据 |

默认取各路首尾序号的交集区间，内部丢包仍保留位置。可用 `--span union` 保留并集。重复序号保留首次接收，计数器复位或反向跳变会停止，避免拼接不同采集。默认最多展开 500,000 个序号，长录制按需调整 `--max-frames`。

默认不插值。显式指定 `--interp linear` 后，幅值线性、相位沿最短弧插值，限定在两端都有实测值的内部缺口，默认上限 10 帧。标签不插值，跨芯片相位分析仍应只用同时实测的帧。旧工具 `tools/csi_unpack.py` 保留 MAC 文件、线性填补和边界最近值的习惯，底层改用统一解包器。数值上相位插值与旧版单位相量连线法有差别。

## 采集与标记

```sh
uv run --frozen deltacsi capture --protocol delta500 --port COM3 --port COM4 --port COM5 --seconds 60 --out runs/desk
uv run --frozen --extra desktop python -m deltacsi.desktop.monitor --port COM3 --port COM4 --port COM5
uv run --frozen --extra desktop deltacsi capture --protocol mini248 --port COM3 --gamepad --seconds 30 --out runs/mini
```

- 默认没有键盘或手柄输入。DeltaAX 手柄空闲为 0，有效标签 1 至 9。Mini 空闲为 −1，有效标签 0 至 8。可用 `--label` 代替手柄指定固定标签。
- 桌面模式仅适用于 508 字节线帧，将向指定端口发送停止、ID 查询和校准指令。可显式启用 `--keyboard`。它会监听全局键盘扫描码用于录制标签，录制时避免输入私人信息。采集结束后关闭程序。
- Xcsi 不发送 DeltaAX 的 start / stop 控制字。网页的可选标签及命令行固定标签放在 `meta.json`，不改写帧头或 CRC。标签适用于整次录制。连续变化的动作应分段录制。
- CLI 对应板端时可选 `xcsi`、`delta500`、`delta528`、`mini244`、`mini248`。旧版盘上布局只在离线入口指定。串口工具与网页不要同时打开同一端口。

## 切窗、合并与旧模型

下面的训练命令仅演示历史兼容接口。真实对照需要各采集批次含有要评估的类别。新实验从 [训练指南](../research/ablation/README.md) 开始。

```sh
uv run --frozen deltacsi windows runs/a/npy --out datasets/a --activity 1
uv run --frozen deltacsi windows runs/b/npy --out datasets/b --activity 2
uv run --frozen deltacsi combine datasets/a datasets/b --out datasets/default
uv run --frozen --extra ml python -m deltacsi.learning.train --model cascade --epochs 1 --holdout-run 1 --output outputs/check
```

这些是路径示例。仅在采集时已确认相应活动和位置语义的情况下传入 `--activity`，不要把任意按键编号当作空间坐标。训练和验证应覆盖需要评估的类别。

1. 默认 64 帧无重叠切窗，不跨标签边界，不保留末尾不足一窗的片段。序号缺口默认排除，`--min-valid` 可放宽每个接收端的真实比例，未补齐的 NaN 仍会拒收。DeltaAX 的 0 默认忽略，`--include-zero` 可保留。Mini 的 0 是有效动作。
2. 不带 `--activity` 时输出 `window_data.npy` 和 `window_label.npy`，支持单路和一般整数标签。未标记的单一实验可以通过 `--label` 显式赋值，不能覆盖冲突标签。
3. 带 `--activity 0/1/2` 时沿用原始分析程序的位置键位表，映射为 `[x, y, activity]`。窗口工具只保存数值，原模型将三类解释为无目标、小动作、大动作。新有人定位实验把 0 解释为静止。键位在 [windows.py](../deltacsi/windows.py) 的 `POSITIONS` 中。只接受三路、64 帧、242 个有效频点，输出 `huge_data.npy`（int8，N × 3 × 64 × 484）与 `huge_label.npy`（N × 3）。另有 `start_seq.npy` 供定位原始记录。
4. `combine` 按输入顺序附加 `run_id.npy` 与 `runs.json`。同一次采集的重叠窗口不可拆作独立测试。推荐按不同实际采集使用 `--holdout-run`。未指定时仍使用原来的位置与动作分层划分，不能据此推断跨场景效果。
5. `--model` 可选 `cascade`、`wscp`、`cascade_v2`、`wscp_v2`。显式指定数据可用 `--data-path`、`--label-path`。训练输出包括 `normalization.json`、模型权重和历史。K 折入口 `python -m deltacsi.learning.train_cv` 按样本分层，适合复查旧实验。
6. `uv run --frozen --extra onnx python -m deltacsi.learning.onnx_eval --help` 查看原两阶段 ONNX 演示。它需要对应版本的两个模型和原训练统计量。本仓库没有分发权重，也没有把新模型与旧权重视作可互换。
