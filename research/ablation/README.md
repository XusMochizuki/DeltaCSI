# 怎样训练和比较定位器

所有命令从仓库根目录运行。先确定任务，再选择脚本。这里把“人在哪里”和“人做什么”分开评估。每格的位置误差按二维欧氏距离计算。

| 目标 | 入口 | 0 的含义 |
|---|---|---|
| 体验从原始包到汇总表 | [study.py](study.py) 的 `--demo` | 有人静止 |
| 新采集的有人数据，按批次分组评估 | [holdout.py](holdout.py) | 有人静止 |
| 复核旧的四批次设计 | [study.py](study.py) 的 `--legacy` | 第一和第四组暂按有人静止 |
| 与早期模型或检查点兼容 | [learning.train](../../deltacsi/learning/train.py) | 无目标，定位损失忽略 0 |

## 1　先用模拟信号跑一遍

```sh
uv run --frozen --extra ml python research/ablation/study.py --demo --out runs/lab
```

首次安装会下载 PyTorch 和 scikit-learn。CPU 即可。脚本生成 4 组 × 3 路 DeltaAX 记录，给每个点安排 448 帧，段首段尾各排除 32 帧，留下 6 个 64 帧窗。总计 **288 个窗口**。默认只用种子 11 和两轮神经网络训练，目的是检查数据流。这里的相位旋转、动作和噪声由公式生成，数值不能用来证明硬件性能。

| 输出 | 怎么读 |
|---|---|
| `experiment.json` | 查看数据来源、种子与训练轮次 |
| `collection.json`、`d1.npz` | 检查每批每点窗数、输入形状和三路元数据 |
| `phase_quality.csv`、`rotation.csv` | 同包与错一包的集中度，以及人为旋转相位后的误差 |
| `classic.csv`、`cnn11.csv` | 岭回归、近邻、时间对照和时序 CNN |
| `tcbn_AP.csv`、`cascade11.csv` | 同一主干改变动作条件，另跑旧 Cascade 的动态子集 |
| `by_seed.csv`、`mean.csv`、`stats.json` | 先按分组汇总，再跨种子平均。先查每个种子的方向 |

想运行五个种子和更多通道对照，给 `study.py` 加 `--full` 并选择新目录。CPU 运行时间会显著增加。三类神经网络分别为 CNN 24 轮、轻量定位头 36 轮、完整 Cascade 20 轮。所有模型从头训练。

## 2　把采集目录接到有人定位器

下面用第一步的模拟原始文件演示。依次处理 `run0` 至 `run3`，活动值为 0、1、2、0。例如处理 `run0` 时运行两条命令。

```sh
uv run --frozen deltacsi unpack runs/lab/synthetic/run0 --format delta500 --out runs/group0
uv run --frozen deltacsi windows runs/group0 --activity 0 --out datasets/group0
```

下表列出另外三组参数，对应命令紧跟在表格后面。真实 Xcsi 录制则按 [采集说明](../../docs/hardware.md) 解包，省去 `--format delta500`。

| 原始目录 | 解包输出 | 活动 | 切窗输出 |
|---|---|---:|---|
| `runs/lab/synthetic/run1` | `runs/group1` | 1 | `datasets/group1` |
| `runs/lab/synthetic/run2` | `runs/group2` | 2 | `datasets/group2` |
| `runs/lab/synthetic/run3` | `runs/group3` | 0 | `datasets/group3` |

```sh
uv run --frozen deltacsi unpack runs/lab/synthetic/run1 --format delta500 --out runs/group1
uv run --frozen deltacsi windows runs/group1 --activity 1 --out datasets/group1
uv run --frozen deltacsi unpack runs/lab/synthetic/run2 --format delta500 --out runs/group2
uv run --frozen deltacsi windows runs/group2 --activity 2 --out datasets/group2
uv run --frozen deltacsi unpack runs/lab/synthetic/run3 --format delta500 --out runs/group3
uv run --frozen deltacsi windows runs/group3 --activity 0 --out datasets/group3
uv run --frozen deltacsi combine datasets/group0 datasets/group1 datasets/group2 --out datasets/train
uv run --frozen --extra ml python research/ablation/holdout.py --train datasets/train --test datasets/group3 --occupied-only --out runs/compare --epochs 2 --seeds 11
```

这个演示只测试另一批静止数据。常规 `windows` 没有从每段两侧去掉 32 帧，和 `study.py` 的窗数不同。在真实评估时按日期、冷启动或人员先选好完整训练组与验证组。`--train` 和 `--test` 各允许多个目录，越过文件边界的分组由实验者决定。不要把同一次停留拆到两边。程序拒绝同一路径和逐字节相同的跨集合窗口，无法发现所有重叠或相邻窗口。去掉 `--epochs 2 --seeds 11` 即使用 36 轮和五个种子。

`--occupied-only` 明确表示每个输入窗都有人。训练集应包括三种状态，测试集可只包含其中一种。每个输入目录作为一个会话计分，`holdout.csv` 中 `session` 按测试目录从 0 编号。每行对应种子、输入、方法、会话、活动和位置。`site=(x-1)×4+y-1`。`error` 为平均距离，`hit` 为 0.5 格内比例，`acc` 为动作正确比例。`direct` 不预测动作，空列不计分。程序输出对照表，部署时还需保存模型和训练集归一化参数。

## 3　读懂四批次实验的对照

[design.py](design.py) 每隔 12 个有效频点取 1 个，得到 21 个。在 A、B、C 三路上计算幅值，以 A 为参考计算两组相对相位。CNN 将单位复数的实部和虚部分开，完整 Cascade 使用归一化角度。标准化仅在训练子集上拟合。

| 标识 | 改了什么 |
|---|---|
| `A`、`AP` | 三路幅值，或再加同包相位差。CNN 和定位头比较时保持相同输入宽度 |
| `A_shuffle` | 在训练集、测试集内部各自打乱相位与幅值的对应 |
| `AdP` | 保留相位随时间变化的特征，减轻固定偏置影响 |
| `rx1/2/3`、`rx13` | 在相同网络中只保留一个或两个接收端的幅值 |
| `direct`、`joint` | 只学定位，或共享编码器并行学动作与位置 |
| `soft`、`teacher` | 用预测概率调制定位，或训练时用动作真值而推理时改用预测 |
| `gate` | 模拟拒绝 0 类的旧逻辑。应同时读 `cover`、`static_cover` 和 `exposed_hit` |
| `center_time` | 始终输出几何中心，用序号预测状态，用来暴露批次混杂 |

`tail` 对每次可用的批次、轮次和位置组合取前 60% 训练、末 20% 验证。`static` 只用两次静止互测，`motion` 让大小动态互测。`site4` 按坐标划四折，每折留下三个完整点。`cell` 留出动作与位置组合，`repeat` 用其余三批预测一批静止。CNN 的 `static` 和 `motion` 不计动作准确率。完整 Cascade 只使用动态窗。

对每个测试批次和位置先求均值，再按状态等权平均，两个静止批次共同占一个状态的权重。`mean.csv` 的空单元格表示指标不适用。`--full` 增加特征拼接与条件归一化的比较，区分 `case=heads` 和 `case=tcbn`。

## 4　有旧格式数据时

```sh
uv run --frozen --extra ml python research/ablation/study.py --legacy data/four-runs --full --out runs/recheck
```

输入必须是 `run0` 到 `run3` 四个子目录，每个目录有按相同天线顺序命名的 `a.bin`、`b.bin`、`c.bin`。使用带位置键的 500 字节记录，顺序限静止、小动、大动、静止，每批应覆盖 12 点，每点至少有一轮留下 5 个完整窗。程序按位置键 551 回到 537 识别新一轮。只对符合此设计的历史资料使用。新试验建议交错采集并用第 2 节的留组方法。

## 5　旧模型兼容

```sh
uv run --frozen --extra ml python -m deltacsi.learning.train --help
uv run --frozen --extra ml python -m deltacsi.learning.train_cv --help
uv run --frozen --extra onnx python -m deltacsi.learning.onnx_eval --help
```

原模型接收三个类别，0 为无目标，1 和 2 为小动和大动。早期门控的假设见 [实验复核](../../docs/findings.md)。训练文件接口和四种模型见 [格式指南](../../docs/pipeline.md)。四种状态（空场、静止、小动、大动）需要分别存存在性与活动标签，不能直接压进旧三分类接口。
