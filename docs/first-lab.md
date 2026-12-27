# 第一课 · 找到消失的三个窗口

完成 [首页命令](../README.md) 后，在仓库根目录运行下面的检查。整个练习使用 [离线生成器](../examples/offline.py)，不会访问硬件。

## 一条记录怎样变成训练样本

```text
400 次发送
 ├─ A 实收 398 帧
 ├─ B 实收 397 帧
 └─ C 实收 399 帧
       ↓ 按 tx_seq 对齐
400 个时间点，394 个三路齐全
       ↓ 每 64 帧切一窗，步长 64
6 个候选窗，末尾另有 16 帧
       ↓ 每个接收端都要求全实收
3 个保留窗，起点 0、256、320
```

对齐后有两份不同的信息。`csi.npy` 存复数值，`valid.npy` 说明哪些值来自真实包。画图可以补短缺口，复核跨天线相位时要能回到同一次发射。

```sh
uv run --frozen python -c "import numpy as np; v=np.load('runs/demo/npy/valid.npy'); print(v.shape,v.sum(1),v.all(0).sum()); print([np.flatnonzero(~r).tolist() for r in v])"
uv run --frozen python -c "import numpy as np; print(np.load('datasets/demo/start_seq.npy')); print(np.load('datasets/demo/huge_label.npy'))"
```

| 窗口序号范围 | 里面有什么 | 默认处理 |
|---|---|---|
| 0–63 | 全实收 | 保留 |
| 64–127 | A 缺 82、88 | 跳过 |
| 128–191 | B 缺 141、142、143 | 跳过 |
| 192–255 | C 缺 231 | 跳过 |
| 256–319、320–383 | 全实收 | 保留两窗 |
| 384–399 | 16 帧 | 丢弃尾段 |

这里三路的缺包没有重合，所以能直接从 400 减去 6。真实录制中多路可能同时缺包，要用 `valid.all(axis=0)` 计算交集。

## 练习一 · 让一部分补帧进入窗口

```sh
uv run --frozen deltacsi windows runs/demo/npy --activity 1 --min-valid 0.97 --out datasets/relaxed
uv run --frozen python -c "import numpy as np; print(np.load('datasets/relaxed/start_seq.npy'))"
```

预期增加起点 192，得到 `[0, 192, 256, 320]`。63/64 大于 0.97，62/64 略小于 0.97。这里逐路判断，某一条链路不够就会丢弃整窗。再用 `--interp none` 解包到新目录，相同的有效比例也不能把带 NaN 的窗口写成 int8。

## 练习二 · 从字节还原复数

```sh
uv run --frozen python -c "import numpy as np; x=np.load('datasets/demo/huge_data.npy')[0].astype('float32'); h=x[...,1::2]+1j*x[...,0::2]; print(h.shape); print(np.angle(h[0,0,0]*h[1,0,0].conj()))"
```

输出形状为 `(3, 64, 242)`。第一个下标选接收端，第二个选时间，第三个选有效频点。最后一行是第一个包、首个有效频点的 A 相对 B 相位，单位为弧度。交换乘法中的 A 和 B 后角度应变号，包序号保持不变。零幅度处没有可解释的相位。

## 练习三 · 给这组数据写一句准确的结论

三份标签都是 `[1,1,1]`。前两个 1 来自位置键 537，最后一个 1 来自命令行 `--activity 1`。这些样本能验证接口、缺包和顺序。由于只有一个位置、一个动作，即使模型每次都猜对，也无法说明它能区分动作或位置。

接下来可用 [四组模拟实验](../research/ablation/README.md) 练习完整训练，或者按 [硬件指南](hardware.md) 采自己的第一段数据。
