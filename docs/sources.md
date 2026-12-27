# 代码来源与公开范围

本项目将三个阶段的同一条实验流程整理在一个仓库中。

- [Xcsi](https://github.com/XusMochizuki/Xcsi) 提供 ESP32-C6 收发固件、线帧解析、实时网页、丢包和相位测试、IQ 研究。二进制解析器集中到 `deltacsi/xcsi.py`，`tools/csi_frame.py` 保持旧工具入口。
- DeltaAX 提供多串口采集、设备视图、键盘和手柄标注，以及几种历史二进制布局。统一入口将串口协议和磁盘格式分开。
- Analyzer 提供 3 × 4 位置映射、数据预处理、Cascade、WSCP、优化变体和 ONNX 评估接口。`research/ablation` 另放相位、动作条件和分组验证实验。

## 固件来源

收发固件沿用 [Espressif esp-csi](https://github.com/espressif/esp-csi) 的 get-started 示例，保留原版权、SPDX 头与 [Apache License 2.0](../firmware/LICENSE)。本项目修改了 HE20 发送、USB 二进制帧、接收链元数据和串口实验控制。详细入口见 [固件笔记](xcsi.md)。ESP-IDF、组件管理器下载的依赖以及可选的 [ESP-SDR](https://github.com/ESPARGOS/esp-sdr) 由各自项目维护，适用各自的许可。

## 应用和资料

当前公开版未为其余自有应用代码、实验脚本和文档另行指定开源许可证。需要再分发、改编发布或用于其他授权场景时，请先与维护者确认。仓库公开与指定许可的区别可查阅 [GitHub 说明](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)。

公开内容包括可运行代码、测试、模拟信号示例和去标识的汇总结果。历史原始采集、设备表、个人信息、运行日志、训练权重、Notebook 输出、第三方论文和外部固件源码均未随仓库分发。完整定制板设计文件也未包含。

实验数据保存在 `runs/`、`datasets/` 和 `outputs/`。提交前检查暂存文件，尤其留意设备序列号、录制元数据、真实人员标签、模型和校准参考。新实验可用合成数据写测试。
