# Xcsi 固件与帧格式笔记

本仓库沿用 [Espressif esp-csi](https://github.com/espressif/esp-csi) 的 get-started 示例并作修改。当前的编译、设备表和采集步骤见 [硬件指南](hardware.md)。旧实验使用 ESP-IDF 6.0.2，公开版在 6.0.1 下构建。使用的 PHY 实验接口可能随 IDF 版本变化，测试前要核对芯片和版本。

[发射端](../firmware/csi_send/main/app_main.c) · [接收端](../firmware/csi_recv/main/app_main.c) · [帧结构](../firmware/csi_recv/main/csi_frame.h) · [主机解析器](../deltacsi/xcsi.py)

## 相对 upstream 的改动

- `WIFI_BW_HT20/HT40` → `WIFI_BW20/BW40`（ESP-IDF v6 删除了旧枚举名）。
- 射频配置（TX/RX 一致）：802.11ax HE20（协议 11b|g|n|ax，ESP-NOW phymode `WIFI_PHY_MODE_HE20`，MCS0），
  信道 1，国家码 `US`，发包 100 Hz（`xTaskDelayUntil` 固定周期；原版 `usleep` 实际只有约 91 Hz）。
- 控制台：USB-Serial-JTAG（`sdkconfig.defaults`），不再走 UART0。
- csi_recv 输出改为二进制帧（不再 `ets_printf` 字符串），格式见 `firmware/csi_recv/main/csi_frame.h`：
  48 字节头 + 原始 CSI（HE20 为 512 字节，`[imag0, real0, imag1, real1, ...]` int8，未做增益补偿）+ CRC-32。
  CSI 回调只拷贝入队（深度 16），由独立任务经 USB-Serial-JTAG 驱动发送；队列满即丢弃，主机端表现为 `frame_seq` 跳号。
  只采集 HE SU（`acquire_csi_su`），其它类型关闭。
- csi_recv：每次启动都做 PHY 全校准（`CONFIG_ESP_PHY_CALIBRATION_AND_DATA_STORAGE=n`，不读取 NVS 里存储的校准数据）。
- csi_recv：主机单字节命令 `g`（采 100 帧取中位数后锁定 RX 增益，帧头 flags bit1 置位）/ `a`（恢复自动增益）。
- 帧头 `temp_c`（原 reserved0）：芯片内部温度，℃，1 Hz 更新。
- RF PLL 命令（csi_recv 和 csi_send 都有，调用私有 libphy 函数 `phy_set_freq`）：`F` + 4 位数字（MHz，2300–2500）改频，
  `r` 在当前频点重锁。RX 在下一帧 CSI 回调里执行，所以如果 TX 已经不在同一频点、收不到帧，命令就不会生效（先调 RX 再调 TX）。
  帧头 `lo_mhz`（原 reserved1，0 = 没改过），`flags` 第 8–15 位为重锁计数。
- csi_send：`P` + 4 位数字设置发包速率（1–1000 Hz，1 ms tick）。


收发端均使用未加密的实验广播，已移除示例中的固定 PMK 设置。改频命令的数值校验范围属于程序接口，实际实验须遵守所在地和实验室允许的发射条件。常规采集无须使用改频命令。
