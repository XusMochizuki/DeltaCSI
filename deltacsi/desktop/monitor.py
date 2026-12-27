import argparse
import multiprocessing as mp
from collections import deque
from datetime import datetime
from pathlib import Path
from queue import Queue
from threading import Thread
from time import sleep

import dearpygui.dearpygui as dpg
import dearpygui_ext.themes as dpg_ext

from . import config
from .device_model import AcqDevice
from .gamepad_support import use_gamepad
from .key_support import use_keyboard
from .serial_worker import serial_worker

devices: list[AcqDevice] = []
workers: list[Thread] = []
allowed_ports: set[str] = set()
is_collecting: bool = False
fps_update_flag: bool = False
total_cnt: int = 0

stop_event: mp.Event = None
key_value: mp.Value = None
plot_queues: dict[int, Queue] = {}

data_csi: dict[int, deque] = {}
data_status: dict[int, deque] = {}
series_themes: dict[int, int] = {}

x_data_cache: list[int] = []
x_status_cache: list[int] = []

# status 纵轴自适应
status_y_min: float = 0.0
status_y_max: float = 120.0
status_axis_initialized: bool = False
STATUS_MARGIN: int = 15
STATUS_SMOOTH_ALPHA: float = 0.8

# 亮色主题配色：较高饱和度，适合浅色背景
SERIES_COLORS = [
    (30, 100, 180),  # 深蓝
    (20, 140, 100),  # 深青
    (180, 100, 30),  # 深橙
    (120, 60, 160),  # 深紫
    (180, 60, 100),  # 深粉
    (60, 120, 180),  # 中蓝
    (100, 160, 40),  # 深绿
    (160, 100, 60),  # 棕色
]


def console_print(message: str):
    """在GUI的控制台输出区域打印信息"""
    print(message)
    if dpg.does_item_exist("console_output"):
        current_text = dpg.get_value("console_output")
        new_text = current_text + message + "\n"
        dpg.set_value("console_output", new_text)
        # 自动滚动到底部 - 对 child_window 进行滚动
        if dpg.does_item_exist("console_window"):
            dpg.set_y_scroll("console_window", -1)  # -1 表示滚动到最底部


def rebuild_devices_ui():
    # clean up existing items
    for child in dpg.get_item_children("port_group", 1) or []:
        dpg.delete_item(child)

    for d in devices:
        print(f"已连接设备 ID: {d.id} 端口: {d.port}")
        dpg.add_text(f"ID {d.id}   {d.port}", parent="port_group")


def detect_devices():
    import serial.tools.list_ports
    from serial import Serial

    if is_collecting:
        console_print("采集中无法检测设备，请先停止采集")
        return

    devices.clear()
    port_list = serial.tools.list_ports.comports()
    if len(port_list) == 0:
        print("未检测到任何串口设备")
        rebuild_devices_ui()
        return

    for port in port_list:
        if port.device not in allowed_ports:
            print(f"忽略端口: {port.device}")
            continue
        try:
            ser = Serial(port.device, 921600, timeout=0.2, write_timeout=0.2)
            # stop any ongoing streaming to avoid blocking / garbage data
            try:
                ser.reset_input_buffer()
                ser.reset_output_buffer()
                ser.write(config.serial_cmd_stop)
                ser.flush()
            except Exception:
                pass
            ser.write(config.serial_cmd_get_id)
            response = ser.readline()
            try:
                port_id = int(response.decode().strip())
                print(f"检测到{port.device}的ID为 {port_id}")
                # 发送校准命令
                ser.write(config.serial_cmd_calibrate)
                if any(device.id == port_id for device in devices):
                    console_print(f"设备 ID {port_id} 重复，跳过 {port.device}")
                    continue
                devices.append(AcqDevice(port_id, port.device))
            except ValueError:
                print(f"{port.device} 期望获取ID，但其发出了：{response}")
            except Exception as e:
                print(f"{port.device} 错误：{e}")
            finally:
                ser.close()
        except Exception as e:
            print(f"无法访问{port.device}: {e}")
    devices.sort(key=lambda x: x.id)
    rebuild_devices_ui()


def count_fps():
    """计算各设备的帧率，更新data_status数据结构"""
    global data_status, fps_update_flag
    while not stop_event.wait(1):
        for d in devices:
            if d.id in data_status:
                fps = d.take_frame_count()
                data_status[d.id].append(fps)
        fps_update_flag = True


def begin_acquisition():
    """开始数据采集"""
    global is_collecting, plot_queues, stop_event
    global data_csi, data_status, fps_update_flag
    global x_data_cache, x_status_cache
    global status_y_min, status_y_max, status_axis_initialized
    if is_collecting:
        console_print("数据采集已在进行中")
        return

    if len(devices) == 0:
        console_print("没有可用设备")
        return

    if any(worker.is_alive() for worker in workers):
        console_print("上一轮采集仍在退出，请稍后重试")
        return
    workers.clear()
    run = config.data / datetime.now().strftime("%Y%m%d%H%M%S%f")
    run.mkdir(parents=True, exist_ok=False)
    console_print(f"录制目录 {run}")
    stop_event.clear()
    plot_queues.clear()
    data_csi.clear()
    data_status.clear()

    # 删除掉所有已存在的 line_series，避免设备数量减少时出现悬空折线
    if dpg.does_item_exist("main_y"):
        for child in dpg.get_item_children("main_y", 1) or []:
            dpg.delete_item(child)
    if dpg.does_item_exist("status_y"):
        for child in dpg.get_item_children("status_y", 1) or []:
            dpg.delete_item(child)

    # 创建图标与子进程
    x_data_cache = list(range(0, 500))
    x_status_cache = list(range(0, 21))
    status_y_min = 0.0
    status_y_max = 120.0
    status_axis_initialized = False
    for d in devices:
        plot_queue = Queue(maxsize=100)
        plot_queues[d.id] = plot_queue
        data_csi[d.id] = deque([0] * 500, maxlen=500)
        data_status[d.id] = deque(maxlen=21)

        series_color = SERIES_COLORS[d.id % len(SERIES_COLORS)]

        if d.id not in series_themes:
            with dpg.theme() as theme_id:
                with dpg.theme_component(dpg.mvLineSeries):
                    dpg.add_theme_color(
                        dpg.mvPlotCol_Line,
                        series_color,
                        category=dpg.mvThemeCat_Plots,
                    )
            series_themes[d.id] = theme_id

        dpg.add_line_series(
            x_data_cache,
            [0] * 500,
            label=f"设备{d.id}",
            parent="main_y",
            tag=f"csi_series_{d.id}",
        )
        dpg.bind_item_theme(f"csi_series_{d.id}", series_themes[d.id])
        dpg.add_line_series(
            x_status_cache,
            [0] * 21,
            label=f"设备{d.id}",
            parent="status_y",
            tag=f"status_series_{d.id}",
        )
        dpg.bind_item_theme(f"status_series_{d.id}", series_themes[d.id])

        d.lastest_seq = -1
        d.frame_cnt = 0
        p = Thread(
            target=serial_worker,
            args=(d, plot_queue, key_value, stop_event, run),
            daemon=True,
        )
        workers.append(p)
        p.start()

    # 启动FPS计算线程
    fps_thread = Thread(target=count_fps, daemon=True)
    workers.append(fps_thread)
    fps_thread.start()

    is_collecting = True
    # 更新按钮状态
    dpg.configure_item("btn_start", enabled=False)
    dpg.bind_item_theme("btn_start", disabled_theme)
    dpg.configure_item("btn_stop", enabled=True)
    dpg.bind_item_theme("btn_stop", red_theme)
    console_print("数据采集已开始")


def stop_acquisition():
    global is_collecting, stop_event
    stop_event.set()
    for worker in workers:
        worker.join(timeout=2)
    is_collecting = False
    # 更新按钮状态
    dpg.configure_item("btn_start", enabled=True)
    dpg.bind_item_theme("btn_start", green_theme)
    dpg.configure_item("btn_stop", enabled=False)
    dpg.bind_item_theme("btn_stop", disabled_theme)
    console_print("数据采集已停止")


def check_plot_update(device):
    updated = False
    while not plot_queues[device.id].empty():
        try:
            seq, amp = plot_queues[device.id].get_nowait()

            # 丢包处理逻辑
            if device.lastest_seq != -1:
                diff = seq - device.lastest_seq
                # 正常递增 diff 为 1；如果 diff > 1 说明有丢包
                if 1 < diff < 500:
                    # 补齐丢失的数据点（用0填充）
                    for _ in range(diff - 1):
                        data_csi[device.id].append(0)
                elif diff <= 0 or diff >= 500:
                    # 如果 seq 回绕（例如从最大值变回0）或差距过大，则重置基准，不补零
                    console_print(f"设备 {device.id} 序列跳跃:\n {device.lastest_seq} -> {seq}")

            data_csi[device.id].append(amp)
            device.lastest_seq = seq
            updated = True
        except Exception:
            break
    return updated


def update_plots():
    """更新图表数据"""
    global fps_update_flag
    global status_y_min, status_y_max, status_axis_initialized
    if is_collecting:
        # x_data = list(range(0 if total_cnt < 500 else total_cnt - 500, total_cnt))
        x_data = x_data_cache
        for d in devices:
            # 确保数据结构已初始化
            if d.id not in plot_queues or d.id not in data_csi:
                continue
            if check_plot_update(d):
                # 更新CSI图表
                y_data = list(data_csi[d.id])
                if dpg.does_item_exist(f"csi_series_{d.id}"):
                    dpg.set_value(f"csi_series_{d.id}", [x_data, y_data])

        if fps_update_flag:
            fps_update_flag = False
            x_status = x_status_cache
            all_fps: list[int] = []
            for d in devices:
                # 更新状态图表
                y_status = list(data_status[d.id])
                if y_status:
                    if dpg.does_item_exist(f"status_series_{d.id}"):
                        x_slice = x_status[-len(y_status) :]
                        dpg.set_value(f"status_series_{d.id}", [x_slice, y_status])
                    all_fps.extend(y_status)

            # 动态调整Y轴范围（分位数+平滑）
            if all_fps:
                all_fps.sort()
                n = len(all_fps)
                p10 = all_fps[int(n * 0.1)]
                p90 = all_fps[int(n * 0.9)]
                new_min = max(0, p10 - STATUS_MARGIN)
                new_max = p90 + STATUS_MARGIN

                if not status_axis_initialized:
                    status_y_min, status_y_max = new_min, new_max
                    status_axis_initialized = True
                else:
                    status_y_min = (
                        STATUS_SMOOTH_ALPHA * status_y_min + (1 - STATUS_SMOOTH_ALPHA) * new_min
                    )
                    status_y_max = (
                        STATUS_SMOOTH_ALPHA * status_y_max + (1 - STATUS_SMOOTH_ALPHA) * new_max
                    )

                if status_y_max - status_y_min < 10:
                    status_y_max = status_y_min + 10

                dpg.set_axis_limits("status_y", status_y_min, status_y_max)
        # 维持坐标轴范围，防止抖动
        # dpg.set_axis_limits('main_x', 0, 500)
        # dpg.set_axis_limits('main_y', 0, 100)


def ui_setup():
    dpg.create_context()

    # 使用官方亮色主题
    light_theme = dpg_ext.create_theme_imgui_light()
    dpg.bind_theme(light_theme)

    # 设置全局字体
    with dpg.font_registry():
        # 添加中文字符范围，字体大小增加以适配高DPI
        with dpg.font(
            config.font_path,
            18,
        ) as default_font:
            pass  # 字符范围现在自动处理

        # 大号字体用于覆盖层
        with dpg.font(
            config.font_path,
            96,
        ) as large_font:
            pass  # 字符范围现在自动处理

    dpg.create_viewport(title="CSI Monitor (Light)", width=1200, height=700)
    dpg.setup_dearpygui()

    dpg.bind_font(default_font)
    dpg.show_viewport()

    global green_theme, red_theme, disabled_theme

    # 亮色主题 - 绿色按钮（开始）
    with dpg.theme() as green_theme:
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (40, 140, 60))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (50, 165, 75))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (35, 115, 50))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255, 255))
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 6)

    # 亮色主题 - 红色按钮（停止）
    with dpg.theme() as red_theme:
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (180, 50, 50))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (200, 65, 65))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (155, 40, 40))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255, 255))
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 6)

    # 亮色主题 - 禁用按钮
    with dpg.theme() as disabled_theme:
        with dpg.theme_component(dpg.mvButton, enabled_state=False):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (200, 200, 205))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (200, 200, 205))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (200, 200, 205))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (140, 140, 145))
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 6)

    # 普通按钮主题（浅色风格）
    with dpg.theme() as default_button_theme:
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (100, 140, 200))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (120, 160, 220))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (80, 120, 180))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255, 255))
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 6)

    # 图表主题（亮色背景）
    with dpg.theme() as plot_theme:
        with dpg.theme_component(dpg.mvPlot):
            # 图表控件外层底色（非绘图区）
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (250, 250, 252))
            # 图表外框背景（与整体背景一致）
            dpg.add_theme_color(
                dpg.mvPlotCol_FrameBg,
                (250, 250, 252),
                category=dpg.mvThemeCat_Plots,
            )
            # 图表背景
            dpg.add_theme_color(
                dpg.mvPlotCol_PlotBg,
                (255, 255, 255),
                category=dpg.mvThemeCat_Plots,
            )
            # 图表边框
            dpg.add_theme_color(
                dpg.mvPlotCol_PlotBorder,
                (0, 0, 0, 0),
                category=dpg.mvThemeCat_Plots,
            )
            # 图例背景
            dpg.add_theme_color(
                dpg.mvPlotCol_LegendBg,
                (250, 250, 255, 230),
                category=dpg.mvThemeCat_Plots,
            )
            dpg.add_theme_color(
                dpg.mvPlotCol_LegendBorder,
                (0, 0, 0, 0),
                category=dpg.mvThemeCat_Plots,
            )
            dpg.add_theme_color(
                dpg.mvPlotCol_LegendText,
                (60, 60, 70),
                category=dpg.mvThemeCat_Plots,
            )
            # 坐标轴
            dpg.add_theme_color(
                dpg.mvPlotCol_AxisBg,
                (250, 250, 252),
                category=dpg.mvThemeCat_Plots,
            )
            dpg.add_theme_color(
                dpg.mvPlotCol_AxisGrid,
                (220, 220, 230),
                category=dpg.mvThemeCat_Plots,
            )
            dpg.add_theme_color(
                dpg.mvPlotCol_AxisText,
                (60, 60, 70),
                category=dpg.mvThemeCat_Plots,
            )
            dpg.add_theme_color(
                dpg.mvPlotCol_AxisTick,
                (150, 150, 160),
                category=dpg.mvThemeCat_Plots,
            )
            # 标题
            dpg.add_theme_color(
                dpg.mvPlotCol_TitleText,
                (40, 60, 100),
                category=dpg.mvThemeCat_Plots,
            )
            # 选区颜色
            dpg.add_theme_color(
                dpg.mvPlotCol_Selection,
                (100, 150, 220, 100),
                category=dpg.mvThemeCat_Plots,
            )
            # 十字光标
            dpg.add_theme_color(
                dpg.mvPlotCol_Crosshairs,
                (60, 130, 200),
                category=dpg.mvThemeCat_Plots,
            )
            dpg.add_theme_style(dpg.mvPlotStyleVar_PlotBorderSize, 0, category=dpg.mvThemeCat_Plots)
        # 坐标轴组件也需要设置背景
        with dpg.theme_component(dpg.mvPlotAxis):
            dpg.add_theme_color(
                dpg.mvPlotCol_AxisBg,
                (250, 250, 252),
                category=dpg.mvThemeCat_Plots,
            )
            dpg.add_theme_color(
                dpg.mvPlotCol_AxisGrid,
                (220, 220, 230),
                category=dpg.mvThemeCat_Plots,
            )
            dpg.add_theme_color(
                dpg.mvPlotCol_AxisText,
                (60, 60, 70),
                category=dpg.mvThemeCat_Plots,
            )
            dpg.add_theme_color(
                dpg.mvPlotCol_AxisTick,
                (150, 150, 160),
                category=dpg.mvThemeCat_Plots,
            )

    # 输入框主题
    with dpg.theme() as input_text_theme:
        with dpg.theme_component(dpg.mvInputText):
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (255, 255, 255))
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, (248, 250, 255))
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive, (245, 248, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Border, (180, 180, 190))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (40, 40, 45))

    # 子窗口主题（亮色背景）
    with dpg.theme() as child_window_theme:
        with dpg.theme_component(dpg.mvChildWindow):
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg, (250, 250, 252))
            dpg.add_theme_color(dpg.mvThemeCol_Border, (0, 0, 0, 0))
            dpg.add_theme_style(dpg.mvStyleVar_ChildBorderSize, 0)

    # 创建主窗口
    with dpg.window(label="串口监控", tag="main_window"):
        with dpg.group(horizontal=True):
            # 左侧：设备配置 (固定宽度)
            with dpg.group():
                with dpg.child_window(width=250, height=-90):
                    dpg.add_text("串口配置", color=(40, 100, 180))
                    dpg.add_separator()

                    with dpg.group(tag="port_group"):
                        detect_devices()

                # 下部：按钮区（固定高度）
                with dpg.child_window(width=250, height=-1):
                    dpg.add_button(
                        label="自动检测设备",
                        callback=detect_devices,
                        width=-1,
                        height=-1,
                    )
                    dpg.bind_item_theme(dpg.last_item(), default_button_theme)

            # 中间：图表 (自动填充剩余宽度)
            with dpg.child_window(width=-210, height=-1, tag="plot_container"):
                dpg.bind_item_theme("plot_container", child_window_theme)
                # 上方大图表 - CSI数据
                with dpg.plot(label="CSI数据采集", height=-220, width=-1) as main_plot:
                    dpg.add_plot_legend()
                    dpg.add_plot_axis(dpg.mvXAxis, label="时间", tag="main_x")
                    dpg.add_plot_axis(dpg.mvYAxis, label="幅值", tag="main_y")
                    dpg.set_axis_limits("main_x", 0, 500)
                    dpg.set_axis_limits("main_y", 0, 100)
                dpg.bind_item_theme(main_plot, plot_theme)

                dpg.add_separator()

                # 下方小图表 - 传输状态
                with dpg.plot(label="传输速率", height=-1, width=-1) as status_plot:
                    dpg.add_plot_legend()
                    dpg.add_plot_axis(dpg.mvXAxis, label="时间", tag="status_x")
                    dpg.add_plot_axis(dpg.mvYAxis, label="速率", tag="status_y")
                    dpg.set_axis_limits("status_x", 0, 20)  # 0~20，queue需要21个点
                    dpg.set_axis_limits("status_y", 0, 120)
                dpg.bind_item_theme(status_plot, plot_theme)

            # 右侧 控制按钮 (固定宽度)
            with dpg.group():
                with dpg.child_window(width=200, height=-400):
                    dpg.add_text("控制", color=(40, 100, 180))
                    dpg.add_separator()

                    dpg.add_button(
                        label="开始采集",
                        tag="btn_start",
                        callback=begin_acquisition,
                        width=-1,
                        height=40,
                    )
                    dpg.bind_item_theme("btn_start", green_theme)

                    dpg.add_button(
                        label="停止采集",
                        tag="btn_stop",
                        callback=stop_acquisition,
                        width=-1,
                        height=40,
                        enabled=False,
                    )
                    dpg.bind_item_theme("btn_stop", disabled_theme)

                with dpg.child_window(width=200, height=-1, tag="console_window"):
                    # console
                    dpg.add_text("控制台输出", color=(40, 100, 180))
                    dpg.add_separator()
                    dpg.add_input_text(
                        tag="console_output",
                        multiline=True,
                        readonly=True,
                        height=-1,
                        width=-1,
                        tab_input=True,
                    )
                    dpg.bind_item_theme("console_output", input_text_theme)

    dpg.set_primary_window("main_window", True)

    # 创建按键状态覆盖层（亮色风格）
    with dpg.window(
        label="按键状态",
        tag="key_overlay",
        modal=True,
        show=False,
        no_title_bar=True,
        no_move=True,
        no_resize=True,
        no_close=True,
        pos=[300, 200],
        width=600,
        height=300,
    ):
        with dpg.theme() as overlay_theme:
            with dpg.theme_component(dpg.mvAll):
                # 半透明白色背景
                dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (255, 255, 255, 230))
                # 深色文字
                dpg.add_theme_color(dpg.mvThemeCol_Text, (40, 40, 50, 255))
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 100, 80)
                dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 12)
        dpg.bind_item_theme("key_overlay", overlay_theme)

        dpg.add_text(
            "按键：0",
            tag="key_value_text",
            wrap=0,
        )
        dpg.bind_item_font("key_value_text", large_font)


def ui_mainloop():
    # 定时更新
    while dpg.is_dearpygui_running():
        if is_collecting and stop_event.is_set():
            stop_acquisition()
            console_print("采集线程异常退出，请检查串口和录制目录")
        if is_collecting:
            update_plots()

        # 检查按键状态并更新覆盖层
        if key_value.value != 0:
            dpg.set_value("key_value_text", f"按键：{key_value.value}")
            if not dpg.is_item_shown("key_overlay"):
                dpg.show_item("key_overlay")
        else:
            if dpg.is_item_shown("key_overlay"):
                dpg.hide_item("key_overlay")

        dpg.render_dearpygui_frame()
        sleep(0.02)

    if is_collecting:
        stop_acquisition()
    dpg.destroy_context()


def main():
    global stop_event, key_value, allowed_ports
    parser = argparse.ArgumentParser(description="DeltaAX 500 B 桌面采集器")
    parser.add_argument("--port", action="append", required=True, help="只探测指定的串口，可重复")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--font", default=config.font_path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--gamepad", action="store_true")
    inputs.add_argument("--keyboard", action="store_true", help="使用全局键盘扫描码作为标签，默认关闭")
    args = parser.parse_args()
    if not Path(args.font).is_file():
        parser.error("请使用 --font 指定可读的中文字体")
    config.font_path = args.font
    config.data = args.out
    allowed_ports = set(args.port)
    mp.freeze_support()
    stop_event = mp.Event()
    key_value = mp.Value("i", 0)
    close_pad = use_gamepad(key_value) if args.gamepad else None
    if args.keyboard:
        use_keyboard(key_value)
    try:
        ui_setup()
        ui_mainloop()
    finally:
        if is_collecting:
            stop_acquisition()
        if close_pad:
            close_pad()


if __name__ == "__main__":
    main()
