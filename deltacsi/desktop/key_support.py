import threading


def __keyboard_support(mp_kv):
    import keyboard

    print("键盘监听已启动")

    def on_keyboard_event(event):
        key_code = event.scan_code

        if event.event_type == keyboard.KEY_DOWN:
            if mp_kv is not None and mp_kv.value == 0:
                with mp_kv.get_lock():
                    mp_kv.value = key_code

        elif event.event_type == keyboard.KEY_UP:
            if mp_kv is not None and mp_kv.value == key_code:
                with mp_kv.get_lock():
                    mp_kv.value = 0

    keyboard.hook(on_keyboard_event)

    # 保持线程运行
    keyboard.wait()


def use_keyboard(mp_kv=None):
    """
    使用keyboard库支持键盘输入
    Args:
        mp_kv: multiprocessing.Value，用于存储键盘按键状态，如果留空，将会打印到控制台
    """
    thread = threading.Thread(target=__keyboard_support, args=(mp_kv,), daemon=True)
    thread.start()
