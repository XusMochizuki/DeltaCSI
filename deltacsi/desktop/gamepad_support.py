import multiprocessing as mp

key_remap = {
    1: 1,  # A
    3: 2,  # B
    2: 3,  # X
    0: 4,  # Y
    16: 5,  # RB
    18: 6,  # ZR
    6: 7,  # Plus
    7: 8,  # Right Stick Press
    5: 9,  # Home
}


def button_label(button, mini=False):
    """DeltaAX reserves zero for idle. Mini's first valid label is zero."""
    if button in key_remap:
        return key_remap[button] - int(mini)
    return None


def _gamepad_worker(mp_kv, mini, stop):
    import pygame

    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() > 0:
        joystick = pygame.joystick.Joystick(0)
        joystick.init()
        joystick_name = joystick.get_name()
        print(f"使用手柄[0]: {joystick_name}")
    else:
        print("未检测到手柄")
        return

    idle = -1 if mini else 0

    def key_down(key):
        key = button_label(key, mini)
        if key is None:
            return

        if mp_kv is not None and mp_kv.value == idle:
            print(f"手柄按下: {key}", end="\r")
            with mp_kv.get_lock():
                mp_kv.value = key

    def key_up(key):
        key = button_label(key, mini)
        if key is None:
            return

        if mp_kv is not None and mp_kv.value == key:
            print(f"手柄释放: {key}", end="\r")
            with mp_kv.get_lock():
                mp_kv.value = idle

    pygame.event.set_blocked(pygame.JOYAXISMOTION)  # 阻止摇杆事件
    running = True
    limit = pygame.time.Clock()
    while running and not stop.is_set():
        limit.tick(120)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.JOYBUTTONDOWN:
                key_down(event.button)
            if event.type == pygame.JOYBUTTONUP:
                key_up(event.button)


def use_gamepad(mp_kv, mini=False):
    """
    使用pygame库支持手柄输入
    Args:
        mp_kv: multiprocessing.Value，用于存储手柄按键状态
    """
    stop = mp.Event()
    proc = mp.Process(target=_gamepad_worker, args=(mp_kv, mini, stop), daemon=True)
    proc.start()

    def close():
        stop.set()
        proc.join(timeout=2)

    return close
