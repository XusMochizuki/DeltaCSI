"""DeltaAX v2 controls. Device probing is restricted to the ports chosen by the user."""

import sys
from pathlib import Path

data = Path("runs")
serial_cmd_stop = b"stop\r"
serial_cmd_get_id = b"getid\r"
serial_cmd_calibrate = b"cali\r"

font_path = {
    "win32": "C:/Windows/Fonts/simhei.ttf",
    "darwin": "/System/Library/Fonts/STHeiti Medium.ttc",
}.get(sys.platform, "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
