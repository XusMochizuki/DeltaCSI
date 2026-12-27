"""Generate one reproducible three-receiver HE20 session. No serial ports are opened."""

import argparse
import json
import struct
import zlib
from pathlib import Path

import numpy as np

from deltacsi import xcsi
from deltacsi.bench import DEMO_ORDER
from deltacsi.recordings import HE_MASK, HE_TONES


def packet(seq, rx, frame, rng):
    # Coherent motion and an independent board offset. This is not RF calibration data.
    k = HE_TONES.astype(float)
    phase = 0.025 * k * rx + 0.006 * k + 0.17 * np.sin(seq / 22 + rx * 0.42)
    amp = 27 + rx * 9 + 7 * np.cos(k / 24 + seq / 52) + 2 * np.sin(seq / 8) + rng.normal(size=k.size)
    z = np.where(HE_MASK, amp * np.exp(1j * phase), 0)
    iq = np.rint(np.column_stack((z.imag, z.real))).astype("i1").tobytes()
    h = struct.pack(
        xcsi.HDR_FMT,
        xcsi.MAGIC,
        1,
        48,
        len(iq),
        0,
        frame,
        seq,
        seq * 10000 + rx * 100,
        b"\x02\0\0\0\0\xf0",
        -40 - rx * 3,
        -95,
        1,
        0,
        0,
        4,
        30 + rx,
        23,
        0,
        32,
        100,
        seq,
        0,
        0,
        0,
    )
    return h + iq + struct.pack("<I", zlib.crc32(h + iq))


def generate(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(7)
    for rx, mac in enumerate(DEMO_ORDER):
        count = 0
        with (out / f"{mac}.bin").open("xb") as stream:
            for seq in range(400):
                if seq in ({82, 88}, {141, 142, 143}, {231})[rx]:
                    continue
                stream.write(packet(seq, rx, count, rng))
                count += 1
    (out / "meta.json").write_text(
        json.dumps({"synthetic": True, "deltacsi_label": 537}), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    generate(parser.parse_args().out)
