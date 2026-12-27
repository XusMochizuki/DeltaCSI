"""Protocol fixtures use struct.pack independently of the numeric dtype definitions."""

import io
import struct
import threading
import zlib

import numpy as np
import pytest

from deltacsi import xcsi
from deltacsi.align import polar, unpack
from deltacsi.capture import Packets, capture, record
from deltacsi.recordings import HE_MASK, detect, read_recording
from deltacsi.windows import as_interleaved, windows


def test_gamepad_mappings():
    from deltacsi.desktop.gamepad_support import button_label

    assert button_label(1) == 1 and button_label(1, mini=True) == 0
    assert button_label(5) == 9 and button_label(5, mini=True) == 8
    assert button_label(12345, mini=True) is None


def delta(seq, label=537, kind="delta500", ts=None):
    base = struct.pack("<II", label, seq)
    if kind == "delta504":
        base += struct.pack("<I", seq)
    radio = bytes((2, 0, 211, 13)) if kind == "old528" else struct.pack("<bBBB", -45, 23, 24, 13)
    return (
        base
        + radio
        + struct.pack("<I", (seq * 500) & 0xFFFFFFFF if ts is None else ts)
        + bytes([253, 4]) * (256 if kind.endswith("528") else 242)
    )


def csi1(seq, width=228):
    return struct.pack("<4sHBBIBbBB", b"CSI1", width, 1, 0, seq * 500, 11, -55, 20, 21) + bytes(
        [253, 4]
    ) * (width // 2)


def xframe(seq, local=1):
    h = struct.pack(
        "<2sBBHHIII6sbbBBBBBbBbHHIHH",
        b"\xc5\x1a",
        1,
        48,
        512,
        0,
        local,
        seq,
        seq * 10,
        b"\x01" * 6,
        -53,
        -96,
        1,
        0,
        0,
        4,
        25,
        -2,
        0,
        36,
        90,
        2,
        0,
        0,
        0,
    )
    frame = h + bytes([253, 4]) * 256
    return frame + struct.pack("<I", zlib.crc32(frame))


@pytest.mark.parametrize("kind", ["delta500", "delta504", "delta528", "old528"])
def test_delta_layout(tmp_path, kind):
    src = tmp_path / "a.bin"
    raw = b"".join(delta(i, label=537, kind=kind) for i in range(130, 144))
    src.write_bytes(raw)
    assert detect(src) == kind
    rec = read_recording(src)
    assert rec.fields["rssi"][0] == -45
    assert rec.labels[0] == 537 and rec.complex_at(0)[0] == 4 - 3j
    assert rec.iq.shape[1] == (256 if kind.endswith("528") else 242)
    assert ("agc" in rec.fields) == (kind != "old528")
    del rec  # Release the read-only file mapping on Windows.
    src.write_bytes(raw + b"\x00")
    with pytest.raises(ValueError, match="trailing"):
        read_recording(src)
    assert read_recording(src, allow_tail=True).tail == 1


def test_deceptive_size_and_bad_copy(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"".join(delta(i) for i in range(132)))
    assert f.stat().st_size % 528 == 0 and detect(f) == "delta500"
    f.write_bytes(delta(1, kind="delta504") + delta(2, kind="delta504"))
    bad = bytearray(f.read_bytes())
    bad[8] ^= 1
    f.write_bytes(bad)
    with pytest.raises(ValueError, match="repeated"):
        read_recording(f, "delta504")


@pytest.mark.parametrize("width", [224, 228])
def test_mini_has_no_shared_clock(tmp_path, width):
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    a.write_bytes(
        b"".join(struct.pack("<i", label) + csi1(i, width) for i, label in enumerate([-1, 0, 0]))
    )
    b.write_bytes(a.read_bytes())
    r = read_recording(a)
    assert r.complex_at(0)[0] == -3 + 4j and r.counter == "frame_index"
    assert read_recording(a, mini_order="ir").complex_at(0)[0] == 4 - 3j
    with pytest.raises(ValueError, match="no shared"):
        unpack([a, b], tmp_path / "fail")
    out = tmp_path / "parsed"
    unpack([a], out)
    assert windows(out, tmp_path / "ds", size=2)["shape"] == (1, 1, 2, width)
    np.testing.assert_array_equal(np.load(tmp_path / "ds/window_label.npy"), [0])


@pytest.mark.parametrize("kind", ["delta500", "delta528", "mini244", "mini248", "xcsi"])
def test_stream_fragmentation(kind):
    if kind == "xcsi":
        packet = xframe(123)
        invalid = bytearray(packet)
        invalid[49] ^= 8
        transmitted = bytes(invalid) + packet
    elif kind.startswith("mini"):
        packet = csi1(123, int(kind[-3:]) - 20)
        transmitted = b"CSI1" + b"\0" * 244 + packet
    else:
        body = delta(123, kind=kind)[4:]
        head = b"[CSI]:" if kind == "delta500" else b"[CSI]"
        packet = body
        transmitted = head + body + b"badend" + head + body + b"[END]\n"
    wire = b"boot log\n" + transmitted
    for n in (1, 2, 17, 500, 2048):
        p = Packets(kind)
        frames = [frame for start in range(0, len(wire), n) for frame in p.feed(wire[start : start + n])]
        assert frames == [packet]
        assert p.rejected == 1


def test_xcsi_crc_and_gap(tmp_path):
    src = tmp_path / "C00102030405.bin"
    src.write_bytes(b"hello\n" + xframe(1) + xframe(2)[:-4] + b"oops" + xframe(3))
    r = read_recording(src)
    assert r.crc_errors == 1 and r.fields["fft_gain"][0] == -2
    assert r.complex_at(0)[0] == 4 - 3j
    out = tmp_path / "data"
    unpack([src], out, interp="linear")
    np.testing.assert_array_equal(np.load(out / "valid.npy"), [[1, 0, 1]])
    assert np.load(out / "csi.npy")[0, 1, 127] == pytest.approx(4 - 3j)
    assert np.isnan(np.load(out / "flags.npy")[0, 1])
    assert np.load(out / "tx_seq.npy").tolist() == [1, 2, 3]
    with pytest.raises(FileExistsError):
        unpack([src], out)
    p = xcsi.Parser()
    assert not list(p.feed(xframe(4)[:1]))
    assert next(p.feed(xframe(4)[1:]))[0] == "frame"


def test_alignment_match_and_conflict(tmp_path):
    files = [tmp_path / f"rx{i}.bin" for i in range(3)]
    for i, f in enumerate(files):
        f.write_bytes(
            b"".join(
                delta(seq, label=538 if seq == 12 and i == 2 else 537)
                for seq in range(9 + i, 80)
                if not (i == 1 and seq == 13)
            )
        )
    out = tmp_path / "run"
    info = unpack(files, out)
    assert info["all_received"] == 68 and info["range"] == [11, 79]
    assert info["label_conflicts"] == 1
    assert np.load(out / "labels.npy")[:3].tolist() == [537, -1, 537]
    csi = np.load(out / "csi.npy")
    assert np.isnan(csi[1, 2]).all() and np.isnan(csi[:, :, ~HE_MASK]).all()
    assert np.isfinite(csi[0, :, HE_MASK]).all()
    assert as_interleaved(csi[0, 0, HE_MASK]).tobytes() == delta(11)[16:]
    with pytest.raises(ValueError, match="overwrite"):
        windows(out, tmp_path / "no", label=537)
    win = tmp_path / "win"
    assert windows(out, win, step=1, activity=2)["shape"] == (3, 3, 64, 484)
    assert np.load(win / "start_seq.npy").tolist() == [14, 15, 16]
    assert np.load(win / "huge_label.npy").tolist() == [[1, 1, 2]] * 3


def test_windows_boundaries_full_labels_and_tail(tmp_path):
    src = tmp_path / "rx.bin"
    src.write_bytes(b"".join(delta(n, lab) for n, lab in enumerate([0, 537, 537, 537, 537, 551, 551])))
    out = tmp_path / "out"
    unpack([src], out)
    ds = tmp_path / "ds"
    windows(out, ds, size=2)
    assert np.load(ds / "window_label.npy").tolist() == [537, 537, 551]
    assert np.load(ds / "start_seq.npy").tolist() == [1, 3, 5]


def test_counter_wrap_and_reset(tmp_path):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"".join(delta(x) for x in [0xFFFFFFFE, 0xFFFFFFFF, 0, 1, 1, 2]))
    b.write_bytes(b"".join(delta(x) for x in [0, 1, 2]))
    info = unpack([a, b], tmp_path / "u", span="union")
    assert info["devices"][0]["duplicates"] == 1
    assert info["shape"] == [2, 5, 256]
    assert np.load(tmp_path / "u/valid.npy")[1].tolist() == [False, False, True, True, True]
    a.write_bytes(delta(123) + delta(0))
    with pytest.raises(ValueError, match="backwards"):
        read_recording(a, "delta500")
    a.write_bytes(delta(1) + delta(2_000_000, ts=700))
    with pytest.raises(ValueError, match="limit"):
        unpack([a], tmp_path / "huge", kind="delta500")


def test_unrelated_groups_and_empty_overlap(tmp_path):
    a = tmp_path / "CSI_100_1.bin"
    b = tmp_path / "CSI_101_2.bin"
    a.write_bytes(delta(1) + delta(2))
    b.write_bytes(delta(4) + delta(5))
    with pytest.raises(ValueError, match="different runs"):
        unpack([tmp_path], tmp_path / "out")
    with pytest.raises(ValueError, match="no overlap"):
        unpack([a, b], tmp_path / "out")
    assert unpack([tmp_path], tmp_path / "first", group="100")["shape"] == [1, 2, 256]


def test_polar_short_arc():
    a = np.exp(1j * np.deg2rad(179))
    assert polar(a, a.conjugate(), 0.5) == pytest.approx(-1)


def test_serial_commands_stop_and_disk_layout():
    stop = threading.Event()
    output = io.BytesIO()

    class Fake:
        in_waiting = 600
        commands = []

        def write(self, b):
            self.commands.append(b)

        def read(self, n):
            stop.set()
            return b"boot[CSI]:" + delta(69)[4:] + b"[END]\n"

    fake = Fake()
    assert record(fake, output, "delta500", stop, lambda: 537)["frames"] == 1
    assert fake.commands == [b"start\r", b"stop\r"]
    assert output.getvalue() == delta(69)


def test_bad_ports_rejected_before_open(tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        capture(["COM1", "com1"], tmp_path / "invalid", kind="xcsi", seconds=1)
