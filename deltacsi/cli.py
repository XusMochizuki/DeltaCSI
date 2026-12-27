"""DeltaCSI command line. Optional GUI/ML packages are never imported by the core commands."""

import argparse
import json
from pathlib import Path

from .align import unpack
from .capture import WIRE, capture
from .recordings import KINDS, group_id, inputs, read_recording
from .windows import combine, windows


def reader_options(p):
    p.add_argument("paths", type=Path, nargs="+", help="one directory or ordered .bin files")
    p.add_argument("--format", dest="kind", choices=KINDS, default="auto")
    p.add_argument("--group", help="timestamp in CSI_<timestamp>_<device>.bin")
    p.add_argument("--allow-tail", action="store_true", help="report and ignore incomplete last record")
    p.add_argument(
        "--mini-order",
        choices=["ri", "ir"],
        default="ri",
        help="CSI1 only: ri=real,imag or ir=imag,real",
    )


def build_parser():
    p = argparse.ArgumentParser(
        prog="deltacsi", description="ESP32 CSI | Capture, align, inspect and segment"
    )
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture", help="record explicit serial ports into a fresh run")
    c.add_argument("--port", dest="ports", action="append", required=True)
    c.add_argument("--protocol", dest="kind", choices=WIRE, required=True)
    c.add_argument("--seconds", type=float, required=True)
    labeling = c.add_mutually_exclusive_group()
    labeling.add_argument("--label", type=int)
    labeling.add_argument(
        "--gamepad", action="store_true", help="DeltaAX or CSI1 with the desktop extra"
    )
    c.add_argument("--out", type=Path, required=True)
    reader_options(
        sub.add_parser("inspect", help="read-only scan with packet counts and sequence range")
    )
    u = sub.add_parser("unpack", help="align a single run on the common packet sequence")
    reader_options(u)
    u.add_argument("--out", type=Path, required=True)
    u.add_argument("--span", choices=["common", "union"], default="common")
    u.add_argument("--interp", choices=["linear", "none"], default="none")
    u.add_argument("--max-gap", type=int, default=10, help="max internal interpolated gap, in packets")
    u.add_argument("--max-frames", type=int, default=500000)
    w = sub.add_parser("windows", help="export supervised windows from unpacked .npy arrays")
    w.add_argument("source", type=Path)
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--size", type=int, default=64)
    w.add_argument("--step", type=int)
    w.add_argument(
        "--activity", type=int, choices=[0, 1, 2], help="map Analyzer position codes to x,y,activity"
    )
    w.add_argument("--label", type=int, help="constant for an unlabelled run")
    w.add_argument("--include-zero", action="store_true")
    w.add_argument(
        "--min-valid", type=float, default=1.0, help="minimum real-frame fraction on each receiver"
    )
    m = sub.add_parser("combine", help="join Analyzer datasets and preserve a run ID per window")
    m.add_argument("sources", nargs="+", type=Path)
    m.add_argument("--out", type=Path, required=True)
    return p


def main(argv=None):
    parser = build_parser()
    kwargs = vars(parser.parse_args(argv))
    command = kwargs.pop("command")
    try:
        if command == "inspect":
            files = inputs(kwargs.pop("paths"), kwargs.pop("group"))
            invalid = 0
            for path in files:
                try:
                    r = read_recording(path, **kwargs)
                    print(
                        f"{path.name}  {r.kind}  n={len(r.seq)}  {r.counter}={r.seq[0]}..{r.seq[-1]}  "
                        f"dup={r.duplicates}  crc={r.crc_errors}  tail={r.tail}  group={group_id(path) or '-'}"
                    )
                except (OSError, ValueError) as exc:
                    invalid += 1
                    print(f"SKIP {exc}")
            if invalid:
                parser.error(f"{invalid} unreadable or empty file(s)")
            return
        result = {"capture": capture, "unpack": unpack, "windows": windows, "combine": combine}[command](
            **kwargs
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
