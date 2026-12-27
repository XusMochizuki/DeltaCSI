"""Original Xcsi CLI, using the common DeltaCSI alignment implementation."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deltacsi.align import unpack  # noqa: E402
from deltacsi.recordings import inputs  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--interp", choices=("none", "linear"), default="linear")
    parser.add_argument("--span", choices=("common", "union"), default="common")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.run / "npy"
    try:
        paths = [p for p in inputs([args.run]) if len(p.stem) == 12 and p.stat().st_size]
        if not paths:
            parser.error("no non-empty <MAC>.bin files found")
        info = unpack(
            paths, out, kind="xcsi", span=args.span, interp=args.interp, max_gap=None, allow_tail=True
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{info['shape']} — all received {info['all_received']} -> {out}")


if __name__ == "__main__":
    main()
