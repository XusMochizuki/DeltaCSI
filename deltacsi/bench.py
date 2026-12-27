"""Map USB serials to antenna positions. A checkout may have a private bench.json."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

DEFAULT_FILE = Path(__file__).resolve().parents[1] / "research" / "repro" / "bench.json"
DEMO_RX = tuple(f"02:00:00:00:00:{i:02X}" for i in range(1, 4))
DEMO_TX = "02:00:00:00:00:F0"
DEMO_ORDER = tuple(sn.replace(":", "") for sn in DEMO_RX)


def read_bench(path: Path) -> tuple[str, dict[str, str]]:
    """Return a transmitter and ordered receivers. Reject duplicate identifiers and labels."""
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    rx = raw.get("rx")
    if not isinstance(rx, list) or not rx:
        raise ValueError("bench.json requires an ordered list of receivers")
    serials = [str(x).upper() for x in [raw.get("tx"), *rx]]
    if any(not re.fullmatch(r"(?:[A-F0-9]{2}:){5}[A-F0-9]{2}", x) for x in serials):
        raise ValueError("expected colon-separated USB serials in bench.json")
    if len(set(serials)) != len(serials):
        raise ValueError("duplicate USB serial in bench.json")
    names = {sn.upper(): str(name) for sn, name in raw.get("names", {}).items()}
    labels = {sn: names.get(sn, f"RX{i}") for i, sn in enumerate(serials[1:])}
    if len(set(labels.values())) != len(labels) or "TX" in labels.values():
        raise ValueError("duplicate or reserved receiver name in bench.json")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", name) for name in labels.values()):
        raise ValueError("use short alphanumeric receiver names, e.g. A B C")
    return serials[0], labels


def configured_bench():
    if path := os.getenv("DELTACSI_BENCH"):
        return read_bench(Path(path))
    if DEFAULT_FILE.is_file():
        return read_bench(DEFAULT_FILE)
    return DEMO_TX, dict(zip(DEMO_RX, "ABC", strict=True))


TX_MAC, LABELS = configured_bench()
ORDER = tuple(sn.replace(":", "") for sn in LABELS)
BOARD_NAMES = tuple(LABELS.values())
