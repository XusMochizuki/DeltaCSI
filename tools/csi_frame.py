"""Compatibility entry for Xcsi scripts; decoder lives in deltacsi.xcsi."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deltacsi.xcsi import *  # noqa: F403, E402
from deltacsi.xcsi import main  # noqa: E402

if __name__ == "__main__":
    main()
