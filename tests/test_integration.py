"""Offline hand-offs across the three source projects."""

import json
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from deltacsi import xcsi
from deltacsi.align import unpack
from deltacsi.bench import DEMO_ORDER
from deltacsi.cli import main
from deltacsi.windows import combine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.offline import generate, packet  # noqa: E402
from tools import csi_web  # noqa: E402


def test_cli(tmp_path):
    raw = tmp_path / "raw"
    generate(raw)
    aligned = tmp_path / "aligned"
    ds = tmp_path / "ds"
    main(["inspect", str(raw)])
    main(["unpack", str(raw), "--out", str(aligned), "--interp", "linear"])
    main(["windows", str(aligned), "--activity", "1", "--out", str(ds)])
    info = json.loads((aligned / "info.json").read_text(encoding="utf-8"))
    assert info["all_received"] == 394
    assert [i["file"] for i in info["devices"]] == [s + ".bin" for s in DEMO_ORDER]
    assert np.load(ds / "huge_data.npy").shape == (3, 3, 64, 484)
    assert np.load(ds / "huge_label.npy").tolist() == [[1, 1, 1]] * 3
    np.testing.assert_array_equal(np.load(ds / "start_seq.npy"), [0, 256, 320])


def test_combined_holdout(tmp_path):
    runs = [tmp_path / k for k in ("runA", "runB")]
    for i, p in enumerate(runs):
        p.mkdir()
        np.save(p / "huge_data.npy", np.full((2, 3, 64, 484), i * 10, np.int8))
        np.save(p / "huge_label.npy", np.array([[1, 1, i], [1, 2, i]]))
    dst = tmp_path / "joined"
    combine(runs, dst)
    np.testing.assert_array_equal(np.load(dst / "run_id.npy"), [0, 0, 1, 1])
    with pytest.raises(ValueError, match="distinct"):
        combine([runs[0], runs[0]], tmp_path / "bad")
    pytest.importorskip("torch")
    from deltacsi.learning.data import CSIDataConfig, create_dataloaders

    config = CSIDataConfig(
        data_path="huge_data.npy", label_path="huge_label.npy", holdout_run=1, use_augmentation=False
    )
    train, val, _ = create_dataloaders(config, base_path=dst)
    assert train.dataset.activity.tolist() == [0, 0]
    assert val.dataset.activity.tolist() == [1, 1]
    assert config.amp_mean == 0


def test_web_capture_reconnect(tmp_path):
    mac = "02:00:00:00:00:01"
    hub = csi_web.Hub(str(tmp_path), devices={"COM3": mac})
    with pytest.raises(ValueError, match="label"):
        hub.cmd_record("start", label=-5)
    hub.cmd_record("start", "synthetic", 537)
    run = Path(hub.rec_dir)
    rng = np.random.default_rng(7)
    for j in (1, 2):
        board = csi_web.Device("COM3", hub, mac)
        hub.devices["COM3"] = board
        _, h, iq = next(xcsi.Parser().feed(packet(j, 0, j, rng)))
        board.on_frame(h, iq)
        board.alive = False
        hub.devices.pop("COM3")
    hub.cmd_record("stop")
    info = unpack([run], tmp_path / "aligned")
    assert info["shape"] == [1, 2, 256]
    assert info["meta"]["devices"][mac]["frames"] == 2
    assert np.load(tmp_path / "aligned/labels.npy").tolist() == [537, 537]


def test_local_web_api(tmp_path):
    hub = csi_web.Hub(str(tmp_path), devices={})
    handler = csi_web.make_handler(hub, str(ROOT / "tools/csi_web.html"))
    with csi_web.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with http.open(base, timeout=3) as f:
                page = f.read()
                assert b"runLabel" in page and b"/*RX_SERIALS*/" not in page
                assert json.dumps(list(csi_web.LABELS)).encode() in page
            for cmd in [{"action": "start", "label": 537}, {"action": "stop"}]:
                with http.open(base + "/api/record", data=json.dumps(cmd).encode(), timeout=3) as f:
                    assert json.load(f) == {"ok": True}
            assert hub.rec_meta["deltacsi_label"] == 537
            assert "host" not in hub.rec_meta
        finally:
            server.shutdown()
            thread.join(timeout=3)
