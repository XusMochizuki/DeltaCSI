"""Training smoke tests. No checkpoints or recordings required."""

import numpy as np
import pytest

from deltacsi.learning.data import CSIDataConfig, CSIDataProcessor


def test_layout_and_train_normalization():
    cfg = CSIDataConfig()
    p = CSIDataProcessor(cfg)
    raw = np.zeros((3, 3, 64, 484), np.int8)
    raw[0, :, :, 0::2] = 3
    raw[0, :, :, 1::2] = 4
    raw[2] = 80
    y = np.array([[1, 2, 0], [2, 1, 1], [3, 4, 2]])
    amp, phase, labels = p.preprocess(raw[:2], y[:2])
    assert amp.shape == (2, 64, 63) and phase.shape == (2, 64, 42)
    assert labels["detection"].tolist() == [0, 1]
    assert p.amp_mean == 2.5
    assert p.preprocess(raw[2:], y[2:], fit_normalization=False)[0].mean() > 10
    assert p.amp_mean == 2.5
    with pytest.raises(ValueError, match="byte array"):
        p.preprocess(raw[:, :2], y)


@pytest.mark.parametrize("model", ["cascade", "wscp", "cascade_v2", "wscp_v2"])
def test_run_model(model):
    torch = pytest.importorskip("torch")
    from deltacsi.learning.train import create_model

    torch.set_num_threads(2)
    cfg = CSIDataConfig()
    net = create_model(model, cfg, freq_compress=False)
    net.eval()
    with torch.no_grad():
        inputs = {"amp": torch.randn(3, 64, 63), "phase": torch.randn(3, 64, 42)}
        predictions = net.get_predictions(net(inputs))
    assert predictions["localization"].shape == (3, 2)
    assert np.isfinite(predictions["localization"]).all()
    assert predictions["activity"].shape == (3,)


def test_split_and_folds(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from deltacsi.learning.data import create_dataloaders
    from deltacsi.learning.train_cv import create_dataloaders_cv

    a = np.zeros((18, 3, 64, 484), np.int8)
    a[[5, 11, 17]] = 80
    y = np.repeat([[1, 1, 1], [1, 2, 0], [3, 4, 2]], 6, axis=0)
    np.save(tmp_path / "x.npy", a)
    np.save(tmp_path / "y.npy", y)
    cfg = CSIDataConfig(data_path="x.npy", label_path="y.npy", use_augmentation=False)
    train, val, _ = create_dataloaders(cfg, base_path=tmp_path)
    assert len(train.dataset) == 15 and len(val.dataset) == 3
    assert cfg.amp_mean == 0
    train, val, _ = create_dataloaders_cv(cfg, fold=0, n_splits=3, base_path=tmp_path)
    assert len(train.dataset) == 12 and len(val.dataset) == 6
