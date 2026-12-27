"""
CSI 数据处理模块

负责数据加载、预处理、划分、增强等操作
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from torch.utils.data import DataLoader


@dataclass
class CSIDataConfig:
    """CSI 数据配置"""

    # 数据路径
    data_path: str = "datasets/default/huge_data.npy"
    label_path: str = "datasets/default/huge_label.npy"

    # 数据参数
    seed: int = 42
    amp_mean: float | None = None
    amp_std: float | None = None
    seq_length: int = 64
    subcarrier_step: int = 12
    subcarrier_start: int = 0
    n_subcarriers_total: int = 242

    # 频域压缩模式：False=间隔采样, True=加载全量子载波（由模型内部压缩）
    use_full_subcarriers: bool = False

    # 坐标范围
    x_min: float = 1.0
    x_max: float = 3.0
    y_min: float = 1.0
    y_max: float = 4.0

    # 划分参数
    test_ratio: float = 0.2
    holdout_run: int | None = None
    split_by_location: bool = True  # 按 分层划分

    # 数据增强
    use_augmentation: bool = True
    aug_noise_std: float = 0.02
    aug_time_shift: int = 8
    aug_amp_scale: float = 0.1

    @property
    def n_subcarriers(self) -> int:
        if self.use_full_subcarriers:
            # 使用全量子载波
            return self.n_subcarriers_total
        return len(range(self.subcarrier_start, self.n_subcarriers_total, self.subcarrier_step))

    @property
    def n_amp_channels(self) -> int:
        """3 antennas × n_subcarriers"""
        return 3 * self.n_subcarriers

    @property
    def n_phase_channels(self) -> int:
        """2 phase differences × n_subcarriers"""
        return 2 * self.n_subcarriers

    @property
    def coord_range(self) -> Tuple[float, float, float, float]:
        return (self.x_min, self.x_max, self.y_min, self.y_max)


class CSIDataProcessor:
    """CSI 数据处理器"""

    def __init__(self, config: CSIDataConfig):
        self.config = config
        self.amp_mean: Optional[float] = None
        self.amp_std: Optional[float] = None

    def load_data(self, base_path: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray]:
        """加载原始数据"""
        if base_path is None:
            base_path = Path.cwd()

        data_path = base_path / self.config.data_path
        label_path = base_path / self.config.label_path

        data = np.load(data_path)
        labels = np.load(label_path)

        print(f"Loaded data: {data.shape}, labels: {labels.shape}")
        return data, labels

    def preprocess(
        self,
        raw_data: np.ndarray,
        raw_labels: np.ndarray,
        fit_normalization: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """
        预处理 CSI 数据

        Args:
            raw_data: (N, 3, 64, 484) int8 CSI values
            raw_labels: (N, 3) [x, y, type]
            fit_normalization: 是否计算归一化参数

        Returns:
            amp: (N, T, C) amplitude features
            phase: (N, T, C) phase features
            labels: dict with detection, activity, localization
        """
        cfg = self.config

        expected = (3, cfg.seq_length, 2 * cfg.n_subcarriers_total)
        if raw_data.shape[1:] != expected or raw_data.dtype not in (np.int8, np.uint8):
            raise ValueError(
                f"expected byte array [N,{expected}], got {raw_data.shape} {raw_data.dtype}"
            )
        if raw_labels.shape != (len(raw_data), 3) or not np.isin(raw_labels[:, 2], [0, 1, 2]).all():
            raise ValueError("expected [N,3] labels: x, y, activity 0/1/2")
        if cfg.subcarrier_step < 1 or not 0 <= cfg.subcarrier_start < cfg.n_subcarriers_total:
            raise ValueError("invalid subcarrier range")
        # Convert int8 to float
        data_float = raw_data.view(np.int8).astype(np.float32)

        # Extract real and imaginary parts
        # Layout: [img, real, img, real, ...]
        img = data_float[..., 0::2]  # (N, 3, 64, 242)
        real = data_float[..., 1::2]  # (N, 3, 64, 242)

        # Compute amplitude
        amp = np.sqrt(real**2 + img**2)  # (N, 3, 64, 242)

        # Compute phase difference between antennas
        z = (real + 1j * img).astype(np.complex64)  # (N, 3, 64, 242)
        pd_01 = np.angle(z[:, 0, :, :] * np.conj(z[:, 1, :, :]))  # (N, 64, 242)
        pd_02 = np.angle(z[:, 0, :, :] * np.conj(z[:, 2, :, :]))  # (N, 64, 242)
        phase_diff = np.stack([pd_01, pd_02], axis=1).astype(np.float32)  # (N, 2, 64, 242)

        # Subcarrier downsampling (如果使用全量子载波则跳过)
        sc_start = cfg.subcarrier_start
        sc_step = cfg.subcarrier_step

        if not cfg.use_full_subcarriers:
            amp = amp[..., sc_start::sc_step]  # (N, 3, 64, n_sub)
            phase_diff = phase_diff[..., sc_start::sc_step]  # (N, 2, 64, n_sub)

        # Reshape for model input: (N, T, C)
        amp = amp.transpose(0, 2, 1, 3).reshape(amp.shape[0], cfg.seq_length, -1)
        phase_diff = phase_diff.transpose(0, 2, 1, 3).reshape(phase_diff.shape[0], cfg.seq_length, -1)

        # Normalize amplitude (z-score)
        if fit_normalization:
            self.amp_mean = amp.mean()
            self.amp_std = amp.std()

        if self.amp_mean is not None and self.amp_std is not None:
            amp = (amp - self.amp_mean) / (self.amp_std + 1e-8)

        # Normalize phase to [-1, 1]
        phase_diff = phase_diff / np.pi

        # Legacy contract: 0 is absent. Use the occupied-only study for stationary people.
        has_target = (raw_labels[:, 2] > 0).astype(np.int64)
        activity = raw_labels[:, 2].astype(np.int64)

        # Normalize coordinates to [0, 1]
        coords = raw_labels[:, :2].astype(np.float32)
        coords_norm = coords.copy()
        coords_norm[:, 0] = (coords[:, 0] - cfg.x_min) / (cfg.x_max - cfg.x_min)
        coords_norm[:, 1] = (coords[:, 1] - cfg.y_min) / (cfg.y_max - cfg.y_min)

        labels = {
            "detection": has_target,
            "activity": activity,
            "localization": coords_norm,
            "coords_original": coords,  # 保留原始坐标用于评估
        }

        return amp.astype(np.float32), phase_diff.astype(np.float32), labels

    def augment(
        self,
        amp: np.ndarray,
        phase: np.ndarray,
        labels: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """
        数据增强

        Args:
            amp: (N, T, C)
            phase: (N, T, C)
            labels: labels dict

        Returns:
            Augmented data (2N samples)
        """
        if not self.config.use_augmentation:
            return amp, phase, labels

        N, T, C_amp = amp.shape
        _, _, C_phase = phase.shape

        # Generate augmented samples
        aug_amp = amp.copy()
        aug_phase = phase.copy()

        # Gaussian noise
        noise_amp = np.random.randn(N, T, C_amp).astype(np.float32) * self.config.aug_noise_std
        noise_phase = np.random.randn(N, T, C_phase).astype(np.float32) * self.config.aug_noise_std * 0.5

        aug_amp = aug_amp + noise_amp
        aug_phase = aug_phase + noise_phase

        # Time shift
        shift = np.random.randint(-self.config.aug_time_shift, self.config.aug_time_shift + 1)
        if shift > 0:
            aug_amp = np.concatenate(
                [np.zeros((N, shift, C_amp), dtype=np.float32), aug_amp[:, :-shift]], axis=1
            )
            aug_phase = np.concatenate(
                [np.zeros((N, shift, C_phase), dtype=np.float32), aug_phase[:, :-shift]], axis=1
            )
        elif shift < 0:
            aug_amp = np.concatenate(
                [aug_amp[:, -shift:], np.zeros((N, -shift, C_amp), dtype=np.float32)], axis=1
            )
            aug_phase = np.concatenate(
                [aug_phase[:, -shift:], np.zeros((N, -shift, C_phase), dtype=np.float32)], axis=1
            )

        # Amplitude scaling
        scale = 1.0 + np.random.uniform(-self.config.aug_amp_scale, self.config.aug_amp_scale)
        aug_amp = aug_amp * scale

        # Concatenate
        amp_out = np.concatenate([amp, aug_amp], axis=0)
        phase_out = np.concatenate([phase, aug_phase], axis=0)
        labels_out = {k: np.concatenate([v, v], axis=0) for k, v in labels.items()}

        return amp_out, phase_out, labels_out

    def split_data(
        self,
        labels: np.ndarray,
        processed_labels: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        划分训练/测试集

        Args:
            labels: 原始标签 (N, 3) [x, y, type]
            processed_labels: 处理后的标签字典

        Returns:
            train_idx, test_idx
        """
        cfg = self.config

        if cfg.split_by_location:
            # 按 (x, y, type) 分层划分
            train_idx, test_idx = [], []

            for x in np.unique(labels[:, 0]):
                for y in np.unique(labels[:, 1]):
                    for t in np.unique(labels[:, 2]):
                        idx = np.where((labels[:, 0] == x) & (labels[:, 1] == y) & (labels[:, 2] == t))[
                            0
                        ]
                        if len(idx) == 0:
                            continue
                        n_test = max(1, int(len(idx) * cfg.test_ratio))
                        train_idx.extend(idx[:-n_test])
                        test_idx.extend(idx[-n_test:])

            return np.array(train_idx), np.array(test_idx)
        else:
            # 随机划分
            N = len(labels)
            indices = np.random.permutation(N)
            n_test = int(N * cfg.test_ratio)
            return indices[n_test:], indices[:n_test]


class CSIDataset:
    """PyTorch Dataset for CSI data"""

    def __init__(
        self,
        amp: np.ndarray,
        phase: np.ndarray,
        labels: Dict[str, np.ndarray],
        use_phase: bool = True,
    ):
        import torch

        self.amp = torch.tensor(amp)
        self.phase = torch.tensor(phase) if use_phase else None
        self.detection = torch.tensor(labels["detection"])
        self.activity = torch.tensor(labels["activity"])
        self.localization = torch.tensor(labels["localization"])
        self.use_phase = use_phase

    def __len__(self):
        return len(self.amp)

    def __getitem__(self, idx):
        item = {
            "amp": self.amp[idx],
            "detection": self.detection[idx],
            "activity": self.activity[idx],
            "localization": self.localization[idx],
        }
        if self.use_phase:
            item["phase"] = self.phase[idx]
        return item


def create_dataloaders(
    config: CSIDataConfig,
    batch_size: int = 32,
    use_phase: bool = True,
    augment_train: bool = True,
    base_path: Optional[Path] = None,
) -> Tuple["DataLoader", "DataLoader", CSIDataConfig]:
    """
    创建数据加载器的便捷函数

    Returns:
        train_dl, test_dl, config
    """

    processor = CSIDataProcessor(config)

    # Load and preprocess
    raw_data, raw_labels = processor.load_data(base_path)

    if raw_labels.shape != (len(raw_data), 3) or not np.isfinite(raw_labels).all():
        raise ValueError("expected matching [N,3] numeric labels (x, y, activity)")
    if config.holdout_run is None:
        train_idx, test_idx = processor.split_data(raw_labels, {})
    else:
        ids_path = ((base_path or Path.cwd()) / config.data_path).with_name("run_id.npy")
        groups = np.load(ids_path, allow_pickle=False)
        if groups.shape != (len(raw_data),):
            raise ValueError("run_id.npy does not match window count")
        train_idx = np.flatnonzero(groups != config.holdout_run)
        test_idx = np.flatnonzero(groups == config.holdout_run)
    return loaders_for_split(
        processor, raw_data, raw_labels, train_idx, test_idx, batch_size, use_phase, augment_train
    )


def loaders_for_split(
    processor, raw_data, raw_labels, train_idx, test_idx, batch_size, use_phase, augment_train
):
    """Fit statistics on training frames only, then apply to validation."""
    from torch.utils.data import DataLoader

    config = processor.config
    if not len(train_idx) or not len(test_idx):
        raise ValueError("empty training/validation split; provide multiple windows per class")
    amp, phase, labels = processor.preprocess(raw_data[train_idx], raw_labels[train_idx])
    val_amp, val_phase, val_labels = processor.preprocess(
        raw_data[test_idx], raw_labels[test_idx], fit_normalization=False
    )
    config.amp_mean = float(processor.amp_mean)
    config.amp_std = float(processor.amp_std)
    if augment_train and config.use_augmentation:
        amp, phase, labels = processor.augment(amp, phase, labels)
    train_ds = CSIDataset(amp, phase, labels, use_phase)
    test_ds = CSIDataset(val_amp, val_phase, val_labels, use_phase)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_dl, test_dl, config
