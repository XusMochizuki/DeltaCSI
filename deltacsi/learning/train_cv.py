"""
支持交叉验证的训练脚本
"""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import CSIDataConfig, CSIDataProcessor, loaders_for_split
from .framework import Tester, Trainer, TrainingConfig
from .models_cascade import create_cascade_csi


def create_dataloaders_cv(
    config: CSIDataConfig,
    fold: int,
    n_splits: int = 5,
    batch_size: int = 32,
    use_phase: bool = True,
    augment_train: bool = True,
    base_path: Optional[Path] = None,
) -> tuple["DataLoader", "DataLoader", CSIDataConfig]:
    """
    创建交叉验证数据加载器的便捷函数

    Args:
        config: 数据配置
        fold: 当前折 (0 to n_splits-1)
        n_splits: 总折数
        batch_size: 批次大小
        use_phase: 是否使用相位特征
        augment_train: 是否对训练数据进行增强
        base_path: 基础路径

    Returns:
        train_dl, val_dl, config
    """

    processor = CSIDataProcessor(config)

    # 加载数据
    raw_data, raw_labels = processor.load_data(base_path)

    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.seed)
    train_idx, val_idx = list(skf.split(np.arange(len(raw_labels)), raw_labels[:, 2]))[fold]
    return loaders_for_split(
        processor, raw_data, raw_labels, train_idx, val_idx, batch_size, use_phase, augment_train
    )


def train_cascade_cv(
    fold: int,
    n_splits: int = 5,
    data_path: str = "datasets/default/huge_data.npy",
    label_path: str = "datasets/default/huge_label.npy",
    subcarrier_step: int = 12,
    use_full_subcarriers: bool = False,
    use_phase: bool = True,
    use_augmentation: bool = True,
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 15,
    seed: int = 42,
    output_dir: Optional[str] = None,
    freq_compress: bool = False,
    freq_kernel: int = 15,
    freq_reduction: int = 12,
    freq_mode: str = "learnable",
    base_path: Optional[Path] = None,
    verbose: bool = True,
):
    """
    使用交叉验证训练 Cascade V1 模型
    """

    # 设置随机种子
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 数据配置
    data_config = CSIDataConfig(
        data_path=data_path,
        label_path=label_path,
        subcarrier_step=subcarrier_step,
        use_full_subcarriers=use_full_subcarriers,
        use_augmentation=use_augmentation,
        seed=seed,
    )

    # 创建交叉验证数据加载器
    train_dl, val_dl, data_config = create_dataloaders_cv(
        data_config,
        fold=fold,
        n_splits=n_splits,
        batch_size=batch_size,
        use_phase=use_phase,
        augment_train=use_augmentation,
        base_path=base_path,
    )

    # 创建模型
    model = create_cascade_csi(
        amp_channels=data_config.n_amp_channels,
        phase_channels=data_config.n_phase_channels if use_phase else None,
        use_phase=use_phase,
        coord_range=data_config.coord_range,
        freq_compress=freq_compress,
        freq_kernel=freq_kernel,
        freq_reduction=freq_reduction,
        freq_mode=freq_mode,
    )

    # 训练配置
    training_config = TrainingConfig(
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        patience=patience,
        output_dir=str(Path(output_dir or "outputs") / f"fold{fold}"),
        batch_size=batch_size,
        seed=seed,
    )

    # 创建训练器
    trainer = Trainer(model, training_config, data_config)

    # 训练
    print(f"{'=' * 60}")
    print(f"Training Cascade V1 (Cross-validation Fold {fold + 1}/{n_splits})")
    print(f"{'=' * 60}")
    print(f"Subcarrier step: {subcarrier_step}")
    print(f"Use phase: {use_phase}")
    print(f"Frequency compression: {freq_compress}")
    if freq_compress:
        print(f"  Kernel: {freq_kernel}, Reduction: {freq_reduction}, Mode: {freq_mode}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Epochs: {epochs}")
    print()

    trainer.train(train_dl, val_dl, verbose=verbose)

    # 测试（在验证集上）
    tester = Tester(model, data_config)
    results = tester.evaluate(val_dl)

    return results


def main():
    parser = argparse.ArgumentParser(description="Train Cascade V1 model with cross-validation")
    parser.add_argument(
        "--model", type=str, default="cascade", choices=["cascade"], help="Model to train"
    )
    parser.add_argument(
        "--data-path", type=str, default="datasets/default/huge_data.npy", help="Path to CSI data (.npy)"
    )
    parser.add_argument(
        "--label-path", type=str, default="datasets/default/huge_label.npy", help="Path to labels (.npy)"
    )
    parser.add_argument(
        "--subcarrier-step", type=int, default=12, help="Subcarrier sampling step (e.g., 12)"
    )
    parser.add_argument(
        "--full-subcarriers", action="store_true", help="Load all subcarriers (for freq compress)"
    )
    parser.add_argument("--no-phase", action="store_true", help="Disable phase features")
    parser.add_argument("--no-aug", action="store_true", help="Disable data augmentation")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=str, default="outputs", help="Output directory")
    parser.add_argument(
        "--freq-compress", action="store_true", help="Use frequency compression instead of subsampling"
    )
    parser.add_argument("--freq-kernel", type=int, default=15, help="Frequency compression kernel size")
    parser.add_argument(
        "--freq-reduction", type=int, default=12, help="Frequency compression reduction factor"
    )
    parser.add_argument(
        "--freq-mode",
        type=str,
        default="learnable",
        choices=["learnable", "stride"],
        help="Frequency compression mode",
    )
    parser.add_argument(
        "--cross-validation", type=int, default=0, help="Cross-validation fold (0 to n_splits-1)"
    )
    parser.add_argument("--n-splits", type=int, default=5, help="Number of cross-validation splits")
    parser.add_argument("--verbose", action="store_true", help="Print verbose information")

    args = parser.parse_args()
    print("Legacy labels: activity 0 means absent. For occupied stationary data see research/ablation/holdout.py.")

    # 确保输出目录存在
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 训练
    results = train_cascade_cv(
        fold=args.cross_validation,
        n_splits=args.n_splits,
        data_path=args.data_path,
        label_path=args.label_path,
        subcarrier_step=args.subcarrier_step,
        use_full_subcarriers=args.full_subcarriers,
        use_phase=not args.no_phase,
        use_augmentation=not args.no_aug,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
        output_dir=args.output,
        freq_compress=args.freq_compress,
        freq_kernel=args.freq_kernel,
        freq_reduction=args.freq_reduction,
        freq_mode=args.freq_mode,
        base_path=Path.cwd(),
        verbose=args.verbose,
    )

    # 保存结果
    result_file = output_dir / f"results_fold{args.cross_validation}.txt"
    with open(result_file, "w") as f:
        f.write(str(results))

    print(f"Results saved to: {result_file}")


if __name__ == "__main__":
    main()
