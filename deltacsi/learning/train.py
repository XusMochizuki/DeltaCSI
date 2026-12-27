"""
统一训练入口

支持不同模型的训练和测试
"""

import argparse
from pathlib import Path
from typing import Optional

import torch

from .data import CSIDataConfig, create_dataloaders
from .framework import Tester, Trainer, TrainingConfig
from .models_cascade import CascadeCSIConfig, create_cascade_csi
from .models_optimized import create_cascade_v2, create_wscp_v2
from .models_wscp import WSCPNetConfig, create_wscpnet

# ============================================================================
# 模型注册表
# ============================================================================

MODEL_REGISTRY = {
    "wscp": {
        "create_fn": create_wscpnet,
        "config_cls": WSCPNetConfig,
    },
    "cascade": {
        "create_fn": create_cascade_csi,
        "config_cls": CascadeCSIConfig,
    },
    "wscp_v2": {
        "create_fn": create_wscp_v2,
        "config_cls": None,
    },
    "cascade_v2": {
        "create_fn": create_cascade_v2,
        "config_cls": None,
    },
}


def create_model(
    model_name: str,
    data_config: CSIDataConfig,
    use_phase: bool = True,
    use_transformer: bool = False,
    **model_kwargs,
):
    """
    创建模型

    Args:
        model_name: 模型名称 ('wscp', 'cascade', 'wscp_v2', 'cascade_v2')
        data_config: 数据配置
        use_phase: 是否使用相位特征
        use_transformer: 是否使用 Transformer 编码器 (仅 WSCP-Net)
        **model_kwargs: 额外的模型参数

    Returns:
        model
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_REGISTRY.keys())}")

    entry = MODEL_REGISTRY[model_name]
    create_fn = entry["create_fn"]

    # 根据模型类型处理参数
    if model_name == "wscp":
        valid_keys = {
            "feature_dim",
            "hidden_dim",
            "num_activities",
            "num_heads",
            "num_lstm_layers",
            "dropout",
            "det_weight",
            "act_weight",
            "loc_weight",
        }
        filtered_kwargs = {k: v for k, v in model_kwargs.items() if k in valid_keys}
        return create_fn(
            input_channels=data_config.n_amp_channels,
            phase_channels=data_config.n_phase_channels if use_phase else None,
            use_phase=use_phase,
            use_transformer=use_transformer,
            coord_range=data_config.coord_range,
            **filtered_kwargs,
        )
    elif model_name == "cascade":
        valid_keys = {
            "shared_hidden",
            "det_hidden",
            "loc_hidden",
            "loc_num_heads",
            "loc_num_lstm_layers",
            "det_num_classes",
            "det_weight",
            "loc_weight",
            "freq_compress",
            "freq_kernel",
            "freq_reduction",
            "freq_mode",
            "use_attention",
            "use_tcbn",
        }
        filtered_kwargs = {k: v for k, v in model_kwargs.items() if k in valid_keys}
        if "hidden_dim" in model_kwargs:
            filtered_kwargs["det_hidden"] = model_kwargs["hidden_dim"]
            filtered_kwargs["loc_hidden"] = model_kwargs["hidden_dim"]
        return create_fn(
            amp_channels=data_config.n_amp_channels,
            phase_channels=data_config.n_phase_channels if use_phase else None,
            use_phase=use_phase,
            coord_range=data_config.coord_range,
            **filtered_kwargs,
        )
    elif model_name == "cascade_v2":
        valid_keys = {"hidden_dim", "soft_type", "end_to_end", "use_cbam"}
        filtered_kwargs = {k: v for k, v in model_kwargs.items() if k in valid_keys}
        return create_fn(
            amp_channels=data_config.n_amp_channels,
            phase_channels=data_config.n_phase_channels if use_phase else None,
            use_phase=use_phase,
            coord_range=data_config.coord_range,
            **filtered_kwargs,
        )
    elif model_name == "wscp_v2":
        valid_keys = {"feature_dim", "hidden_dim", "use_cbam", "use_fpn", "use_focal", "dropout"}
        filtered_kwargs = {k: v for k, v in model_kwargs.items() if k in valid_keys}
        return create_fn(
            input_channels=data_config.n_amp_channels,
            phase_channels=data_config.n_phase_channels if use_phase else None,
            use_phase=use_phase,
            coord_range=data_config.coord_range,
            **filtered_kwargs,
        )


def train(
    model_name: str = "wscp",
    # 数据参数
    data_path: str = "datasets/default/huge_data.npy",
    label_path: str = "datasets/default/huge_label.npy",
    subcarrier_step: int = 12,
    use_full_subcarriers: bool = False,  # 加载全量子载波
    use_phase: bool = True,
    use_augmentation: bool = True,
    # 训练参数
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 15,
    seed: int = 42,
    output_dir: str = "outputs",
    # 模型参数
    use_transformer: bool = False,
    feature_dim: int = 128,
    hidden_dim: int = 96,
    # 频域压缩参数 (Cascade 专用)
    freq_compress: bool = False,  # 使用大卷积核频域压缩
    freq_kernel: int = 15,  # 大卷积核尺寸
    freq_reduction: int = 12,  # 压缩比例
    freq_mode: str = "learnable",  # 'learnable' 或 'stride'
    # 消融参数 (Cascade 专用)
    use_attention: bool = True,  # 使用注意力池化
    use_tcbn: bool = True,  # 使用 TCBN
    # 其他
    base_path: Optional[Path] = None,
    verbose: bool = True,
    holdout_run: int | None = None,
):
    """
    统一训练接口

    Args:
        model_name: 模型名称 ('wscp' or 'cascade')
        data_path: 数据路径
        label_path: 标签路径
        subcarrier_step: 子载波采样步长（仅当 use_full_subcarriers=False 时有效）
        use_full_subcarriers: 是否加载全量子载波（用于频域压缩模式）
        use_phase: 是否使用相位特征
        use_augmentation: 是否使用数据增强
        epochs: 训练轮数
        batch_size: 批次大小
        learning_rate: 学习率
        weight_decay: 权重衰减
        patience: 早停耐心值
        seed: 随机种子
        output_dir: 输出目录
        use_transformer: 是否使用 Transformer
        feature_dim: 特征维度
        hidden_dim: 隐藏层维度
        freq_compress: 是否使用频域压缩（替代间隔采样）
        freq_kernel: 频域压缩卷积核尺寸
        freq_reduction: 频域压缩比例
        freq_mode: 频域压缩模式 ('learnable' 或 'stride')
        use_attention: 是否使用注意力池化 (消融用)
        use_tcbn: 是否使用 TCBN (消融用)
        base_path: 基础路径
        verbose: 是否打印详细信息
    """
    import numpy as np

    np.random.seed(seed)
    torch.manual_seed(seed)
    # 数据配置
    data_config = CSIDataConfig(
        data_path=data_path,
        label_path=label_path,
        subcarrier_step=subcarrier_step,
        use_full_subcarriers=use_full_subcarriers,
        use_augmentation=use_augmentation,
        holdout_run=holdout_run,
    )

    # 创建数据加载器
    train_dl, test_dl, data_config = create_dataloaders(
        data_config,
        batch_size=batch_size,
        use_phase=use_phase,
        augment_train=use_augmentation,
        base_path=base_path,
    )

    # 创建模型
    model = create_model(
        model_name,
        data_config,
        use_phase=use_phase,
        use_transformer=use_transformer,
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        freq_compress=freq_compress,
        freq_kernel=freq_kernel,
        freq_reduction=freq_reduction,
        freq_mode=freq_mode,
        use_attention=use_attention,
        use_tcbn=use_tcbn,
    )

    if verbose:
        print(f"\nModel: {model_name.upper()}")
        print(f"Parameters: {model.count_parameters():,}")

    # 训练配置
    train_config = TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        patience=patience,
        seed=seed,
        output_dir=output_dir,
    )

    # 训练器
    trainer = Trainer(model, train_config, data_config)

    # 训练
    model, history = trainer.train(train_dl, test_dl, verbose=verbose)

    # 测量推理速度
    sample_batch = next(iter(test_dl))
    amp_shape = tuple(sample_batch["amp"].shape)
    phase_shape = tuple(sample_batch["phase"].shape) if use_phase else None

    speed = trainer.measure_inference_speed(amp_shape, phase_shape)

    if verbose:
        print("\n[Inference Speed]")
        print(f"  Batch latency: {speed['latency_ms']:.2f} ms")
        print(f"  Throughput: {speed['throughput']:.1f} samples/sec")

    return model, history, data_config


def test(
    model_name: str,
    checkpoint_path: str,
    data_path: str = "datasets/default/huge_data.npy",
    label_path: str = "datasets/default/huge_label.npy",
    subcarrier_step: int = 12,
    use_phase: bool = True,
    batch_size: int = 32,
    base_path: Optional[Path] = None,
):
    """
    测试接口

    Args:
        model_name: 模型名称
        checkpoint_path: 模型权重路径
        data_path: 数据路径
        label_path: 标签路径
        subcarrier_step: 子载波采样步长
        use_phase: 是否使用相位特征
        batch_size: 批次大小
        base_path: 基础路径
    """
    # 数据配置
    data_config = CSIDataConfig(
        data_path=data_path,
        label_path=label_path,
        subcarrier_step=subcarrier_step,
        use_augmentation=False,  # 测试不增强
    )

    # 创建数据加载器
    _, test_dl, data_config = create_dataloaders(
        data_config,
        batch_size=batch_size,
        use_phase=use_phase,
        augment_train=False,
        base_path=base_path,
    )

    # 创建模型
    model = create_model(model_name, data_config, use_phase=use_phase)

    # 测试器
    tester = Tester(model, data_config)
    tester.load_checkpoint(checkpoint_path)

    # 评估
    metrics = tester.evaluate(test_dl)

    print(f"\nTest Results ({model_name.upper()})")
    print("=" * 50)
    print(f"Detection Accuracy: {metrics['det_acc']:.2f}%")
    print(f"Activity Accuracy: {metrics['cls_acc']:.2f}%")
    print(f"Localization MAE: {metrics['mae']:.4f} m")
    print(f"Localization RMSE: {metrics['rmse']:.4f} m")
    print(f"Hit@0.5m: {metrics['hit@0.5m']:.1f}%")

    return metrics


# ============================================================================
# 命令行接口
# ============================================================================


def main():
    parser = argparse.ArgumentParser(description="Train CSI-based Human Sensing Models")

    # 模型选择
    parser.add_argument(
        "--model",
        type=str,
        default="wscp",
        choices=["wscp", "cascade", "wscp_v2", "cascade_v2"],
        help="Model to train",
    )

    # 数据参数
    parser.add_argument("--data-path", type=str, default="datasets/default/huge_data.npy")
    parser.add_argument("--label-path", type=str, default="datasets/default/huge_label.npy")
    parser.add_argument(
        "--subcarrier-step",
        type=int,
        default=12,
        help="Subcarrier sampling step (ignored if --full-subcarriers)",
    )
    parser.add_argument(
        "--full-subcarriers", action="store_true", help="Load all subcarriers (use with --freq-compress)"
    )
    parser.add_argument("--no-phase", action="store_true", help="Disable phase features")
    parser.add_argument("--no-aug", action="store_true", help="Disable data augmentation")

    # 频域压缩参数 (Cascade 专用，替代间隔采样)
    parser.add_argument(
        "--freq-compress",
        action="store_true",
        help="Use learnable frequency compression (replaces subcarrier sampling)",
    )
    parser.add_argument(
        "--freq-kernel", type=int, default=15, help="Kernel size for frequency compression"
    )
    parser.add_argument(
        "--freq-reduction", type=int, default=12, help="Frequency reduction ratio (like subcarrier_step)"
    )
    parser.add_argument(
        "--freq-mode",
        type=str,
        default="learnable",
        choices=["learnable", "stride"],
        help="Compression mode: learnable (depthwise+pool) or stride (conv stride)",
    )

    # 消融参数 (Cascade 专用)
    parser.add_argument(
        "--no-attention", action="store_true", help="Disable attention pooling (use average pooling)"
    )
    parser.add_argument("--no-tcbn", action="store_true", help="Disable TCBN (use standard BN)")

    # 训练参数
    parser.add_argument(
        "--holdout-run", type=int, help="Use only this run ID for validation (combine output)"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)

    # 模型参数
    parser.add_argument("--transformer", action="store_true", help="Use Transformer encoder (WSCP only)")
    parser.add_argument("--feature-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=96)

    # 输出
    parser.add_argument("--output", type=str, default="outputs")

    args = parser.parse_args()
    print("Legacy labels: activity 0 means absent. For occupied stationary data see research/ablation/holdout.py.")

    # 调用训练
    train(
        model_name=args.model,
        holdout_run=args.holdout_run,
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
        use_transformer=args.transformer,
        feature_dim=args.feature_dim,
        hidden_dim=args.hidden_dim,
        freq_compress=args.freq_compress,
        freq_kernel=args.freq_kernel,
        freq_reduction=args.freq_reduction,
        freq_mode=args.freq_mode,
        use_attention=not args.no_attention,
        use_tcbn=not args.no_tcbn,
    )


if __name__ == "__main__":
    main()
