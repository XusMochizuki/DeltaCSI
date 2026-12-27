"""
训练框架模块

提供统一的训练/测试入口
"""

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .data import CSIDataConfig
from .metrics import (
    MetricsTracker,
    compute_classification_metrics,
    compute_detection_metrics,
    compute_localization_metrics,
)


@dataclass
class TrainingConfig:
    """训练配置"""

    # 基础参数
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 15

    # 优化器
    optimizer: str = "adamw"  # adam, adamw, sgd
    scheduler: str = "cosine"  # cosine, step, plateau

    # 混合精度
    use_amp: bool = True

    # 输出
    output_dir: str = "outputs"
    save_best_only: bool = True

    # 随机种子
    seed: Optional[int] = 42

    # 设备
    device: str = "auto"  # auto, cuda, cpu


class BaseModel(ABC, nn.Module):
    """模型基类"""

    @abstractmethod
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """前向传播"""
        pass

    @abstractmethod
    def get_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """计算损失"""
        pass

    @abstractmethod
    def get_predictions(self, outputs: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
        """从输出中提取预测结果"""
        pass

    def count_parameters(self) -> int:
        """统计参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            "parameters": self.count_parameters(),
            "size_mb": self.count_parameters() * 4 / 1024 / 1024,
        }


class Trainer:
    """统一训练器"""

    def __init__(
        self,
        model: BaseModel,
        train_config: TrainingConfig,
        data_config: CSIDataConfig,
    ):
        self.model = model
        self.train_cfg = train_config
        self.data_cfg = data_config

        # 设备
        if train_config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(train_config.device)

        self.model = self.model.to(self.device)

        # 优化器
        self.optimizer = self._create_optimizer()

        # 学习率调度器
        self.scheduler = self._create_scheduler()

        # 混合精度
        if train_config.use_amp and self.device.type == "cuda":
            self.scaler = torch.amp.GradScaler("cuda")
        else:
            self.scaler = None

        # 输出目录
        self.output_dir = Path(train_config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / "normalization.json").open("w", encoding="utf-8") as f:
            json.dump(
                dict(
                    mean=data_config.amp_mean,
                    std=data_config.amp_std,
                    step=data_config.subcarrier_step,
                    full=data_config.use_full_subcarriers,
                ),
                f,
                indent=2,
            )

        # 历史记录
        self.history = {"train": [], "val": []}
        self.best_loss = float("inf")
        self.best_metrics = None

    def _create_optimizer(self) -> optim.Optimizer:
        """创建优化器"""
        cfg = self.train_cfg

        if cfg.optimizer == "adam":
            return optim.Adam(
                self.model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
            )
        elif cfg.optimizer == "adamw":
            return optim.AdamW(
                self.model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
            )
        elif cfg.optimizer == "sgd":
            return optim.SGD(
                self.model.parameters(),
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
                momentum=0.9,
            )
        else:
            raise ValueError(f"Unknown optimizer: {cfg.optimizer}")

    def _create_scheduler(self) -> optim.lr_scheduler._LRScheduler:
        """创建学习率调度器"""
        cfg = self.train_cfg

        if cfg.scheduler == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=cfg.epochs)
        elif cfg.scheduler == "step":
            return optim.lr_scheduler.StepLR(self.optimizer, step_size=30, gamma=0.1)
        elif cfg.scheduler == "plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode="min", patience=5)
        else:
            return optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=cfg.epochs)

    def train_epoch(self, train_dl: DataLoader) -> Dict[str, float]:
        """训练一个 epoch"""
        self.model.train()
        tracker = MetricsTracker()
        total_loss = 0.0
        n_batches = 0

        for batch in train_dl:
            batch = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
            }

            self.optimizer.zero_grad()

            targets = {
                "detection": batch["detection"],
                "activity": batch["activity"],
                "localization": batch["localization"],
            }

            # 前向传播（检查是否有 forward_train 方法）
            if self.scaler is not None:
                with torch.amp.autocast("cuda"):
                    if hasattr(self.model, "forward_train"):
                        outputs = self.model.forward_train(batch, targets)
                    else:
                        outputs = self.model(batch)
                    losses = self.model.get_loss(outputs, targets)

                self.scaler.scale(losses["total"]).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if hasattr(self.model, "forward_train"):
                    outputs = self.model.forward_train(batch, targets)
                else:
                    outputs = self.model(batch)
                losses = self.model.get_loss(outputs, targets)
                losses["total"].backward()
                self.optimizer.step()

            total_loss += losses["total"].item()
            n_batches += 1

            # 收集预测结果
            preds = self.model.get_predictions(outputs)
            batch_size = batch["amp"].size(0)

            # 更新指标
            det_metrics = compute_detection_metrics(preds["detection"], batch["detection"].cpu().numpy())
            cls_metrics = compute_classification_metrics(
                preds["activity"], batch["activity"].cpu().numpy()
            )
            tracker.update({**det_metrics, **cls_metrics}, batch_size)

            # 定位指标 (仅对有目标的样本)
            has_target = batch["detection"].cpu().numpy() > 0
            if has_target.any():
                loc_metrics = compute_localization_metrics(
                    preds["localization"][has_target],
                    batch["localization"][has_target].cpu().numpy(),
                    self.data_cfg.coord_range,
                )
                tracker.update(loc_metrics, has_target.sum())

        metrics = tracker.compute()
        metrics["loss"] = total_loss / n_batches
        return metrics

    @torch.no_grad()
    def evaluate(self, test_dl: DataLoader) -> Dict[str, float]:
        """评估模型"""
        self.model.eval()
        tracker = MetricsTracker()
        total_loss = 0.0
        n_batches = 0

        for batch in test_dl:
            batch = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
            }

            outputs = self.model(batch)
            targets = {
                "detection": batch["detection"],
                "activity": batch["activity"],
                "localization": batch["localization"],
            }
            losses = self.model.get_loss(outputs, targets)

            total_loss += losses["total"].item()
            n_batches += 1

            preds = self.model.get_predictions(outputs)
            batch_size = batch["amp"].size(0)

            det_metrics = compute_detection_metrics(preds["detection"], batch["detection"].cpu().numpy())
            cls_metrics = compute_classification_metrics(
                preds["activity"], batch["activity"].cpu().numpy()
            )
            tracker.update({**det_metrics, **cls_metrics}, batch_size)

            has_target = batch["detection"].cpu().numpy() > 0
            if has_target.any():
                loc_metrics = compute_localization_metrics(
                    preds["localization"][has_target],
                    batch["localization"][has_target].cpu().numpy(),
                    self.data_cfg.coord_range,
                )
                tracker.update(loc_metrics, has_target.sum())

        metrics = tracker.compute()
        metrics["loss"] = total_loss / n_batches
        return metrics

    def measure_inference_speed(
        self,
        amp_shape: Tuple[int, int, int],
        phase_shape: Optional[Tuple[int, int, int]] = None,
        n_warmup: int = 10,
        n_iterations: int = 100,
    ) -> Dict[str, float]:
        """测量推理速度"""
        self.model.eval()

        # 创建虚拟输入
        amp = torch.randn(*amp_shape, device=self.device)
        batch = {"amp": amp}

        if phase_shape is not None:
            batch["phase"] = torch.randn(*phase_shape, device=self.device)

        # 预热
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = self.model(batch)

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        # 测量
        start_time = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_iterations):
                _ = self.model(batch)

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        end_time = time.perf_counter()

        total_time = end_time - start_time
        latency_ms = (total_time / n_iterations) * 1000
        throughput = (n_iterations * amp_shape[0]) / total_time

        return {
            "latency_ms": latency_ms,
            "throughput": throughput,
            "batch_size": amp_shape[0],
        }

    def train(
        self,
        train_dl: DataLoader,
        test_dl: DataLoader,
        verbose: bool = True,
    ) -> Tuple[nn.Module, Dict]:
        """
        完整训练流程

        Args:
            train_dl: 训练数据加载器
            test_dl: 测试数据加载器
            verbose: 是否打印详细信息

        Returns:
            model, history
        """
        # 设置随机种子
        if self.train_cfg.seed is not None:
            torch.manual_seed(self.train_cfg.seed)
            np.random.seed(self.train_cfg.seed)

        if verbose:
            self._print_header()

        wait = 0

        for epoch in range(1, self.train_cfg.epochs + 1):
            train_metrics = self.train_epoch(train_dl)
            val_metrics = self.evaluate(test_dl)

            # 更新学习率
            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_metrics["loss"])
            else:
                self.scheduler.step()

            # 记录历史
            self.history["train"].append(train_metrics)
            self.history["val"].append(val_metrics)

            if verbose:
                self._print_epoch(epoch, train_metrics, val_metrics)

            # 保存最佳模型
            if val_metrics["loss"] < self.best_loss:
                self.best_loss = val_metrics["loss"]
                self.best_metrics = val_metrics
                wait = 0
                torch.save(self.model.state_dict(), self.output_dir / "best_model.pth")
            else:
                wait += 1
                if wait >= self.train_cfg.patience:
                    if verbose:
                        print(f"\nEarly stopping at epoch {epoch}")
                    break

        # 加载最佳模型
        if self.best_metrics is None:
            raise RuntimeError("no finite validation loss; no checkpoint from this run")
        self.model.load_state_dict(
            torch.load(self.output_dir / "best_model.pth", map_location=self.device, weights_only=True)
        )

        # 最终评估
        final_metrics = self.evaluate(test_dl)

        if verbose:
            self._print_final(final_metrics)

        # 保存历史
        self._save_history()

        return self.model, self.history

    def _print_header(self):
        """打印训练表头"""
        print(f"\nDevice: {self.device}")
        print(f"Model parameters: {self.model.count_parameters():,}")
        print(f"\nTraining for {self.train_cfg.epochs} epochs...")
        print("-" * 120)
        print(
            f"{'Epoch':^6} | {'Train Loss':^10} | {'Det Acc':^8} | {'Act Acc':^8} | {'MAE':^8} || "
            f"{'Val Loss':^10} | {'Det Acc':^8} | {'Act Acc':^8} | {'MAE':^8} |"
        )
        print("-" * 120)

    def _print_epoch(self, epoch: int, train_m: Dict, val_m: Dict):
        """打印单个 epoch 的结果"""
        print(
            f"{epoch:6d} | {train_m['loss']:10.4f} | {train_m['det_acc']:7.2f}% | {train_m['cls_acc']:7.2f}% | "
            f"{train_m['mae']:7.4f}m || {val_m['loss']:10.4f} | {val_m['det_acc']:7.2f}% | {val_m['cls_acc']:7.2f}% | "
            f"{val_m['mae']:7.4f}m"
        )

    def _print_final(self, metrics: Dict):
        """打印最终结果"""
        print("\n" + "=" * 70)
        print("FINAL RESULTS")
        print("=" * 70)

        # 检查是否是 Cascade 模型，分别显示各部分参数
        if hasattr(self.model, "amp_encoder") and hasattr(self.model, "detector"):
            # 频域压缩器参数
            compressor_params = 0
            if hasattr(self.model, "freq_compressor") and self.model.freq_compressor is not None:
                compressor_params = sum(
                    p.numel() for p in self.model.freq_compressor.parameters() if p.requires_grad
                )
            if hasattr(self.model, "phase_compressor") and self.model.phase_compressor is not None:
                compressor_params += sum(
                    p.numel() for p in self.model.phase_compressor.parameters() if p.requires_grad
                )

            # 共享编码器参数
            encoder_params = sum(
                p.numel() for p in self.model.amp_encoder.parameters() if p.requires_grad
            )
            phase_params = (
                sum(p.numel() for p in self.model.phase_encoder.parameters() if p.requires_grad)
                if self.model.phase_encoder
                else 0
            )

            # Stage 1 和 Stage 2 独有参数
            det_params = sum(p.numel() for p in self.model.detector.parameters() if p.requires_grad)
            loc_params = sum(p.numel() for p in self.model.localizer.parameters() if p.requires_grad)
            total_params = self.model.count_parameters()

            # 频域压缩器参数
            if compressor_params > 0:
                print("\n[Frequency Compressor]")
                print(f"  Parameters:   {compressor_params:,}")
                print(f"  Mode:         {self.model.config.freq_mode}")
                print(f"  Kernel:       {self.model.config.freq_kernel}")
                print(f"  Reduction:    {self.model.config.freq_reduction}x")

            # Stage 1 实际使用: detector 独有 + 共享编码器 + 压缩器
            stage1_total = det_params + encoder_params + compressor_params
            # Stage 2 实际使用: localizer 独有 + 共享编码器 + 相位编码器 + 压缩器
            stage2_total = loc_params + encoder_params + phase_params + compressor_params

            print("\n[Stage 1 - Detection Head]")
            shared_parts = [f"{encoder_params:,} encoder"]
            if compressor_params > 0:
                shared_parts.append(f"{compressor_params:,} compressor")
            shared_str = " + ".join(shared_parts)
            print(f"  Parameters:   {stage1_total:,} ({det_params:,} unique + {shared_str})")
            print(f"  Accuracy:     {metrics['det_acc']:.2f}%")

            print("\n[Stage 2 - Localizer]")
            shared_parts = [f"{encoder_params:,} encoder"]
            if compressor_params > 0:
                shared_parts.append(f"{compressor_params:,} compressor")
            if phase_params > 0:
                shared_parts.append(f"{phase_params:,} phase")
            shared_str = " + ".join(shared_parts)
            print(f"  Parameters:   {stage2_total:,} ({loc_params:,} unique + {shared_str})")
            print(f"  MAE:          {metrics['mae']:.4f} m")
            print(f"  RMSE:         {metrics['rmse']:.4f} m")
            for th in [0.5]:
                key = f"hit@{th}m"
                if key in metrics:
                    print(f"  Hit@{th}m:     {metrics[key]:.1f}%")

            print(f"\n[Total Parameters: {total_params:,}]")
        elif hasattr(self.model, "detector") and hasattr(self.model, "localizer"):
            # 旧版 Cascade 模型 (无共享编码器)
            det_params = sum(p.numel() for p in self.model.detector.parameters() if p.requires_grad)
            loc_params = sum(p.numel() for p in self.model.localizer.parameters() if p.requires_grad)
            total_params = self.model.count_parameters()

            print("\n[Stage 1 - Detector]")
            print(f"  Parameters:   {det_params:,}")
            print(f"  Accuracy:     {metrics['det_acc']:.2f}%")

            print("\n[Stage 2 - Localizer]")
            print(f"  Parameters:   {loc_params:,}")
            print(f"  MAE:          {metrics['mae']:.4f} m")
            print(f"  RMSE:         {metrics['rmse']:.4f} m")
            for th in [0.5]:
                key = f"hit@{th}m"
                if key in metrics:
                    print(f"  Hit@{th}m:     {metrics[key]:.1f}%")

            print(f"\n[Total Parameters: {total_params:,}]")
        else:
            # 非 Cascade 模型的原有输出
            print("\n[Detection]")
            print(f"  Accuracy:     {metrics['det_acc']:.2f}%")
            print(f"  Precision:    {metrics.get('det_precision', 0):.2f}%")
            print(f"  Recall:       {metrics.get('det_recall', 0):.2f}%")
            print(f"  F1:           {metrics.get('det_f1', 0):.2f}%")

            print("\n[Activity Recognition]")
            print(f"  Accuracy:     {metrics['cls_acc']:.2f}%")

            print("\n[Localization]")
            print(f"  MAE:          {metrics['mae']:.4f} m")
            print(f"  RMSE:         {metrics['rmse']:.4f} m")
            print(f"  Median:       {metrics['median']:.4f} m")
            print(f"  Max:          {metrics['max']:.4f} m")

            print("\n[Hit Rates]")
            for th in [0.1, 0.25, 0.5, 0.75, 1.0]:
                key = f"hit@{th}m"
                if key in metrics:
                    print(f"  @{th:.2f}m:       {metrics[key]:.1f}%")

            print("\n[Model]")
            print(f"  Parameters:   {self.model.count_parameters():,}")

        print("=" * 70)

    def _save_history(self):
        """保存训练历史"""

        def convert(obj):
            if isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(v) for v in obj]
            elif isinstance(obj, np.floating):
                return float(obj)
            return obj

        with open(self.output_dir / "history.json", "w") as f:
            json.dump(convert(self.history), f, indent=2)


class Tester:
    """测试器"""

    def __init__(
        self,
        model: BaseModel,
        data_config: CSIDataConfig,
        device: str = "auto",
    ):
        self.model = model
        self.data_cfg = data_config

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = self.model.to(self.device)

    @torch.no_grad()
    def evaluate(self, test_dl: DataLoader) -> Dict[str, float]:
        """评估模型"""
        self.model.eval()

        all_preds = {
            "detection": [],
            "activity": [],
            "localization": [],
        }
        all_targets = {
            "detection": [],
            "activity": [],
            "localization": [],
        }

        for batch in test_dl:
            batch = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
            }

            outputs = self.model(batch)
            preds = self.model.get_predictions(outputs)

            for k in all_preds:
                all_preds[k].append(preds[k])
                all_targets[k].append(batch[k].cpu().numpy())

        # 合并所有批次
        preds = {k: np.concatenate(v, axis=0) for k, v in all_preds.items()}
        targets = {k: np.concatenate(v, axis=0) for k, v in all_targets.items()}

        # 计算指标
        metrics = {}
        metrics.update(compute_detection_metrics(preds["detection"], targets["detection"]))
        metrics.update(compute_classification_metrics(preds["activity"], targets["activity"]))

        has_target = targets["detection"] > 0
        if has_target.any():
            metrics.update(
                compute_localization_metrics(
                    preds["localization"][has_target],
                    targets["localization"][has_target],
                    self.data_cfg.coord_range,
                )
            )

        return metrics

    def load_checkpoint(self, path: str):
        """加载模型权重"""
        self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
        return self
