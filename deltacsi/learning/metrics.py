"""
指标计算模块

提供各类评估指标的计算
"""

from typing import Dict, Optional, Tuple

import numpy as np


def compute_localization_metrics(
    pred_norm: np.ndarray,
    gt_norm: np.ndarray,
    coord_range: Tuple[float, float, float, float],
    prefix: str = "",
) -> Dict[str, float]:
    """
    计算定位指标

    Args:
        pred_norm: (N, 2) 预测的归一化坐标 [0, 1]
        gt_norm: (N, 2) 真实的归一化坐标 [0, 1]
        coord_range: (x_min, x_max, y_min, y_max)
        prefix: 指标名称前缀

    Returns:
        dict with MAE, RMSE, hit rates, percentiles
    """
    x_min, x_max, y_min, y_max = coord_range

    # Denormalize to meters
    pred_m = pred_norm.copy()
    pred_m[:, 0] = pred_norm[:, 0] * (x_max - x_min) + x_min
    pred_m[:, 1] = pred_norm[:, 1] * (y_max - y_min) + y_min

    gt_m = gt_norm.copy()
    gt_m[:, 0] = gt_norm[:, 0] * (x_max - x_min) + x_min
    gt_m[:, 1] = gt_norm[:, 1] * (y_max - y_min) + y_min

    # Euclidean distance errors
    errors = np.sqrt(((pred_m - gt_m) ** 2).sum(axis=1))

    # Core metrics
    metrics = {
        f"{prefix}mae": np.mean(errors),
        f"{prefix}rmse": np.sqrt(np.mean(errors**2)),
        f"{prefix}median": np.median(errors),
        f"{prefix}max": np.max(errors),
        f"{prefix}std": np.std(errors),
    }

    # Hit rates at various thresholds
    thresholds = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    for th in thresholds:
        metrics[f"{prefix}hit@{th}m"] = (errors <= th).mean() * 100

    # Percentile errors
    for p in [50, 75, 90, 95]:
        metrics[f"{prefix}p{p}"] = np.percentile(errors, p)

    return metrics


def compute_detection_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    prefix: str = "",
) -> Dict[str, float]:
    """
    计算检测指标

    Args:
        preds: (N,) 预测 (0/1 或 logits)
        targets: (N,) 真实标签
        prefix: 指标名称前缀

    Returns:
        dict with accuracy, precision, recall, f1
    """
    # Handle logits
    if preds.dtype != np.int64 and preds.dtype != np.int32:
        preds = (preds > 0).astype(np.int64)

    accuracy = (preds == targets).mean()

    # Binary metrics
    tp = ((preds == 1) & (targets == 1)).sum()
    fp = ((preds == 1) & (targets == 0)).sum()
    fn = ((preds == 0) & (targets == 1)).sum()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return {
        f"{prefix}det_acc": accuracy * 100,
        f"{prefix}det_precision": precision * 100,
        f"{prefix}det_recall": recall * 100,
        f"{prefix}det_f1": f1 * 100,
    }


def compute_classification_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    prefix: str = "",
    num_classes: Optional[int] = None,
) -> Dict[str, float]:
    """
    计算分类指标

    Args:
        preds: (N,) 或 (N, C) 预测 (类别或 logits)
        targets: (N,) 真实标签
        prefix: 指标名称前缀
        num_classes: 类别数 (用于 per-class accuracy)

    Returns:
        dict with accuracy, per_class_acc
    """
    # Handle logits
    if len(preds.shape) > 1:
        preds = preds.argmax(axis=1)

    accuracy = (preds == targets).mean()

    metrics = {
        f"{prefix}cls_acc": accuracy * 100,
    }

    # Per-class accuracy
    if num_classes is not None:
        for c in range(num_classes):
            mask = targets == c
            if mask.sum() > 0:
                metrics[f"{prefix}cls_acc_{c}"] = (preds[mask] == c).mean() * 100

    return metrics


class MetricsTracker:
    """训练过程中的指标跟踪器"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.metrics = {}
        self.counts = {}

    def update(self, metrics: Dict[str, float], n: int = 1):
        """更新指标"""
        for k, v in metrics.items():
            if k not in self.metrics:
                self.metrics[k] = 0.0
                self.counts[k] = 0
            self.metrics[k] += v * n
            self.counts[k] += n

    def compute(self) -> Dict[str, float]:
        """计算平均指标"""
        return {k: self.metrics[k] / self.counts[k] for k in self.metrics}

    def __str__(self) -> str:
        metrics = self.compute()
        return " | ".join(f"{k}: {v:.4f}" for k, v in sorted(metrics.items()))
