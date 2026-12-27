"""
优化模型实现

包含多种优化方案:
1. Cascade-V2: 软化类型输入 + 端到端训练
2. WSCP-Net-V2: 增强注意力 + 残差连接
3. 损失函数优化: Focal Loss, 困难样本挖掘
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .framework import BaseModel

# ============================================================================
# 优化组件
# ============================================================================


class FocalLoss(nn.Module):
    """Focal Loss - 解决类别不平衡问题"""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: Tensor, targets: Tensor) -> Tensor:
        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        p_t = torch.exp(-bce)
        focal = self.alpha * (1 - p_t) ** self.gamma * bce
        return focal.mean()


class GHMLoss(nn.Module):
    """Gradient Harmonizing Mechanism - 梯度均衡化"""

    def __init__(self, bins: int = 10, momentum: float = 0.75):
        super().__init__()
        self.bins = bins
        self.momentum = momentum
        self.register_buffer("edges", torch.linspace(0, 1, bins + 1))
        self.register_buffer("acc_grad", torch.zeros(bins))

    def forward(self, inputs: Tensor, targets: Tensor) -> Tensor:
        g = torch.abs(torch.sigmoid(inputs).detach() - targets)
        weights = self._get_weights(g)
        loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        return (weights * loss).mean()

    def _get_weights(self, g: Tensor) -> Tensor:
        # 简化版本
        weights = torch.exp(-g * 2)
        return weights


class ResidualBlock(nn.Module):
    """残差块"""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=(kernel_size - 1) // 2 * dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class CBAM(nn.Module):
    """Convolutional Block Attention Module - 更强的注意力"""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()

        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )

        # Spatial Attention
        self.spatial_conv = nn.Conv1d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        B, C, T = x.size()

        # Channel Attention
        avg_out = self.fc(self.avg_pool(x).view(B, C))
        max_out = self.fc(self.max_pool(x).view(B, C))
        channel_attn = torch.sigmoid(avg_out + max_out).view(B, C, 1)
        x = x * channel_attn

        # Spatial Attention
        avg_spatial = torch.mean(x, dim=1, keepdim=True)
        max_spatial, _ = torch.max(x, dim=1, keepdim=True)
        spatial_attn = torch.sigmoid(self.spatial_conv(torch.cat([avg_spatial, max_spatial], dim=1)))
        x = x * spatial_attn

        return x


class FeaturePyramid(nn.Module):
    """特征金字塔 - 多尺度特征融合"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        # 不同尺度的特征提取
        self.scale1 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.scale2 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.scale3 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.scale4 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 3, padding=4, dilation=4, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

        # 融合
        self.fusion = nn.Sequential(
            nn.Conv1d(out_channels * 4, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        f1 = self.scale1(x)
        f2 = self.scale2(x)
        f3 = self.scale3(x)
        f4 = self.scale4(x)
        return self.fusion(torch.cat([f1, f2, f3, f4], dim=1))


# ============================================================================
# Cascade V2: 软化类型输入 + 端到端训练
# ============================================================================


class CascadeV2Config:
    """Cascade V2 配置"""

    def __init__(
        self,
        amp_channels: int,
        phase_channels: Optional[int] = None,
        hidden_dim: int = 96,
        use_phase: bool = True,
        coord_range: Tuple[float, float, float, float] = (1.0, 3.0, 1.0, 4.0),
        # 优化参数
        soft_type: bool = True,  # 使用软类型输入
        end_to_end: bool = True,  # 端到端训练
        use_cbam: bool = True,  # 使用 CBAM
    ):
        self.amp_channels = amp_channels
        self.phase_channels = phase_channels
        self.hidden_dim = hidden_dim
        self.use_phase = use_phase
        self.coord_range = coord_range
        self.soft_type = soft_type
        self.end_to_end = end_to_end
        self.use_cbam = use_cbam


class CascadeV2(BaseModel):
    """
    Cascade V2: 改进的级联模型

    优化点:
    1. 软类型输入: 使用 softmax 概率而非 hard argmax
    2. 端到端训练: 定位损失回传到检测器
    3. CBAM 注意力: 更强的特征增强
    """

    def __init__(self, config: CascadeV2Config):
        super().__init__()
        self.config = config

        # 共享编码器
        self.shared_encoder = nn.Sequential(
            nn.Conv1d(config.amp_channels, config.hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm1d(config.hidden_dim),
            nn.ReLU(inplace=True),
            ResidualBlock(config.hidden_dim),
            ResidualBlock(config.hidden_dim),
        )

        if config.use_cbam:
            self.attention = CBAM(config.hidden_dim)
        else:
            self.attention = nn.Identity()

        # 检测头
        self.detector = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(config.hidden_dim // 2, 3),  # 3 classes
        )

        # 定位头 (接收类型嵌入)
        self.type_embed = nn.Linear(3, config.hidden_dim // 2)  # 类型嵌入

        self.localizer = nn.Sequential(
            nn.Conv1d(
                config.hidden_dim + config.hidden_dim // 2, config.hidden_dim, 3, padding=1, bias=False
            ),
            nn.BatchNorm1d(config.hidden_dim),
            nn.ReLU(inplace=True),
            ResidualBlock(config.hidden_dim),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(config.hidden_dim // 2, 2),
            nn.Sigmoid(),
        )

        # 损失函数
        self.det_criterion = nn.CrossEntropyLoss()
        self.loc_criterion = nn.SmoothL1Loss()

    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        amp = batch["amp"].transpose(1, 2)  # (B, C, T)

        # 共享编码
        feat = self.shared_encoder(amp)
        feat = self.attention(feat)  # (B, H, T)

        # 检测
        det_logits = self.detector(feat)  # (B, 3)

        # 软类型嵌入
        if self.config.soft_type:
            type_prob = F.softmax(det_logits, dim=1)  # 软概率
        else:
            type_prob = F.one_hot(det_logits.argmax(dim=1), num_classes=3).float()  # 硬 one-hot

        type_emb = self.type_embed(type_prob)  # (B, H//2)
        type_emb = type_emb.unsqueeze(-1).expand(-1, -1, feat.size(2))  # (B, H//2, T)

        # 定位 (融合类型信息)
        loc_feat = torch.cat([feat, type_emb], dim=1)
        loc_pred = self.localizer(loc_feat)  # (B, 2)

        return {
            "detection": det_logits,
            "activity": det_logits,
            "localization": loc_pred,
        }

    def get_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor]) -> Dict[str, Tensor]:
        det_loss = self.det_criterion(outputs["detection"], targets["activity"])

        has_target = targets["detection"] > 0
        if has_target.any():
            loc_loss = self.loc_criterion(
                outputs["localization"][has_target], targets["localization"][has_target]
            )
        else:
            loc_loss = torch.tensor(0.0, device=outputs["detection"].device)

        total_loss = det_loss + 10.0 * loc_loss

        return {"total": total_loss, "det": det_loss, "loc": loc_loss}

    def get_predictions(self, outputs: Dict[str, Tensor]) -> Dict[str, "np.ndarray"]:
        import numpy as np

        det_pred = outputs["detection"].argmax(dim=1)
        return {
            "detection": (det_pred > 0).detach().cpu().numpy().astype(np.int64),
            "activity": det_pred.detach().cpu().numpy(),
            "localization": outputs["localization"].detach().cpu().numpy(),
        }


# ============================================================================
# WSCP-Net V2: 增强版
# ============================================================================


class WSCPNetV2Config:
    """WSCP-Net V2 配置"""

    def __init__(
        self,
        input_channels: int,
        phase_channels: Optional[int] = None,
        feature_dim: int = 128,
        hidden_dim: int = 96,
        num_activities: int = 3,
        use_phase: bool = True,
        use_transformer: bool = False,
        # 优化选项
        use_cbam: bool = True,
        use_fpn: bool = True,
        use_focal: bool = False,
        dropout: float = 0.1,
        coord_range: Tuple[float, float, float, float] = (1.0, 3.0, 1.0, 4.0),
    ):
        self.input_channels = input_channels
        self.phase_channels = phase_channels
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_activities = num_activities
        self.use_phase = use_phase
        self.use_transformer = use_transformer
        self.use_cbam = use_cbam
        self.use_fpn = use_fpn
        self.use_focal = use_focal
        self.dropout = dropout
        self.coord_range = coord_range


class WSCPNetV2(BaseModel):
    """
    WSCP-Net V2: 增强版多任务模型

    优化点:
    1. CBAM: 更强的注意力机制
    2. FPN: 多尺度特征金字塔
    3. 残差连接: 更深的网络
    4. 可选 Focal Loss: 处理类别不平衡
    """

    def __init__(self, config: WSCPNetV2Config):
        super().__init__()
        self.config = config

        # 输入编码
        if config.use_phase:
            phase_ch = config.phase_channels if config.phase_channels else config.input_channels
            self.phase_encoder = nn.Sequential(
                nn.Conv1d(phase_ch, config.feature_dim // 2, 3, padding=1, bias=False),
                nn.BatchNorm1d(config.feature_dim // 2),
                nn.ReLU(inplace=True),
            )
            amp_out = config.feature_dim // 2
        else:
            self.phase_encoder = None
            amp_out = config.feature_dim

        self.amp_encoder = nn.Sequential(
            nn.Conv1d(config.input_channels, amp_out, 3, padding=1, bias=False),
            nn.BatchNorm1d(amp_out),
            nn.ReLU(inplace=True),
        )

        # 特征提取 (FPN 或 MFE)
        if config.use_fpn:
            self.feature_extractor = FeaturePyramid(config.feature_dim, config.feature_dim)
        else:
            self.feature_extractor = nn.Sequential(
                nn.Conv1d(config.feature_dim, config.feature_dim, 3, padding=1, bias=False),
                nn.BatchNorm1d(config.feature_dim),
                nn.ReLU(inplace=True),
                ResidualBlock(config.feature_dim),
                ResidualBlock(config.feature_dim),
            )

        # 注意力
        if config.use_cbam:
            self.attention = CBAM(config.feature_dim)
        else:
            self.attention = nn.Identity()

        # 时序编码器
        self.temporal_encoder = nn.LSTM(
            config.feature_dim,
            config.hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=config.dropout,
        )
        self.proj = nn.Linear(config.hidden_dim * 2, config.hidden_dim)

        # 任务头
        self.detection_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim // 2, 1),
        )

        self.activity_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim // 2, config.num_activities),
        )

        self.localization_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim // 2, 2),
            nn.Sigmoid(),
        )

        # 损失函数
        if config.use_focal:
            self.det_criterion = FocalLoss()
        else:
            self.det_criterion = nn.BCEWithLogitsLoss()
        self.act_criterion = nn.CrossEntropyLoss()
        self.loc_criterion = nn.SmoothL1Loss()

    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        amp = batch["amp"].transpose(1, 2)
        phase = batch.get("phase")

        # 编码
        amp_feat = self.amp_encoder(amp)

        if self.config.use_phase and phase is not None:
            phase = phase.transpose(1, 2)
            phase_feat = self.phase_encoder(phase)
            feat = torch.cat([amp_feat, phase_feat], dim=1)
        else:
            feat = amp_feat

        # 特征提取
        feat = self.feature_extractor(feat)
        feat = self.attention(feat)

        # 时序编码
        feat = feat.transpose(1, 2)  # (B, T, C)
        feat, _ = self.temporal_encoder(feat)
        feat = self.proj(feat)  # (B, T, H)

        # 任务头
        pooled = feat.mean(dim=1)  # (B, H)

        return {
            "detection": self.detection_head(pooled),
            "activity": self.activity_head(pooled),
            "localization": self.localization_head(pooled),
        }

    def get_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor]) -> Dict[str, Tensor]:
        det_loss = self.det_criterion(outputs["detection"].squeeze(-1), targets["detection"].float())
        act_loss = self.act_criterion(outputs["activity"], targets["activity"])

        has_target = targets["detection"] > 0
        if has_target.any():
            loc_loss = self.loc_criterion(
                outputs["localization"][has_target], targets["localization"][has_target]
            )
        else:
            loc_loss = torch.tensor(0.0, device=outputs["detection"].device)

        total_loss = det_loss + act_loss + 10.0 * loc_loss

        return {"total": total_loss, "det": det_loss, "act": act_loss, "loc": loc_loss}

    def get_predictions(self, outputs: Dict[str, Tensor]) -> Dict[str, "np.ndarray"]:
        import numpy as np

        return {
            "detection": (outputs["detection"].squeeze(-1) > 0).detach().cpu().numpy().astype(np.int64),
            "activity": outputs["activity"].argmax(dim=1).detach().cpu().numpy(),
            "localization": outputs["localization"].detach().cpu().numpy(),
        }


# ============================================================================
# 集成模型
# ============================================================================


class EnsembleModel(BaseModel):
    """
    集成模型: 结合 WSCP-Net 和 Cascade 的优势

    策略: 加权平均预测结果
    """

    def __init__(self, models: List[BaseModel], weights: Optional[List[float]] = None):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.weights = weights or [1.0 / len(models)] * len(models)

    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        outputs_list = [model(batch) for model in self.models]

        # 加权平均
        det = sum(w * o["detection"] for w, o in zip(self.weights, outputs_list))
        act = sum(w * o["activity"] for w, o in zip(self.weights, outputs_list))
        loc = sum(w * o["localization"] for w, o in zip(self.weights, outputs_list))

        return {"detection": det, "activity": act, "localization": loc}

    def get_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor]) -> Dict[str, Tensor]:
        # 集成模型通常不需要训练
        return {"total": torch.tensor(0.0)}

    def get_predictions(self, outputs: Dict[str, Tensor]) -> Dict[str, "np.ndarray"]:
        import numpy as np

        return {
            "detection": (outputs["detection"].squeeze(-1) > 0).detach().cpu().numpy().astype(np.int64),
            "activity": outputs["activity"].argmax(dim=1).detach().cpu().numpy(),
            "localization": outputs["localization"].detach().cpu().numpy(),
        }


# ============================================================================
# 工厂函数
# ============================================================================


def create_cascade_v2(amp_channels: int, phase_channels: Optional[int] = None, **kwargs) -> CascadeV2:
    config = CascadeV2Config(amp_channels=amp_channels, phase_channels=phase_channels, **kwargs)
    return CascadeV2(config)


def create_wscp_v2(input_channels: int, phase_channels: Optional[int] = None, **kwargs) -> WSCPNetV2:
    config = WSCPNetV2Config(input_channels=input_channels, phase_channels=phase_channels, **kwargs)
    return WSCPNetV2(config)
