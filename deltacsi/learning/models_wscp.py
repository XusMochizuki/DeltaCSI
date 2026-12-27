"""
WSCP-Net 模型实现

基于论文: WiFi-based Smart Campus Perception Network (Scientific Reports, 2025)

多任务学习框架:
- 人体检测 (二分类)
- 活动识别 (多分类)
- 室内定位 (回归)
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .framework import BaseModel

# ============================================================================
# 组件模块
# ============================================================================


class ConvBlock(nn.Module):
    """基础卷积块"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.conv(x)))


class MultiScaleFeatureExtraction(nn.Module):
    """多尺度特征提取模块"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scales: list = [3, 5, 7],
        use_dilation: bool = True,
    ):
        super().__init__()
        self.scales = scales
        self.use_dilation = use_dilation

        # 并行卷积分支
        self.branches = nn.ModuleList()
        branch_channels = out_channels // len(scales)

        for k in scales:
            self.branches.append(
                nn.Sequential(
                    nn.Conv1d(in_channels, branch_channels, k, padding=k // 2, bias=False),
                    nn.BatchNorm1d(branch_channels),
                    nn.ReLU(inplace=True),
                )
            )

        # 空洞卷积分支
        if use_dilation:
            self.dilated_branch = nn.Sequential(
                nn.Conv1d(in_channels, branch_channels, 3, padding=2, dilation=2, bias=False),
                nn.BatchNorm1d(branch_channels),
                nn.ReLU(inplace=True),
            )
            total_channels = branch_channels * (len(scales) + 1)
        else:
            self.dilated_branch = None
            total_channels = branch_channels * len(scales)

        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv1d(total_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        features = [branch(x) for branch in self.branches]

        if self.dilated_branch is not None:
            features.append(self.dilated_branch(x))

        out = torch.cat(features, dim=1)
        return self.fusion(out)


class ChannelAttention(nn.Module):
    """通道注意力 (SE-style)"""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        b, c, _ = x.size()

        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))

        attention = self.sigmoid(avg_out + max_out).view(b, c, 1)
        return x * attention


class SpatialAttention(nn.Module):
    """空间注意力"""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        pool = torch.cat([avg_out, max_out], dim=1)

        attention = self.sigmoid(self.conv(pool))
        return x * attention


class AdaptiveAttentionFusion(nn.Module):
    """自适应注意力融合模块"""

    def __init__(
        self,
        channels: int,
        reduction: int = 16,
        use_spatial: bool = True,
    ):
        super().__init__()
        self.use_spatial = use_spatial

        self.channel_attn = ChannelAttention(channels, reduction)

        if use_spatial:
            self.spatial_attn = SpatialAttention()
            self.fusion_weight = nn.Parameter(torch.ones(2))

    def forward(self, x: Tensor) -> Tensor:
        x_ca = self.channel_attn(x)

        if self.use_spatial:
            x_sa = self.spatial_attn(x)
            w = F.softmax(self.fusion_weight, dim=0)
            out = w[0] * x_ca + w[1] * x_sa
        else:
            out = x_ca

        return out


class TemporalEncoder(nn.Module):
    """时序编码器 (BiLSTM 或 Transformer)"""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_transformer: bool = False,
        num_heads: int = 4,
    ):
        super().__init__()
        self.use_transformer = use_transformer

        if use_transformer:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=input_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        else:
            self.encoder = nn.LSTM(
                input_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0,
            )
            self.proj = nn.Linear(hidden_dim * 2, hidden_dim)

        self.hidden_dim = hidden_dim

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, C, T)
        Returns:
            (B, T, hidden_dim)
        """
        x = x.transpose(1, 2)  # (B, T, C)

        if self.use_transformer:
            out = self.encoder(x)
        else:
            out, _ = self.encoder(x)
            out = self.proj(out)

        return out


# ============================================================================
# 任务头
# ============================================================================


class DetectionHead(nn.Module):
    """检测头"""

    def __init__(self, input_dim: int, hidden_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        """(B, T, C) -> (B, 1)"""
        x = x.transpose(1, 2)
        x = self.pool(x).squeeze(-1)
        return self.classifier(x)


class ActivityHead(nn.Module):
    """活动识别头"""

    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        """(B, T, C) -> (B, num_classes)"""
        x = x.transpose(1, 2)
        x = self.pool(x).squeeze(-1)
        return self.classifier(x)


class LocalizationHead(nn.Module):
    """定位头"""

    def __init__(self, input_dim: int, hidden_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.regressor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        """(B, T, C) -> (B, 2)"""
        x = x.transpose(1, 2)
        x = self.pool(x).squeeze(-1)
        return self.regressor(x)


# ============================================================================
# WSCP-Net 配置
# ============================================================================


class WSCPNetConfig:
    """WSCP-Net 配置"""

    def __init__(
        self,
        input_channels: int,
        phase_channels: Optional[int] = None,
        feature_dim: int = 128,
        hidden_dim: int = 96,
        num_activities: int = 3,
        use_phase: bool = True,
        use_transformer: bool = False,
        num_heads: int = 4,
        num_lstm_layers: int = 2,
        dropout: float = 0.1,
        coord_range: Tuple[float, float, float, float] = (1.0, 3.0, 1.0, 4.0),
        # 损失权重
        det_weight: float = 1.0,
        act_weight: float = 1.0,
        loc_weight: float = 10.0,
    ):
        self.input_channels = input_channels
        self.phase_channels = phase_channels
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_activities = num_activities
        self.use_phase = use_phase
        self.use_transformer = use_transformer
        self.num_heads = num_heads
        self.num_lstm_layers = num_lstm_layers
        self.dropout = dropout
        self.coord_range = coord_range
        self.det_weight = det_weight
        self.act_weight = act_weight
        self.loc_weight = loc_weight


# ============================================================================
# WSCP-Net 模型
# ============================================================================


class WSCPNet(BaseModel):
    """WSCP-Net: WiFi-based Smart Campus Perception Network"""

    def __init__(self, config: WSCPNetConfig):
        super().__init__()
        self.config = config

        # 相位编码分支
        if config.use_phase:
            phase_ch = (
                config.phase_channels if config.phase_channels is not None else config.input_channels
            )
            self.phase_encoder = nn.Sequential(
                nn.Conv1d(phase_ch, config.feature_dim // 2, 3, padding=1, bias=False),
                nn.BatchNorm1d(config.feature_dim // 2),
                nn.ReLU(inplace=True),
            )
            amp_channels = config.feature_dim // 2
        else:
            self.phase_encoder = None
            amp_channels = config.feature_dim

        # 幅度编码分支
        self.amp_encoder = nn.Sequential(
            nn.Conv1d(config.input_channels, amp_channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(amp_channels),
            nn.ReLU(inplace=True),
        )

        # 多尺度特征提取
        self.mfe = MultiScaleFeatureExtraction(
            in_channels=config.feature_dim,
            out_channels=config.feature_dim,
            scales=[3, 5, 7],
            use_dilation=True,
        )

        # 自适应注意力融合
        self.aafm = AdaptiveAttentionFusion(
            channels=config.feature_dim,
            reduction=16,
            use_spatial=True,
        )

        # 时序编码器
        self.temporal_encoder = TemporalEncoder(
            input_dim=config.feature_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_lstm_layers,
            dropout=config.dropout,
            use_transformer=config.use_transformer,
            num_heads=config.num_heads,
        )

        # 任务头
        self.detection_head = DetectionHead(
            input_dim=config.hidden_dim,
            hidden_dim=64,
            dropout=config.dropout,
        )

        self.activity_head = ActivityHead(
            input_dim=config.hidden_dim,
            num_classes=config.num_activities,
            hidden_dim=64,
            dropout=config.dropout,
        )

        self.localization_head = LocalizationHead(
            input_dim=config.hidden_dim,
            hidden_dim=64,
            dropout=config.dropout,
        )

        # 损失函数
        self.det_criterion = nn.BCEWithLogitsLoss()
        self.act_criterion = nn.CrossEntropyLoss()
        self.loc_criterion = nn.SmoothL1Loss()

    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """
        前向传播

        Args:
            batch: dict with 'amp' and optionally 'phase'

        Returns:
            dict with 'detection', 'activity', 'localization'
        """
        amp = batch["amp"]
        phase = batch.get("phase", None)

        # (B, T, C) -> (B, C, T)
        amp = amp.transpose(1, 2)

        # 幅度编码
        amp_feat = self.amp_encoder(amp)

        # 相位编码
        if self.config.use_phase and phase is not None:
            phase = phase.transpose(1, 2)
            phase_feat = self.phase_encoder(phase)
            feat = torch.cat([amp_feat, phase_feat], dim=1)
        else:
            feat = amp_feat

        # 多尺度特征提取
        feat = self.mfe(feat)

        # 注意力融合
        feat = self.aafm(feat)

        # 时序编码
        temporal_feat = self.temporal_encoder(feat)

        # 任务头
        return {
            "detection": self.detection_head(temporal_feat),
            "activity": self.activity_head(temporal_feat),
            "localization": self.localization_head(temporal_feat),
        }

    def get_loss(
        self,
        outputs: Dict[str, Tensor],
        targets: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """计算损失"""
        # 检测损失
        det_loss = self.det_criterion(outputs["detection"].squeeze(-1), targets["detection"].float())

        # 活动识别损失
        act_loss = self.act_criterion(outputs["activity"], targets["activity"])

        # 定位损失 (仅对有目标的样本)
        has_target = targets["detection"] > 0
        if has_target.any():
            loc_loss = self.loc_criterion(
                outputs["localization"][has_target], targets["localization"][has_target]
            )
        else:
            loc_loss = torch.tensor(0.0, device=outputs["detection"].device)

        # 加权总损失
        total_loss = (
            self.config.det_weight * det_loss
            + self.config.act_weight * act_loss
            + self.config.loc_weight * loc_loss
        )

        return {
            "total": total_loss,
            "det": det_loss,
            "act": act_loss,
            "loc": loc_loss,
        }

    def get_predictions(self, outputs: Dict[str, Tensor]) -> Dict[str, "np.ndarray"]:
        """提取预测结果"""
        import numpy as np

        return {
            "detection": (outputs["detection"].squeeze(-1) > 0).detach().cpu().numpy().astype(np.int64),
            "activity": outputs["activity"].argmax(dim=1).detach().cpu().numpy(),
            "localization": outputs["localization"].detach().cpu().numpy(),
        }

    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        info = super().get_model_info()
        info.update(
            {
                "use_phase": self.config.use_phase,
                "use_transformer": self.config.use_transformer,
                "feature_dim": self.config.feature_dim,
                "hidden_dim": self.config.hidden_dim,
            }
        )
        return info


def create_wscpnet(input_channels: int, phase_channels: Optional[int] = None, **kwargs) -> WSCPNet:
    """创建 WSCP-Net 模型的便捷函数"""
    config = WSCPNetConfig(input_channels=input_channels, phase_channels=phase_channels, **kwargs)
    return WSCPNet(config)
