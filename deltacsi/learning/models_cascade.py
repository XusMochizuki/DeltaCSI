"""
Cascade CSI 级联模型实现 - 共享编码器版本

两阶段级联架构:
- Frequency Compressor: 大卷积核频域压缩（替代间隔采样）
- Shared Encoder: 共享的多尺度卷积特征提取器
- Stage 1: 轻量级检测头
- Stage 2: 条件化定位器 (TCBN + BiLSTM + Attention)

特点:
- 大卷积核频域压缩：学习子载波聚合，替代粗暴的间隔采样
- AMP 编码器共享：Stage 1 和 Stage 2 共用同一个多尺度卷积
- TCBN: Type-Conditioned Batch Normalization
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .framework import BaseModel

# ============================================================================
# Cascade CSI 配置
# ============================================================================


class CascadeCSIConfig:
    """Cascade CSI 模型配置"""

    def __init__(
        self,
        # 输入维度
        amp_channels: int,
        phase_channels: Optional[int] = None,
        # 频域压缩（替代间隔采样）
        freq_compress: bool = True,  # 是否使用大卷积核压缩
        freq_kernel: int = 15,  # 大卷积核尺寸
        freq_reduction: int = 12,  # 压缩比例（类似 subcarrier_step）
        freq_mode: str = "learnable",  # 'learnable' 或 'stride'
        # 共享编码器
        shared_hidden: int = 96,
        shared_scales: List[int] = [3, 5, 7],
        # Stage 1 检测头
        det_hidden: int = 64,
        det_num_classes: int = 3,  # 0=no target, 1=small, 2=large
        # Stage 2 定位器
        loc_hidden: int = 96,
        loc_num_heads: int = 4,
        loc_num_lstm_layers: int = 2,
        # 消融开关
        use_phase: bool = True,  # 是否使用相位特征
        use_attention: bool = True,  # 是否使用注意力池化
        use_tcbn: bool = True,  # 是否使用 TCBN
        # 坐标范围
        coord_range: Tuple[float, float, float, float] = (1.0, 3.0, 1.0, 4.0),
        # 损失权重
        det_weight: float = 1.0,
        loc_weight: float = 10.0,
    ):
        self.amp_channels = amp_channels
        self.phase_channels = phase_channels
        self.freq_compress = freq_compress
        self.freq_kernel = freq_kernel
        self.freq_reduction = freq_reduction
        self.freq_mode = freq_mode
        self.shared_hidden = shared_hidden
        self.shared_scales = shared_scales
        self.det_hidden = det_hidden
        self.det_num_classes = det_num_classes
        self.loc_hidden = loc_hidden
        self.loc_num_heads = loc_num_heads
        self.loc_num_lstm_layers = loc_num_lstm_layers
        self.use_phase = use_phase
        self.use_attention = use_attention
        self.use_tcbn = use_tcbn
        self.coord_range = coord_range
        self.det_weight = det_weight
        self.loc_weight = loc_weight


# ============================================================================
# 频域压缩层（替代间隔采样）
# ============================================================================


class FrequencyCompressor(nn.Module):
    """
    频域压缩层 - 用大卷积核学习子载波聚合

    替代粗暴的间隔采样，让网络学习如何最优地聚合相邻子载波

    输入: (B, T, C) where C = n_antennas × n_subcarriers
    输出: (B, T, C') where C' = n_antennas × target_subcarriers

    两种模式:
    - learnable: Depthwise Conv + 学习权重聚合
    - stride: 大步长卷积直接降采样
    """

    def __init__(
        self,
        in_channels: int,  # 输入通道数 (n_antennas × n_subcarriers)
        n_subcarriers: int,  # 原始子载波数 (242)
        n_antennas: int = 3,  # 天线数
        reduction: int = 12,  # 压缩比例
        kernel_size: int = 15,  # 大卷积核尺寸
        mode: str = "learnable",  # 'learnable' 或 'stride'
    ):
        super().__init__()

        self.mode = mode
        self.reduction = reduction
        self.kernel_size = kernel_size
        self.n_subcarriers = n_subcarriers
        self.n_antennas = n_antennas
        self.in_channels = in_channels

        # 计算目标子载波数和输出通道数
        self.target_subcarriers = n_subcarriers // reduction
        self.out_channels = n_antennas * self.target_subcarriers

        if mode == "learnable":
            # 可学习聚合模式
            # 1. Depthwise Conv 沿子载波维度提取局部频域特征
            # 对每个天线独立处理
            self.depthwise = nn.Conv1d(
                n_antennas,
                n_antennas,
                kernel_size=kernel_size,
                stride=1,
                padding=kernel_size // 2,
                groups=n_antennas,  # Depthwise per antenna
                bias=False,
            )
            # 2. 池化层沿子载波维度降采样
            self.pool = nn.AvgPool1d(kernel_size=reduction, stride=reduction)

        else:  # stride mode
            # 大步长卷积直接降采样
            self.conv = nn.Conv1d(
                n_antennas,
                n_antennas,
                kernel_size=kernel_size,
                stride=reduction,
                padding=kernel_size // 2,
                groups=n_antennas,
                bias=False,
            )

        self.bn = nn.BatchNorm1d(n_antennas)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, T, C) where C = n_antennas × n_subcarriers
        Returns:
            (B, T, C') where C' = n_antennas × target_subcarriers
        """
        B, T, C = x.shape

        # Reshape: (B, T, C) -> (B, n_antennas, T, n_subcarriers)
        x = x.view(B, T, self.n_antennas, self.n_subcarriers)

        # Permute: (B, n_antennas, T, n_subcarriers) -> (B*n_antennas, T, n_subcarriers)
        # 实际上我们需要在子载波维度上做卷积，所以要把子载波当作序列维度
        x = x.permute(0, 2, 3, 1)  # (B, n_antennas, n_subcarriers, T)
        x = x.reshape(B * self.n_antennas, self.n_subcarriers, T)

        if self.mode == "learnable":
            # 在子载波维度上做 Depthwise Conv
            x = self.depthwise(x)  # (B*n_antennas, n_subcarriers, T)
            x = self.bn(x.view(B, self.n_antennas, -1)).view(B * self.n_antennas, -1, T)
            x = self.act(x)
            # 沿子载波维度池化降采样
            x = self.pool(x)  # (B*n_antennas, target_subcarriers, T)
        else:
            x = self.conv(x)  # (B*n_antennas, target_subcarriers, T)
            x = self.bn(x.view(B, self.n_antennas, -1)).view(B * self.n_antennas, -1, T)
            x = self.act(x)

        # Reshape back: (B*n_antennas, target_subcarriers, T) -> (B, T, n_antennas*target_subcarriers)
        x = x.view(B, self.n_antennas, self.target_subcarriers, T)
        x = x.permute(0, 3, 1, 2)  # (B, T, n_antennas, target_subcarriers)
        x = x.reshape(B, T, self.out_channels)

        return x


class FrequencyCompressorSimple(nn.Module):
    """
    简化版频域压缩层

    直接在通道维度上做大核卷积降维
    更简单高效，适合实际使用
    """

    def __init__(
        self,
        in_channels: int,  # 输入通道数 (n_antennas × n_subcarriers)
        out_channels: int,  # 输出通道数 (n_antennas × target_subcarriers)
        kernel_size: int = 15,
        reduction: int = 12,
    ):
        super().__init__()

        self.reduction = reduction

        # Depthwise 卷积：每个输入通道独立处理
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=in_channels,
            bias=False,
        )

        # Pointwise 卷积：通道混合 + 降维
        self.pointwise = nn.Conv1d(in_channels, out_channels, 1, bias=False)

        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, T, C) where C = n_antennas × n_subcarriers
        Returns:
            (B, T, C') where C' = n_antennas × target_subcarriers
        """
        # (B, T, C) -> (B, C, T) for conv1d
        x = x.transpose(1, 2)

        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)

        # (B, C', T) -> (B, T, C')
        x = x.transpose(1, 2)
        return x


# ============================================================================
# 共享编码器
# ============================================================================


class SharedAMPEncoder(nn.Module):
    """共享的 AMP 多尺度卷积编码器

    Stage 1 和 Stage 2 共用，提取幅度特征
    使用并行多尺度卷积 (kernel=3, 5, 7)
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 96,
        scales: List[int] = [3, 5, 7],
    ):
        super().__init__()

        branch_ch = hidden_dim // len(scales)

        # 并行多尺度卷积
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(in_channels, branch_ch, k, padding=k // 2, bias=False),
                    nn.BatchNorm1d(branch_ch),
                    nn.ReLU(inplace=True),
                )
                for k in scales
            ]
        )

        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, 1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, C, T) amplitude features
        Returns:
            (B, hidden_dim, T) encoded features
        """
        features = [branch(x) for branch in self.branches]
        out = torch.cat(features, dim=1)
        return self.fusion(out)


class PhaseEncoder(nn.Module):
    """相位编码器

    单独处理相位差特征
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 48,
        scales: List[int] = [3, 5, 7],
    ):
        super().__init__()

        branch_ch = hidden_dim // len(scales)

        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(in_channels, branch_ch, k, padding=k // 2, bias=False),
                    nn.BatchNorm1d(branch_ch),
                    nn.ReLU(inplace=True),
                )
                for k in scales
            ]
        )

        self.fusion = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, 1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, C, T) phase features
        Returns:
            (B, hidden_dim, T) encoded features
        """
        features = [branch(x) for branch in self.branches]
        out = torch.cat(features, dim=1)
        return self.fusion(out)


# ============================================================================
# Stage 1: 检测头
# ============================================================================


class DetectionHead(nn.Module):
    """Stage 1 检测头

    接收共享编码器的输出，进行目标检测/分类
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 64,
        num_classes: int = 3,
    ):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, C, T) shared encoder output
        Returns:
            (B, num_classes) logits
        """
        x = self.features(x)
        x = self.pool(x).squeeze(-1)
        return self.classifier(x)


# ============================================================================
# Stage 2: 条件化定位器
# ============================================================================


class TypeConditionedBN(nn.Module):
    """Type-Conditioned Batch Normalization

    根据目标类型动态调整归一化参数
    接收软标签（softmax 概率）进行加权混合
    """

    def __init__(self, num_features: int, num_types: int = 3):
        super().__init__()

        self.bn = nn.BatchNorm1d(num_features, affine=False)

        # 每种类型有独立的 gamma 和 beta
        self.gamma = nn.Parameter(torch.ones(num_types, num_features))
        self.beta = nn.Parameter(torch.zeros(num_types, num_features))

    def forward(self, x: Tensor, type_conf: Tensor) -> Tensor:
        """
        Args:
            x: (B, C, T)
            type_conf: (B, num_types) 软标签概率（softmax 输出）
        Returns:
            (B, C, T) normalized
        """
        x = self.bn(x)

        # 加权混合不同类型的 gamma 和 beta
        gamma = (type_conf @ self.gamma).unsqueeze(-1)  # (B, C, 1)
        beta = (type_conf @ self.beta).unsqueeze(-1)  # (B, C, 1)

        return gamma * x + beta


class AttentionPool(nn.Module):
    """注意力池化"""

    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.query = nn.Parameter(torch.randn(1, 1, hidden_dim))

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, T, C)
        Returns:
            (B, C)
        """
        B = x.size(0)
        query = self.query.expand(B, -1, -1)  # (B, 1, C)

        out, _ = self.attention(query, x, x)
        return out.squeeze(1)  # (B, C)


class TypeConditionedLocalizer(nn.Module):
    """条件化定位器 (Stage 2)

    接收共享编码器的输出（或缓存的特征），进行定位回归
    仅对有目标的样本进行定位（type 1 或 type 2）

    支持消融选项：
    - use_attention: 注意力池化 vs 平均池化
    - use_tcbn: TCBN vs 普通 BN
    """

    def __init__(
        self,
        amp_channels: int,  # 共享编码器的输出通道数
        phase_channels: Optional[int] = None,  # 相位编码器的输出通道数
        hidden_dim: int = 96,
        num_heads: int = 4,
        num_lstm_layers: int = 2,
        use_phase: bool = True,
        use_attention: bool = True,
        use_tcbn: bool = True,
        num_types: int = 3,
    ):
        super().__init__()

        self.use_phase = use_phase
        self.use_attention = use_attention
        self.use_tcbn = use_tcbn
        self.hidden_dim = hidden_dim

        # 输入融合层（合并 AMP 和 Phase 特征）
        if use_phase and phase_channels is not None:
            total_channels = amp_channels + phase_channels
        else:
            total_channels = amp_channels

        self.input_proj = nn.Sequential(
            nn.Conv1d(total_channels, hidden_dim, 1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        # TCBN 或普通 BN
        if use_tcbn:
            self.tcbn = TypeConditionedBN(hidden_dim, num_types)
        else:
            self.tcbn = None  # 使用普通 BN（在 input_proj 中已有）

        # BiLSTM
        self.lstm = nn.LSTM(
            hidden_dim,
            hidden_dim // 2,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=True,
        )

        # 池化层：注意力池化 或 平均池化
        if use_attention:
            self.pool = AttentionPool(hidden_dim, num_heads)
        else:
            self.pool = nn.AdaptiveAvgPool1d(1)  # 平均池化

        # 回归头
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 2),
            nn.Sigmoid(),
        )

    def forward(self, amp_feat: Tensor, phase_feat: Optional[Tensor], type_conf: Tensor) -> Tensor:
        """
        Args:
            amp_feat: (B, C, T) 共享编码器的 AMP 特征
            phase_feat: (B, C, T) 相位特征 (可选)
            type_conf: (B, num_types) 软标签概率
        Returns:
            (B, 2) coordinates
        """
        # 融合特征
        if self.use_phase and phase_feat is not None:
            feat = torch.cat([amp_feat, phase_feat], dim=1)
        else:
            feat = amp_feat

        # 投影到 hidden_dim
        feat = self.input_proj(feat)

        # TCBN 或跳过（input_proj 已有 BN）
        if self.use_tcbn and self.tcbn is not None:
            feat = self.tcbn(feat, type_conf)

        # (B, C, T) -> (B, T, C)
        feat = feat.transpose(1, 2)

        # BiLSTM
        feat, _ = self.lstm(feat)

        # 池化
        if self.use_attention:
            feat = self.pool(feat)  # (B, C)
        else:
            # 平均池化: (B, T, C) -> (B, C, T) -> pool -> (B, C, 1) -> squeeze
            feat = feat.transpose(1, 2)  # (B, C, T)
            feat = self.pool(feat).squeeze(-1)  # (B, C)

        # 回归
        return self.regressor(feat)


# ============================================================================
# Cascade CSI 模型 (共享编码器版本)
# ============================================================================


class CascadeCSI(BaseModel):
    """Cascade CSI 级联模型 (共享编码器版本)

    架构：
    - Frequency Compressor: 大卷积核频域压缩（替代间隔采样）
    - Shared AMP Encoder: 多尺度卷积 (3, 5, 7)，Stage 1 和 Stage 2 共享
    - Phase Encoder: 单独的相位编码器 (可选)
    - Stage 1 Head: 检测/分类头
    - Stage 2 Localizer: TCBN + BiLSTM + Attention 定位器

    训练策略：
    - Stage 2 使用 Ground-Truth 类型的 one-hot 作为输入
    - 推理时使用 Stage 1 的 softmax 概率
    - 特征缓存：Stage 1 编码后的特征可直接传递给 Stage 2
    """

    def __init__(self, config: CascadeCSIConfig):
        super().__init__()
        self.config = config

        # 频域压缩层（替代间隔采样）
        if config.freq_compress:
            # 压缩后的通道数
            compressed_amp_channels = 3 * (242 // config.freq_reduction)  # 3 antennas
            compressed_phase_channels = 2 * (242 // config.freq_reduction)  # 2 phase differences

            self.freq_compressor = FrequencyCompressorSimple(
                in_channels=config.amp_channels,
                out_channels=compressed_amp_channels,
                kernel_size=config.freq_kernel,
                reduction=config.freq_reduction,
            )
        else:
            self.freq_compressor = None
            compressed_amp_channels = config.amp_channels
            compressed_phase_channels = config.phase_channels

        # 共享 AMP 编码器
        self.amp_encoder = SharedAMPEncoder(
            in_channels=compressed_amp_channels,
            hidden_dim=config.shared_hidden,
            scales=config.shared_scales,
        )

        # 相位编码器 (可选)
        if config.use_phase and config.phase_channels is not None:
            # 相位也需要压缩
            if config.freq_compress:
                self.phase_compressor = FrequencyCompressorSimple(
                    in_channels=config.phase_channels,
                    out_channels=compressed_phase_channels,
                    kernel_size=config.freq_kernel,
                    reduction=config.freq_reduction,
                )
            else:
                self.phase_compressor = None
                compressed_phase_channels = config.phase_channels

            self.phase_encoder = PhaseEncoder(
                in_channels=compressed_phase_channels,
                hidden_dim=config.shared_hidden // 2,
                scales=config.shared_scales,
            )
            phase_channels_out = config.shared_hidden // 2
        else:
            self.phase_encoder = None
            self.phase_compressor = None
            phase_channels_out = None

        # Stage 1: 检测头
        self.detector = DetectionHead(
            in_channels=config.shared_hidden,
            hidden_dim=config.det_hidden,
            num_classes=config.det_num_classes,
        )

        # Stage 2: 定位器
        self.localizer = TypeConditionedLocalizer(
            amp_channels=config.shared_hidden,
            phase_channels=phase_channels_out,
            hidden_dim=config.loc_hidden,
            num_heads=config.loc_num_heads,
            num_lstm_layers=config.loc_num_lstm_layers,
            use_phase=config.use_phase,
            use_attention=config.use_attention,
            use_tcbn=config.use_tcbn,
            num_types=config.det_num_classes,
        )

        # 损失函数
        self.det_criterion = nn.CrossEntropyLoss()
        self.loc_criterion = nn.SmoothL1Loss()

    def encode_amp(self, amp: Tensor) -> Tensor:
        """编码 AMP 特征 (可供外部调用)
        Args:
            amp: (B, T, C) where C = n_antennas × n_subcarriers
        """
        if self.freq_compressor is not None:
            amp = self.freq_compressor(amp)  # (B, T, C')
        # 转换为 (B, C, T) 给编码器
        amp = amp.transpose(1, 2)
        return self.amp_encoder(amp)

    def encode_phase(self, phase: Tensor) -> Tensor:
        """编码相位特征 (可供外部调用)
        Args:
            phase: (B, T, C) where C = 2 × n_subcarriers
        """
        if self.phase_compressor is not None:
            phase = self.phase_compressor(phase)  # (B, T, C')
        if self.phase_encoder is not None:
            # 转换为 (B, C, T) 给编码器
            phase = phase.transpose(1, 2)
            return self.phase_encoder(phase)
        return None

    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """
        前向传播（推理模式）

        Args:
            batch: dict with 'amp' (B, T, C) and optionally 'phase' (B, T, C)

        Returns:
            dict with 'detection', 'activity', 'localization'
        """
        amp = batch["amp"]  # (B, T, C)
        phase = batch.get("phase")  # (B, T, C)

        B = amp.size(0)

        # 共享编码器: AMP
        amp_feat = self.encode_amp(amp)  # (B, shared_hidden, T)

        # 相位编码 (可选)
        phase_feat = self.encode_phase(phase) if phase is not None else None

        # Stage 1: 检测 (使用共享编码器的输出)
        det_logits = self.detector(amp_feat)
        det_prob = F.softmax(det_logits, dim=1)  # 软标签

        # 初始化定位输出 (AMP 兼容)
        loc_pred = torch.zeros(B, 2, device=amp.device, dtype=amp.dtype)

        # Stage 2: 仅对有目标的样本定位
        has_target = det_prob[:, 0] < 0.5  # P(type 0) < 0.5 则认为有目标
        if has_target.any():
            loc_out = self.localizer(
                amp_feat[has_target],
                phase_feat[has_target] if phase_feat is not None else None,
                det_prob[has_target],
            )
            loc_pred[has_target] = loc_out.to(loc_pred.dtype)

        return {
            "detection": det_logits,
            "activity": det_logits,
            "localization": loc_pred,
        }

    def forward_train(
        self,
        batch: Dict[str, Tensor],
        targets: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """
        训练模式前向传播

        Stage 2 使用 Ground-Truth 类型的 one-hot 作为输入
        仅对有目标（type 1 或 2）的样本计算定位损失
        """
        amp = batch["amp"]  # (B, T, C)
        phase = batch.get("phase")  # (B, T, C)

        B = amp.size(0)

        # 共享编码器: AMP (只需计算一次)
        amp_feat = self.encode_amp(amp)

        # 相位编码 (可选)
        phase_feat = self.encode_phase(phase) if phase is not None else None

        # Stage 1: 检测
        det_logits = self.detector(amp_feat)

        # Stage 2: 使用 GT 类型的 one-hot
        gt_type = targets["activity"]  # (B,)
        has_target = gt_type > 0  # type 1 或 2

        # 初始化定位输出 (AMP 兼容)
        loc_pred = torch.zeros(B, 2, device=amp.device, dtype=amp.dtype)
        if has_target.any():
            # GT 类型的 one-hot
            gt_type_onehot = F.one_hot(gt_type[has_target], num_classes=3).float()
            loc_out = self.localizer(
                amp_feat[has_target],
                phase_feat[has_target] if phase_feat is not None else None,
                gt_type_onehot,
            )
            loc_pred[has_target] = loc_out.to(loc_pred.dtype)

        return {
            "detection": det_logits,
            "activity": det_logits,
            "localization": loc_pred,
        }

    def get_loss(
        self,
        outputs: Dict[str, Tensor],
        targets: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """计算损失"""
        # 检测/活动损失
        det_loss = self.det_criterion(outputs["detection"], targets["activity"])

        # 定位损失 (仅对有目标的样本)
        has_target = targets["detection"] > 0
        if has_target.any():
            loc_loss = self.loc_criterion(
                outputs["localization"][has_target], targets["localization"][has_target]
            )
        else:
            loc_loss = torch.tensor(0.0, device=outputs["detection"].device)

        total_loss = self.config.det_weight * det_loss + self.config.loc_weight * loc_loss

        return {
            "total": total_loss,
            "det": det_loss,
            "loc": loc_loss,
        }

    def get_predictions(self, outputs: Dict[str, Tensor]) -> Dict[str, "np.ndarray"]:
        """提取预测结果"""
        import numpy as np

        det_pred = outputs["detection"].argmax(dim=1)

        return {
            "detection": (det_pred > 0).detach().cpu().numpy().astype(np.int64),
            "activity": det_pred.detach().cpu().numpy(),
            "localization": outputs["localization"].detach().cpu().numpy(),
        }

    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        info = super().get_model_info()

        # 分别统计各部分参数
        compressor_params = 0
        if self.freq_compressor is not None:
            compressor_params = sum(
                p.numel() for p in self.freq_compressor.parameters() if p.requires_grad
            )
        if self.phase_compressor is not None:
            compressor_params += sum(
                p.numel() for p in self.phase_compressor.parameters() if p.requires_grad
            )

        encoder_params = sum(p.numel() for p in self.amp_encoder.parameters() if p.requires_grad)
        phase_params = (
            sum(p.numel() for p in self.phase_encoder.parameters() if p.requires_grad)
            if self.phase_encoder
            else 0
        )
        det_params = sum(p.numel() for p in self.detector.parameters() if p.requires_grad)
        loc_params = sum(p.numel() for p in self.localizer.parameters() if p.requires_grad)

        info.update(
            {
                "architecture": "CascadeCSI (Shared Encoder + Freq Compressor)",
                "use_phase": self.config.use_phase,
                "freq_compress": self.config.freq_compress,
                "compressor_params": compressor_params,
                "encoder_params": encoder_params,
                "phase_encoder_params": phase_params,
                "det_params": det_params,
                "loc_params": loc_params,
            }
        )
        return info


def create_cascade_csi(amp_channels: int, phase_channels: Optional[int] = None, **kwargs) -> CascadeCSI:
    """创建 Cascade CSI 模型的便捷函数"""
    config = CascadeCSIConfig(amp_channels=amp_channels, phase_channels=phase_channels, **kwargs)
    return CascadeCSI(config)
