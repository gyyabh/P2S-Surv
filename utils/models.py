
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List


# -----------------------------------------------------------------------
# 1. HGNNLayer
# -----------------------------------------------------------------------

class HGNNLayer(nn.Module):
    """
    超图卷积：X' = σ( D_v^{-1/2} H D_e^{-1} H^T D_v^{-1/2} X Θ )
    残差连接 + LayerNorm + GELU + Dropout
    """
    def __init__(self, feature_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.theta   = nn.Linear(feature_dim, feature_dim, bias=False)
        nn.init.eye_(self.theta.weight)
        self.norm    = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        # X: (K, D)   H: (K, E)
        D_v     = H.sum(dim=1).clamp(min=1e-6)       # (K,)
        D_v_inv = D_v.pow(-0.5)
        D_e     = H.sum(dim=0).clamp(min=1e-6)       # (E,)
        D_e_inv = D_e.pow(-1)

        X_proj  = self.theta(X)                       # (K, D)
        X_norm  = D_v_inv.unsqueeze(-1) * X_proj      # (K, D)
        E_feat  = H.t() @ X_norm                      # (E, D)
        E_feat  = D_e_inv.unsqueeze(-1) * E_feat      # (E, D)
        out     = H @ E_feat                          # (K, D)
        out     = D_v_inv.unsqueeze(-1) * out         # (K, D)

        return F.gelu(self.norm(X + self.dropout(out)))


# -----------------------------------------------------------------------
# 2. DualStreamHGNN
# -----------------------------------------------------------------------

class DualStreamHGNN(nn.Module):
    def __init__(self, feature_dim: int = 512,
                 n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.sem_layers = nn.ModuleList(
            [HGNNLayer(feature_dim, dropout) for _ in range(n_layers)])
        self.spa_layers = nn.ModuleList(
            [HGNNLayer(feature_dim, dropout) for _ in range(n_layers)])
        self.fusion = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
        )

    def forward(self, X: torch.Tensor,
                H_sem: torch.Tensor,
                H_spa: torch.Tensor) -> torch.Tensor:
        X_sem = X
        for layer in self.sem_layers:
            X_sem = layer(X_sem, H_sem)

        X_spa = X
        for layer in self.spa_layers:
            X_spa = layer(X_spa, H_spa)

        return self.fusion(torch.cat([X_sem, X_spa], dim=-1))  # (K, D)


# -----------------------------------------------------------------------
# 3. FeatureProjector  ← 核心修改：BatchNorm1d → LayerNorm
# -----------------------------------------------------------------------

class FeatureProjector(nn.Module):
    """
    原版使用 BatchNorm1d，在 batch_size=1 时统计量退化为单样本估计（等同随机噪声）。
    改为 LayerNorm：对每个样本独立归一化，batch size 无关。
    """
    def __init__(self, input_dim: int = 512,
                 output_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),   # ← 替换 BatchNorm1d
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, K, D) 或 (K, D)
        if x.dim() == 3:
            B, K, D = x.shape
            return self.proj(x.reshape(B * K, D)).reshape(B, K, -1)
        return self.proj(x)


# -----------------------------------------------------------------------
# 4. GatedAttentionPooling (ABMIL)
# -----------------------------------------------------------------------

class GatedAttentionPooling(nn.Module):
    def __init__(self, feature_dim: int = 512, hidden_dim: int = 256):
        super().__init__()
        self.V = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.Tanh())
        self.U = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.Sigmoid())
        self.w = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, K, D)
        scores  = self.w(self.V(x) * self.U(x)).squeeze(-1)  # (B, K)
        weights = F.softmax(scores, dim=1)                    # (B, K)
        agg     = torch.bmm(weights.unsqueeze(1), x).squeeze(1)  # (B, D)
        return agg, weights


# -----------------------------------------------------------------------
# 5. DiscreteRiskHead
# -----------------------------------------------------------------------

class DiscreteRiskHead(nn.Module):
    def __init__(self, input_dim: int = 512, n_bins: int = 4,
                 hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_bins),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# -----------------------------------------------------------------------
# 6. 纯 ABMIL 基线（消融用，不含超图）
# -----------------------------------------------------------------------

class ABMILSurvivalModel(nn.Module):
    """
    消融基线：直接在原型特征上做注意力池化，不使用超图。
    用于验证超图结构是否真的带来了提升。
    """
    def __init__(self, feature_dim: int = 512, n_bins: int = 4,
                 hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.projector = FeatureProjector(feature_dim, feature_dim, dropout=0.1)
        self.attention = GatedAttentionPooling(feature_dim, hidden_dim)
        self.risk_head = DiscreteRiskHead(feature_dim, n_bins, hidden_dim, dropout)

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"ABMILSurvivalModel | 可训练参数: {trainable/1e6:.2f}M")

    def forward(self, prototypes: torch.Tensor,
                H_sem_list=None, H_spa_list=None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        # prototypes: (B, K, D)，超图参数忽略（接口兼容）
        projected      = self.projector(prototypes)
        wsi_feat, attn = self.attention(projected)
        hazards        = self.risk_head(wsi_feat)
        return hazards, attn


# -----------------------------------------------------------------------
# 7. 完整双流 HGNN 模型
# -----------------------------------------------------------------------

class HGNNSurvivalModel(nn.Module):
    def __init__(self, feature_dim: int = 512, n_hgnn_layers: int = 2,
                 attention_hidden_dim: int = 256, n_bins: int = 4,
                 risk_hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.hgnn      = DualStreamHGNN(feature_dim, n_hgnn_layers, dropout=0.1)
        self.projector = FeatureProjector(feature_dim, feature_dim, dropout=0.1)
        self.attention = GatedAttentionPooling(feature_dim, attention_hidden_dim)
        self.risk_head = DiscreteRiskHead(feature_dim, n_bins,
                                          risk_hidden_dim, dropout)

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"HGNNSurvivalModel  | layers={n_hgnn_layers} bins={n_bins} "
              f"| 可训练参数: {trainable/1e6:.2f}M")

    def forward(
        self,
        prototypes:  torch.Tensor,        # (B, K, D)
        H_sem_list:  List[torch.Tensor],  # list of (K, K)
        H_spa_list:  List[torch.Tensor],  # list of (K, E_i)，E_i 可变
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        B = prototypes.shape[0]
        enhanced_list = []
        for i in range(B):
            X     = prototypes[i]                    # (K, D)
            H_sem = H_sem_list[i].to(X.device)
            H_spa = H_spa_list[i].to(X.device)
            enhanced_list.append(self.hgnn(X, H_sem, H_spa))

        enhanced  = torch.stack(enhanced_list, dim=0)  # (B, K, D)
        projected = self.projector(enhanced)            # (B, K, D)
        wsi_feat, attn = self.attention(projected)      # (B, D), (B, K)
        hazards   = self.risk_head(wsi_feat)            # (B, n_bins)
        return hazards, attn
