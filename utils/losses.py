
import torch
import torch.nn as nn
import numpy as np


class NLLSurvLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bins: list | None = None
        self._bins_tensor: torch.Tensor | None = None
        self._frozen: bool = False

    # ------------------------------------------------------------------
    # 唯一的初始化入口：由编排器在折循环开始前调用一次
    # ------------------------------------------------------------------
    def init_bins_from_array(self, bins_array: np.ndarray):
        """
        bins_array: shape (n_bins+1,)，由外部 global_bins.npy 加载后传入。
        调用一次后冻结，后续折不得重新计算。
        """
        if self._frozen:
            return
        self.bins = bins_array.tolist()
        self._bins_tensor = torch.tensor(bins_array, dtype=torch.float32)
        self._frozen = True
        print(f"  [NLLSurvLoss] bins 已冻结: "
              f"{[f'{b:.2f}' for b in self.bins]}")

    def _check_ready(self):
        if self.bins is None:
            raise RuntimeError(
                "NLLSurvLoss: bins 未初始化。"
                "请在训练前调用 loss.init_bins_from_array(np.load('global_bins.npy'))"
            )

    def get_bins_tensor(self, device: torch.device) -> torch.Tensor:
        self._check_ready()
        return self._bins_tensor.to(device)

    # ------------------------------------------------------------------
    # 前向：完全向量化
    # ------------------------------------------------------------------
    def forward(
        self,
        hazards: torch.Tensor,   # (B, n_bins) logits
        events:  torch.Tensor,   # (B,) int  0=censored 1=event
        times:   torch.Tensor,   # (B,) float
    ) -> torch.Tensor:
        self._check_ready()
        device = hazards.device
        bins_t = self._bins_tensor.to(device)   # (n_bins+1,)

        B, n_bins = hazards.shape

        # bin 索引
        bin_idx = torch.bucketize(
            times, bins_t[1:-1], right=False
        ).clamp(0, n_bins - 1)                  # (B,)

        h = torch.sigmoid(hazards)              # (B, n_bins)  ∈ (0,1)

        # 累积 log 生存概率  log S(t) = Σ_{τ≤t} log(1-h(τ))
        log_surv = torch.log(1.0 - h + 1e-7).cumsum(dim=1)  # (B, n_bins)

        # 前一时刻的 log S：在 t=0 时为 0（S(-1)=1）
        # 用 pad 在最左列插一列 0
        log_surv_prev = torch.cat(
            [torch.zeros(B, 1, device=device), log_surv[:, :-1]], dim=1
        )                                        # (B, n_bins)

        # 按 bin_idx 取出对应时刻的值
        idx = bin_idx.unsqueeze(1)               # (B, 1)
        log_h_t      = torch.log(h.gather(1, idx).squeeze(1) + 1e-7)  # (B,)
        log_surv_t   = log_surv.gather(1, idx).squeeze(1)              # (B,)
        log_surv_t_1 = log_surv_prev.gather(1, idx).squeeze(1)         # (B,)

        ev = events.float()

        # 事件样本：-[log h(t) + log S(t-1)]
        # 删失样本：-log S(t)
        loss_event  = -(log_h_t + log_surv_t_1)
        loss_censor = -log_surv_t
        loss = ev * loss_event + (1.0 - ev) * loss_censor

        return loss.mean()