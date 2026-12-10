
import numpy as np
import torch
from typing import Optional


# -----------------------------------------------------------------------
# 内部工具
# -----------------------------------------------------------------------

def _to_numpy(*tensors):
    return [t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.array(t)
            for t in tensors]


def _risk_scores(hazards: np.ndarray) -> np.ndarray:
    """累积危险函数作为风险分数（越高风险越大）"""
    h = 1.0 / (1.0 + np.exp(-hazards))          # sigmoid
    return -np.log(1.0 - h + 1e-7).sum(axis=1)  # (N,)


def _survival_probs(hazards: np.ndarray) -> np.ndarray:
    """生存概率矩阵 S(t)，shape (N, n_bins)"""
    h = 1.0 / (1.0 + np.exp(-hazards))
    return np.cumprod(1.0 - h, axis=1)


def _bin_midpoints(bins: np.ndarray) -> np.ndarray:
    """bins 边界 → 各区间中点，shape (n_bins,)"""
    return (bins[:-1] + bins[1:]) / 2.0


def _km_censoring_curve(times: np.ndarray, events: np.ndarray) -> tuple:
    """
    KM 估计删失分布 G(t)=P(C>t)，用于 IPCW 加权。
    正确处理并列时间 (ties)：按唯一时间点聚合 risk set 与删失事件数。
    返回 (uniq_times_sorted, G_at_those_times)，G 为右连续阶梯函数在各唯一时间点的取值。
    """
    times  = np.asarray(times, dtype=float)
    events = np.asarray(events)
    cens   = (events == 0).astype(int)          # 1 = 被删失（删失分布的“事件”）

    order  = np.argsort(times, kind='mergesort')
    t_s    = times[order]
    c_s    = cens[order]
    N      = len(t_s)

    uniq_t = np.unique(t_s)
    G_vals = []
    G      = 1.0
    for ut in uniq_t:
        # 该时间点进入风险的样本数（time >= ut）
        n_risk = np.sum(t_s >= ut)
        # 该时间点发生的删失数（time == ut 且被删失）
        d_cens = np.sum((t_s == ut) & (c_s == 1))
        if n_risk > 0 and d_cens > 0:
            G *= (1.0 - d_cens / n_risk)
        G_vals.append(G)

    return uniq_t, np.asarray(G_vals)


def _get_G_at(t_query: float, t_sorted: np.ndarray, G_sorted: np.ndarray,
              g_floor: float = 0.05) -> float:
    """右连续阶梯：取 <= t_query 的最后一个唯一时间点的 G 值，并加下限截断。"""
    idx = np.searchsorted(t_sorted, t_query, side='right') - 1
    if idx < 0:
        return 1.0                              # t_query 早于所有观测，G=1
    idx = min(idx, len(G_sorted) - 1)
    return max(float(G_sorted[idx]), g_floor)


# -----------------------------------------------------------------------
# C-index（向量化，逻辑不变）
# -----------------------------------------------------------------------

def compute_c_index(
    hazards: np.ndarray,
    events:  np.ndarray,
    times:   np.ndarray,
) -> float:
    risk = _risk_scores(hazards)   # (N,)
    ev   = events.astype(bool)

    case_risk = risk[ev]           # (n_case,)
    case_time = times[ev]          # (n_case,)

    concordant   = 0.0
    permissible  = 0.0

    for ri, ti in zip(case_risk, case_time):
        ctrl_mask = (times > ti) | ((times == ti) & (~ev))
        n_ctrl = ctrl_mask.sum()
        if n_ctrl == 0:
            continue
        permissible += n_ctrl
        ctrl_risk = risk[ctrl_mask]
        concordant += (ctrl_risk < ri).sum() + 0.5 * (ctrl_risk == ri).sum()

    return float(concordant / permissible) if permissible > 0 else 0.5


# -----------------------------------------------------------------------
# IBS（修复后的 IPCW Brier Score）
# -----------------------------------------------------------------------

def compute_ibs(
    hazards:    np.ndarray,
    events:     np.ndarray,
    times:      np.ndarray,
    bins:       np.ndarray,
    ref_times:  Optional[np.ndarray] = None,
    ref_events: Optional[np.ndarray] = None,
    g_floor:    float = 0.05,
) -> float:
    """
    IPCW Integrated Brier Score。
    hazards/events/times : 测试集
    bins                 : 时间分箱边界 (n_bins+1,)
    ref_times/ref_events : 拟合删失分布 G(t) 的参考集（推荐传训练集）。
                           若为 None 则退回用测试集自身（不推荐，会有信息泄露）。
    g_floor              : IPCW 权重下限截断 1/G，G 不低于此值，防尾部爆炸。
    """
    surv      = _survival_probs(hazards)         # (N, n_bins)
    midpoints = _bin_midpoints(bins)             # (n_bins,)
    N         = len(times)

    # 删失分布用参考集（训练集）拟合
    if ref_times is None or ref_events is None:
        ref_times, ref_events = times, events
    t_s, G_s = _km_censoring_curve(ref_times, ref_events)

    # 评估时点裁剪到测试集时间范围内（严格内部），避免端点处无定义
    t_min, t_max = float(np.min(times)), float(np.max(times))
    valid = (midpoints > t_min) & (midpoints < t_max)
    eval_idx   = np.where(valid)[0]
    eval_times = midpoints[eval_idx]

    if len(eval_times) < 1:
        return float('nan')

    brier = []
    for col, t in zip(eval_idx, eval_times):
        G_t = _get_G_at(t, t_s, G_s, g_floor)
        bs  = 0.0
        for i in range(N):
            s_hat = surv[i, col]
            if times[i] > t:
                # 仍存活：真实生存=1，权重 1/G(t)
                bs += (1.0 - s_hat) ** 2 / G_t
            elif events[i] == 1:
                # t 之前已发生事件：真实生存=0，权重 1/G(t_i)
                G_ti = _get_G_at(times[i], t_s, G_s, g_floor)
                bs  += (0.0 - s_hat) ** 2 / G_ti
            else:
                # t 之前被删失：权重 0，不贡献（关键修复）
                pass
        brier.append(bs / N)

    if len(eval_times) < 2:
        return float(np.mean(brier))
    _trapz = getattr(np, 'trapezoid', None) or np.trapz   # NumPy 2.x / 1.x 兼容
    return float(
        _trapz(brier, eval_times) / (eval_times[-1] - eval_times[0] + 1e-6)
    )


# -----------------------------------------------------------------------
# time-AUC（逻辑不变）
# -----------------------------------------------------------------------

def compute_time_auc(
    hazards: np.ndarray,
    events:  np.ndarray,
    times:   np.ndarray,
    bins:    np.ndarray,
) -> float:
    risk      = _risk_scores(hazards)
    midpoints = _bin_midpoints(bins)
    ev        = events.astype(bool)

    aucs, weights = [], []
    for t in midpoints:
        case_idx    = np.where((times <= t) & ev)[0]
        control_idx = np.where(times > t)[0]
        if len(case_idx) == 0 or len(control_idx) == 0:
            continue
        total = len(case_idx) * len(control_idx)
        conc  = sum(
            (risk[i] > risk[control_idx]).sum()
            + 0.5 * (risk[i] == risk[control_idx]).sum()
            for i in case_idx
        )
        aucs.append(conc / total)
        weights.append(total)

    if not aucs:
        return 0.5
    return float(np.average(aucs, weights=weights))


# -----------------------------------------------------------------------
# 统一入口
# -----------------------------------------------------------------------

def compute_all_metrics(
    hazards:     torch.Tensor,
    events:      torch.Tensor,
    times:       torch.Tensor,
    bins_tensor: Optional[torch.Tensor] = None,
    ref_times:   Optional[torch.Tensor] = None,
    ref_events:  Optional[torch.Tensor] = None,
) -> dict:
    h, e, t = _to_numpy(hazards, events, times)
    result = {'c_index': compute_c_index(h, e, t)}

    if bins_tensor is not None:
        bins_np = bins_tensor.cpu().numpy() if isinstance(bins_tensor, torch.Tensor) \
                  else np.asarray(bins_tensor)
        rt = re = None
        if ref_times is not None and ref_events is not None:
            rt, re = _to_numpy(ref_times, ref_events)
        try:
            result['ibs']      = compute_ibs(h, e, t, bins_np,
                                             ref_times=rt, ref_events=re)
            result['time_auc'] = compute_time_auc(h, e, t, bins_np)
        except Exception as ex:
            print(f"  [警告] IBS/time-AUC 计算失败: {ex}")
            result['ibs'] = result['time_auc'] = float('nan')
    else:
        result['ibs'] = result['time_auc'] = float('nan')

    return result