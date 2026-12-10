import os
os.environ["PYTORCH_NVFUSER_DISABLE"] = "1"

import gc
import json
import math
import argparse
import pickle
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent))
from utils.models           import HGNNSurvivalModel
from utils.losses           import NLLSurvLoss
from utils.survival_metrics import compute_all_metrics


# -----------------------------------------------------------------------
# Dataset / Collate
# -----------------------------------------------------------------------

class HypergraphDataset(Dataset):
    def __init__(self, df: pd.DataFrame, hypergraph_dir: str):
        self.hg_dir  = Path(hypergraph_dir)
        self.records = []
        missing = []
        for _, row in df.iterrows():
            p = self.hg_dir / f"{row['wsi_name']}.pkl"
            if p.exists():
                self.records.append({
                    'wsi_name': str(row['wsi_name']),
                    'event':    int(row['event']),
                    'time':     float(row['time']),
                })
            else:
                missing.append(row['wsi_name'])
        if not self.records:
            raise ValueError(f'No matching hypergraphs under {self.hg_dir}')
        if missing:
            print(f"  [警告] 缺失超图文件 {len(missing)} 个")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        with open(self.hg_dir / f"{r['wsi_name']}.pkl", 'rb') as f:
            d = pickle.load(f)
        def to_t(x):
            return x if isinstance(x, torch.Tensor) \
                else torch.tensor(x, dtype=torch.float32)
        return {
            'prototypes': to_t(d['prototypes']).float(),
            'H_sem':      to_t(d['H_sem']).float(),
            'H_spa':      to_t(d['H_spa']).float(),
            'event':      r['event'],
            'time':       r['time'],
            'wsi_name':   r['wsi_name'],
        }


def collate_fn(batch):
    return {
        'prototypes': torch.stack([b['prototypes'] for b in batch]),
        'H_sem_list': [b['H_sem'] for b in batch],
        'H_spa_list': [b['H_spa'] for b in batch],
        'events':     torch.tensor([b['event'] for b in batch], dtype=torch.long),
        'times':      torch.tensor([b['time']  for b in batch], dtype=torch.float32),
        'wsi_names':  [b['wsi_name'] for b in batch],
    }


# -----------------------------------------------------------------------
# ★ 主动健康监控
# -----------------------------------------------------------------------

def scan_bn_layers(model: nn.Module) -> list:
    """BN 残留扫描：检查模型中是否还有 BatchNorm1d"""
    bn_layers = []
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm1d):
            bn_layers.append(name)
    return bn_layers


def compute_grad_norm(model: nn.Module) -> float:
    """计算当前梯度的总 L2 范数"""
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5


class TrainingHealthMonitor:

    def __init__(
        self,
        grad_norm_threshold:   float = 5.0,
        overfit_gap_threshold: float = 0.15,
        overfit_window:        int   = 5,
        lr_reduce_factor:      float = 0.5,
        lr_min:                float = 1e-6,
        dropout_increase_step: float = 0.05,
        dropout_max:           float = 0.6,
    ):
        self.grad_norm_threshold   = grad_norm_threshold
        self.overfit_gap_threshold = overfit_gap_threshold
        self.overfit_window        = overfit_window
        self.lr_reduce_factor      = lr_reduce_factor
        self.lr_min                = lr_min
        self.dropout_increase_step = dropout_increase_step
        self.dropout_max           = dropout_max
        self.events: list          = []

    def check_gradient(self, epoch: int, grad_norm: float, optimizer) -> str:
        if grad_norm <= self.grad_norm_threshold:
            return ''
        old_lr = optimizer.param_groups[0]['lr']
        new_lr = max(old_lr * self.lr_reduce_factor, self.lr_min)
        for pg in optimizer.param_groups:
            pg['lr'] = new_lr
        msg = (f"Ep{epoch+1} 梯度范数={grad_norm:.2f}>{self.grad_norm_threshold}，"
               f"lr: {old_lr:.2e} → {new_lr:.2e}")
        self.events.append({'epoch': epoch+1, 'type': 'grad_norm', 'detail': msg})
        print(f"  [健康监控] ⚠ {msg}")
        return msg

    def check_overfitting(
        self,
        epoch:        int,
        train_c_hist: list,
        val_c_hist:   list,
        model:        nn.Module,
        current_dropout: float,
    ) -> tuple:
        w = self.overfit_window
        if len(train_c_hist) < w or len(val_c_hist) < w:
            return '', current_dropout
        recent_gaps = [
            train_c_hist[-w+i] - val_c_hist[-w+i]
            for i in range(w)
        ]
        if not all(g > self.overfit_gap_threshold for g in recent_gaps):
            return '', current_dropout
        new_dropout = min(current_dropout + self.dropout_increase_step,
                          self.dropout_max)
        if new_dropout <= current_dropout:
            return '', current_dropout
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.p = new_dropout
        msg = (f"Ep{epoch+1} 过拟合检测：近{w}epoch gap均值="
               f"{np.mean(recent_gaps):.3f}>{self.overfit_gap_threshold}，"
               f"dropout: {current_dropout:.2f} → {new_dropout:.2f}")
        self.events.append({'epoch': epoch+1, 'type': 'overfitting', 'detail': msg})
        print(f"  [健康监控] ⚠ {msg}")
        return msg, new_dropout

    def summary(self) -> dict:
        return {
            'total_interventions': len(self.events),
            'grad_norm_events':    sum(1 for e in self.events if e['type'] == 'grad_norm'),
            'overfit_events':      sum(1 for e in self.events if e['type'] == 'overfitting'),
            'events':              self.events,
        }


# -----------------------------------------------------------------------
# 学习率调度
# -----------------------------------------------------------------------

def get_scheduler(optimizer, warmup, total):
    def lr_fn(ep):
        if ep < warmup:
            return (ep + 1) / max(1, warmup)
        prog = (ep - warmup) / max(1, total - warmup)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * prog)))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_fn)


# -----------------------------------------------------------------------
# 训练 / 评估
# -----------------------------------------------------------------------

def train_epoch(model, loader, criterion, optimizer, scaler,
                device, accumulate_steps, max_grad_norm):
    model.train()
    total_loss = 0.0
    all_h, all_e, all_t = [], [], []
    optimizer.zero_grad()
    last_grad_norm = 0.0

    for step, batch in enumerate(tqdm(loader, desc='  train', leave=False)):
        protos = batch['prototypes'].to(device)
        events = batch['events'].to(device)
        times  = batch['times'].to(device)
        with autocast():
            hazards, _ = model(protos, batch['H_sem_list'], batch['H_spa_list'])
            loss = criterion(hazards, events, times) / accumulate_steps
        scaler.scale(loss).backward()

        if (step + 1) % accumulate_steps == 0:
            scaler.unscale_(optimizer)
            last_grad_norm = compute_grad_norm(model)
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer); scaler.update(); optimizer.zero_grad()

        total_loss += loss.item() * accumulate_steps
        all_h.append(hazards.detach().cpu())
        all_e.append(events.cpu())
        all_t.append(times.cpu())

    if (step + 1) % accumulate_steps != 0:
        scaler.unscale_(optimizer)
        last_grad_norm = compute_grad_norm(model)
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad()

    all_h = torch.cat(all_h); all_e = torch.cat(all_e); all_t = torch.cat(all_t)
    c_index = compute_all_metrics(all_h, all_e, all_t)['c_index']
    return total_loss / len(loader), c_index, last_grad_norm


def evaluate(model, loader, criterion, device, bins_tensor,
             ref_times=None, ref_events=None):
    model.eval()
    total_loss = 0.0
    all_h, all_e, all_t = [], [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc='  eval', leave=False):
            protos = batch['prototypes'].to(device)
            events = batch['events'].to(device)
            times  = batch['times'].to(device)
            hazards, _ = model(protos, batch['H_sem_list'], batch['H_spa_list'])
            total_loss += criterion(hazards, events, times).item()
            all_h.append(hazards.cpu()); all_e.append(events.cpu()); all_t.append(times.cpu())
    all_h = torch.cat(all_h); all_e = torch.cat(all_e); all_t = torch.cat(all_t)
    return total_loss / len(loader), compute_all_metrics(
        all_h, all_e, all_t, bins_tensor,
        ref_times=ref_times, ref_events=ref_events)


# -----------------------------------------------------------------------
# 单折训练
# -----------------------------------------------------------------------

def train_fold(fold_idx, train_df, val_df, test_df,
               criterion, bins_tensor, args, fold_out):
    if len(bins_tensor) != args.n_bins + 1:
        raise ValueError(f'n_bins={args.n_bins} does not match {len(bins_tensor)-1} split intervals')
    fold_out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"  train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")

    dl_kw = dict(batch_size=args.batch_size, collate_fn=collate_fn,
                 num_workers=args.num_workers, pin_memory=True)
    train_loader = DataLoader(
        HypergraphDataset(train_df, args.hypergraph_dir), shuffle=True,  **dl_kw)
    val_loader   = DataLoader(
        HypergraphDataset(val_df,   args.hypergraph_dir), shuffle=False, **dl_kw)
    test_loader  = DataLoader(
        HypergraphDataset(test_df,  args.hypergraph_dir), shuffle=False, **dl_kw)

    # 删失分布参考集（训练集 time/event），供 IPCW IBS 拟合 G(t)
    ref_times  = torch.tensor(train_df['time'].astype(float).values,
                              dtype=torch.float32)
    ref_events = torch.tensor(train_df['event'].astype(int).values,
                              dtype=torch.long)

    model = HGNNSurvivalModel(
        feature_dim          = args.feature_dim,
        n_hgnn_layers        = args.n_hgnn_layers,
        attention_hidden_dim = args.attention_hidden_dim,
        n_bins               = args.n_bins,
        risk_hidden_dim      = args.risk_hidden_dim,
        dropout              = args.dropout,
    ).to(device)

    # BN 残留扫描
    bn_found = scan_bn_layers(model)
    if bn_found:
        raise RuntimeError(
            f"[健康监控] 发现 BatchNorm1d 层: {bn_found}\n"
            "请在 utils/models.py 中将其替换为 LayerNorm！"
        )
    print(f"  [健康监控] ✓ 无 BatchNorm1d 层")

    optimizer    = optim.AdamW(model.parameters(),
                               lr=args.lr, weight_decay=args.weight_decay)
    scheduler    = get_scheduler(optimizer, args.warmup_epochs, args.epochs)
    scaler       = GradScaler()
    monitor      = TrainingHealthMonitor(
        grad_norm_threshold   = args.grad_norm_threshold,
        overfit_gap_threshold = args.overfit_gap_threshold,
        overfit_window        = args.overfit_window,
    )

    best_val_c   = -float('inf')
    no_improve   = 0
    start_epoch  = 0
    current_drop = args.dropout
    history = {'train_loss':[], 'train_c':[], 'val_loss':[], 'val_c':[],
               'grad_norms':[]}

    # epoch 级断点恢复
    ckpt_path = fold_out / 'latest_checkpoint.pth'
    if ckpt_path.exists():
        print(f"  [断点续跑] 恢复: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        scaler.load_state_dict(ckpt['scaler_state_dict'])
        start_epoch  = ckpt['epoch'] + 1
        best_val_c   = ckpt['best_val_c']
        no_improve   = ckpt.get('no_improve', 0)
        current_drop = ckpt.get('current_dropout', args.dropout)
        history      = ckpt.get('history', history)
        print(f"  从 epoch {start_epoch+1} 继续 (best_val_c={best_val_c:.4f})")

    # 训练循环
    for epoch in range(start_epoch, args.epochs):
        lr = optimizer.param_groups[0]['lr']

        train_loss, train_c, grad_norm = train_epoch(
            model, train_loader, criterion, optimizer, scaler,
            device, args.accumulate_steps, args.max_grad_norm)
        val_loss, val_m = evaluate(
            model, val_loader, criterion, device, bins_tensor,
            ref_times=ref_times, ref_events=ref_events)

        print(f"  Ep{epoch+1:3d}/{args.epochs} lr={lr:.1e} | "
              f"train L={train_loss:.4f} C={train_c:.4f} | "
              f"val L={val_loss:.4f} C={val_m['c_index']:.4f} "
              f"IBS={val_m['ibs']:.4f} | grad={grad_norm:.2f}")

        history['train_loss'].append(train_loss)
        history['train_c'].append(train_c)
        history['val_loss'].append(val_loss)
        history['val_c'].append(val_m['c_index'])
        history['grad_norms'].append(round(grad_norm, 3))

        # 主动健康监控：梯度异常检测
        monitor.check_gradient(epoch, grad_norm, optimizer)

        # 主动健康监控：过拟合干预（每 overfit_window epoch 检查一次）
        if (epoch + 1) % args.overfit_window == 0:
            _, current_drop = monitor.check_overfitting(
                epoch, history['train_c'], history['val_c'],
                model, current_drop)

        # 保存最佳模型
        if val_m['c_index'] > best_val_c:
            best_val_c = val_m['c_index']
            no_improve = 0
            torch.save({
                'epoch':            epoch,
                'model_state_dict': model.state_dict(),
                'val_c_index':      val_m['c_index'],
                'criterion_bins':   criterion.bins,
                'args':             vars(args),
            }, fold_out / 'best_model.pth')
            print(f"    ✓ 保存最佳模型 val_C={best_val_c:.4f}")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

        scheduler.step()

        if (epoch + 1) % 5 == 0:
            torch.save({
                'epoch':                epoch,
                'model_state_dict':     model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict':    scaler.state_dict(),
                'best_val_c':           best_val_c,
                'no_improve':           no_improve,
                'current_dropout':      current_drop,
                'history':              history,
                'criterion_bins':       criterion.bins,
            }, ckpt_path)

    # 测试集评估
    ckpt = torch.load(fold_out / 'best_model.pth', map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    _, test_m = evaluate(model, test_loader, criterion, device, bins_tensor,
                         ref_times=ref_times, ref_events=ref_events)
    print(f"  [Fold {fold_idx+1} 测试] "
          f"C={test_m['c_index']:.4f} IBS={test_m['ibs']:.4f} "
          f"tAUC={test_m['time_auc']:.4f}")

    # 输出健康日志
    health_summary = monitor.summary()
    with open(fold_out / 'health_log.json', 'w') as f:
        json.dump(health_summary, f, indent=2)
    if health_summary['total_interventions'] > 0:
        print(f"  [健康监控] 共干预 {health_summary['total_interventions']} 次，"
              f"详见 health_log.json")

    result = {
        'fold':          fold_idx + 1,
        'test_c_index':  test_m['c_index'],
        'test_ibs':      test_m['ibs'],
        'test_time_auc': test_m['time_auc'],
        'best_val_c':    best_val_c,
        'history':       history,
        'health':        health_summary,
    }
    with open(fold_out / 'results.json', 'w') as f:
        json.dump(result, f, indent=2)

    del model; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


# -----------------------------------------------------------------------
# 主函数（命令行独立运行入口，不修改）
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--splits_dir',           required=True)
    parser.add_argument('--hypergraph_dir',        required=True)
    parser.add_argument('--output_dir',            default='./output')
    parser.add_argument('--dataset_name',          default='dataset')
    parser.add_argument('--feature_dim',           type=int,   default=512)
    parser.add_argument('--n_hgnn_layers',         type=int,   default=2)
    parser.add_argument('--n_bins',                type=int,   default=4)
    parser.add_argument('--dropout',               type=float, default=0.3)
    parser.add_argument('--epochs',                type=int,   default=100)
    parser.add_argument('--warmup_epochs',         type=int,   default=5)
    parser.add_argument('--patience',              type=int,   default=20)
    parser.add_argument('--batch_size',            type=int,   default=1)
    parser.add_argument('--accumulate_steps',      type=int,   default=16)
    parser.add_argument('--lr',                    type=float, default=1e-4)
    parser.add_argument('--weight_decay',          type=float, default=1e-5)
    parser.add_argument('--max_grad_norm',         type=float, default=1.0)
    parser.add_argument('--num_workers',           type=int,   default=0)
    parser.add_argument('--n_folds',               type=int,   default=5)
    parser.add_argument('--seed',                  type=int,   default=42)
    parser.add_argument('--grad_norm_threshold',   type=float, default=5.0)
    parser.add_argument('--overfit_gap_threshold', type=float, default=0.15)
    parser.add_argument('--overfit_window',        type=int,   default=5)
    parser.add_argument('--resume_run_dir',        default='')
    parser.add_argument('--memory_path',           default='./agent_memory.json')
    parser.add_argument('--attention_hidden_dim',  type=int,   default=256)
    parser.add_argument('--risk_hidden_dim',       type=int,   default=256)
    args = parser.parse_args()

    import os as _os_banner
    _api_key   = _os_banner.environ.get('OPENAI_API_KEY', '')
    _llm_model = _os_banner.environ.get('LLM_MODEL', 'gpt-4o-mini')
    _llm_on    = bool(_api_key)
    print("=" * 60)
    print(f"  [Agent4 · LLM 状态]  {'✅ 已启用' if _llm_on else '⚠️  未启用（规则降级模式）'}")
    if _llm_on:
        print(f"    模型  : {_llm_model}")
    else:
        print(f"    降级  : 经验库正常写入，跳过 LLM 超参推荐")
    print("=" * 60)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    splits_dir = Path(args.splits_dir)

    import os as _os
    from agent_core import LLMReasoner, OrchestratorMemory, AgentMessageBus

    reasoner = LLMReasoner(
        api_key  = _os.environ.get('OPENAI_API_KEY', ''),
        base_url = _os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1'),
        model    = _os.environ.get('LLM_MODEL', 'gpt-4o-mini'),
        rule_only= not bool(_os.environ.get('OPENAI_API_KEY', '')),
    )
    memory = OrchestratorMemory(
        memory_path = args.memory_path,
        reasoner    = reasoner,
    )

    memory.print_summary(dataset=args.dataset_name)

    if args.resume_run_dir and Path(args.resume_run_dir).exists():
        output_dir = Path(args.resume_run_dir)
        print(f"[断点续跑] 使用已有目录: {output_dir}")
    else:
        ts         = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        output_dir = Path(args.output_dir) / f"run_{ts}"
        output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'config.json', 'w') as f:
        json.dump(vars(args), f, indent=2)

    progress_path = output_dir / 'fold_progress.json'
    if progress_path.exists():
        with open(progress_path) as f:
            fold_progress = json.load(f)
    else:
        fold_progress = {'completed_folds': [], 'results': []}

    completed_folds = set(fold_progress['completed_folds'])
    all_results     = fold_progress['results']

    for fold_idx in range(args.n_folds):
        fold_num = fold_idx + 1
        if fold_num in completed_folds:
            print(f"\n[跳过] Fold {fold_num} 已完成")
            continue

        # ── 折级种子重置：保证每折结果只与本折数据和参数有关，
        #    不受其他折运行顺序的影响，相同数据+参数结果可完全复现。
        _fold_seed = args.seed + fold_idx
        torch.manual_seed(_fold_seed)
        np.random.seed(_fold_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(_fold_seed)

        print(f"\n{'='*60}\nFold {fold_num}/{args.n_folds}")

        fold_splits = splits_dir / f'fold_{fold_num}'
        assert fold_splits.exists(), f"找不到: {fold_splits}"

        bins_path = fold_splits / 'global_bins.npy'
        assert bins_path.exists(), f"找不到 {bins_path}，请先运行 make_splits.py"
        global_bins = np.load(bins_path)
        print(f"  Fold {fold_num} bins: {[f'{b:.1f}' for b in global_bins]}")

        criterion   = NLLSurvLoss()
        criterion.init_bins_from_array(global_bins)
        bins_tensor = torch.tensor(global_bins, dtype=torch.float32)

        train_df = pd.read_csv(fold_splits / 'train.csv')
        val_df   = pd.read_csv(fold_splits / 'val.csv')
        test_df  = pd.read_csv(fold_splits / 'test.csv')

        result = train_fold(
            fold_idx, train_df, val_df, test_df,
            criterion, bins_tensor, args,
            output_dir / f'fold_{fold_num}')

        all_results.append(result)
        completed_folds.add(fold_num)
        fold_progress['completed_folds'] = list(completed_folds)
        fold_progress['results']          = all_results
        with open(progress_path, 'w') as f:
            json.dump(fold_progress, f, indent=2)

    cs   = [r['test_c_index']  for r in all_results]
    ibs  = [r['test_ibs']      for r in all_results]
    tauc = [r['test_time_auc'] for r in all_results]

    total_interventions = sum(
        r.get('health', {}).get('total_interventions', 0)
        for r in all_results)

    print(f"\n{'='*60}\n五折汇总")
    print(f"  C-index  : {np.mean(cs):.4f} ± {np.std(cs):.4f}")
    print(f"  IBS      : {np.nanmean(ibs):.4f} ± {np.nanstd(ibs):.4f}")
    print(f"  time-AUC : {np.nanmean(tauc):.4f} ± {np.nanstd(tauc):.4f}")
    print(f"  总健康干预次数: {total_interventions}")

    final_metrics = {
        'c_index':  float(np.mean(cs)),
        'ibs':      float(np.nanmean(ibs)),
        'time_auc': float(np.nanmean(tauc)),
        'total_interventions': total_interventions,
    }
    final_health = {
        'total_interventions': total_interventions,
        'grad_norm_events': sum(
            r.get('health', {}).get('grad_norm_events', 0)
            for r in all_results),
        'overfit_events': sum(
            r.get('health', {}).get('overfit_events', 0)
            for r in all_results),
    }

    memory.save_experiment(
        dataset  = args.dataset_name,
        config   = vars(args),
        metrics  = final_metrics,
        health   = final_health,
    )

    suggestion = memory.suggest_next_config(
        dataset         = args.dataset_name,
        current_config  = vars(args),
        current_metrics = final_metrics,
    )

    summary = {
        'per_fold':             all_results,
        'c_index':              {'mean': float(np.mean(cs)),     'std': float(np.std(cs))},
        'ibs':                  {'mean': float(np.nanmean(ibs)), 'std': float(np.nanstd(ibs))},
        'time_auc':             {'mean': float(np.nanmean(tauc)),'std': float(np.nanstd(tauc))},
        'total_interventions':  total_interventions,
        'config':               vars(args),
        'llm_next_suggestion':  suggestion,
    }
    with open(output_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"结果: {output_dir / 'summary.json'}")

    if suggestion and suggestion.get('lr'):
        print(f"\n  [经验库] LLM 推荐下一次命令：")
        next_cmd = (
            f"python train.py "
            f"--splits_dir {args.splits_dir} "
            f"--hypergraph_dir {args.hypergraph_dir} "
            f"--output_dir {args.output_dir} "
            f"--dataset_name {args.dataset_name} "
            f"--n_bins {suggestion.get('n_bins', args.n_bins)} "
            f"--epochs {args.epochs} "
            f"--patience {args.patience} "
            f"--n_folds {args.n_folds} "
            f"--feature_dim {args.feature_dim} "
            f"--n_hgnn_layers {suggestion.get('n_hgnn_layers', args.n_hgnn_layers)} "
            f"--dropout {suggestion.get('dropout', args.dropout)} "
            f"--lr {suggestion.get('lr', args.lr)} "
            f"--weight_decay {suggestion.get('weight_decay', args.weight_decay)} "
            f"--accumulate_steps {args.accumulate_steps} "
            f"--warmup_epochs {suggestion.get('warmup_epochs', args.warmup_epochs)} "
            f"--max_grad_norm {args.max_grad_norm} "
            f"--grad_norm_threshold {args.grad_norm_threshold} "
            f"--overfit_gap_threshold {args.overfit_gap_threshold} "
            f"--overfit_window {args.overfit_window} "
            f"--memory_path {args.memory_path}"
        )
        print(f"  {next_cmd}")


if __name__ == '__main__':
    main()




import sys as _sys_a4
_sys_a4.path.insert(0, str(Path(__file__).parent))
from agent_base import BaseAgent, FilePersistentBus
from agent_core import MSG_TYPE as _MSG_TYPE_A4


class TrainingAgent(BaseAgent):


    AGENT_GOAL = '在五折交叉验证下最大化C-index，保持训练过程稳定'
    AGENT_ROLE = '模型训练专家，负责HGNN生存分析模型的训练与健康监控'

    IDLE     = 'idle'
    WAITING  = 'waiting_hypergraph'
    TRAINING = 'training'
    DONE     = 'done'

    def __init__(self, bus: FilePersistentBus, reasoner,
                 work_dir: Path, splits_dir: Path,
                 hypergraph_dir: Path, output_dir: Path,
                 memory: 'OrchestratorMemory', base_args: dict):
        super().__init__('Agent4', bus, reasoner, work_dir)
        self.splits_dir     = Path(splits_dir)
        self.hypergraph_dir = Path(hypergraph_dir)
        self.output_dir     = Path(output_dir)
        self.memory         = memory
        self.base_args      = base_args
        # ★ FIX E — 新增 self_retry_count
        self.update_state(
            status            = self.WAITING,
            last_cindex       = None,
            last_interventions= 0,
            self_retry_count  = 0,   # Agent4 自检循环计数器
        )

    def receive_requests(self) -> list:
        """临时补丁：从总线读取 REQUEST 类型消息供 perceive() 使用。"""
        try:
            msgs = self.bus.read(self.name, msg_type=_MSG_TYPE_A4.REQUEST)
            return msgs if msgs else []
        except Exception:
            return []

    # ── 感知 ───────────────────────────────────────────────────────────

    def perceive(self) -> dict:
        msgs     = self.receive_messages()
        # ★ FIX A — 同时读取 send_request 发来的消息
        requests = [m['content'] for m in msgs if m['type'] == _MSG_TYPE_A4.REQUEST]
        state    = self.get_state()

        # 原有：监听 start_training EVENT（首次启动）
        start_cmd = next(
            (m for m in msgs
             if m['type'] == _MSG_TYPE_A4.EVENT
             and m['content'].get('cmd') == 'start_training'),
            None)

        # ★ FIX A — 新增：捕获 Agent0 发来的 rerun_training REQUEST
        rerun_cmd = next(
            (r for r in requests
             if r.get('request_action') == 'rerun_training'),
            None)

        hg_quality = next(
            (m for m in msgs
             if m['type'] == _MSG_TYPE_A4.EVENT
             and 'fallback_rate' in m.get('content', {})),
            None)

        hg_ready = (self.hypergraph_dir.exists()
                    and len(list(self.hypergraph_dir.glob('*.pkl'))) > 0)

        # ★ FIX A — has_new 加入 rerun_cmd；rerun_cmd 不受 status==DONE 限制
        has_new = bool(start_cmd or rerun_cmd
                       or (state['status'] == self.WAITING and state['self_retry_count'] > 0 and hg_ready))

        return {
            'messages':       msgs,
            'start_cmd':      start_cmd,
            'rerun_cmd':      rerun_cmd,      # ★ 透传
            'hg_quality':     hg_quality,
            'hg_ready':       hg_ready,
            'current_status': state['status'],
            'has_new':        has_new,
        }

    # ── 决策 ───────────────────────────────────────────────────────────

    def decide(self, perception: dict) -> dict:
        if not perception['hg_ready']:
            raise FileNotFoundError(f'训练所需的超图目录中没有 .pkl 文件: {self.hypergraph_dir}')
        if perception['current_status'] == self.TRAINING:
            return {'action': 'wait'}

        # ★ FIX B — 优先处理 Agent0 的 rerun_training 指令
        if perception.get('rerun_cmd'):
            new_params = perception['rerun_cmd'].get('params', {})
            # 重置状态为 WAITING，允许重新训练（解决 DONE 后不再响应的问题）
            self.update_state(status=self.WAITING)
            result = {
                'action': 'run_training',
                'reason': perception['rerun_cmd'].get('reason', 'Agent0重训指令'),
            }
            # 直接透传 Agent0 推荐的超参，覆盖 base_args
            for k in ('lr', 'dropout', 'weight_decay',
                      'n_hgnn_layers', 'n_bins', 'warmup_epochs'):
                if new_params.get(k) is not None:
                    result[k] = new_params[k]
            return result

        # 原有逻辑：首次训练走 LLM 推理超参
        state   = self.get_state()
        hg_info = perception['hg_quality']['content'] \
                  if perception['hg_quality'] else {}

        recent = [
            {k: r.get(k) for k in ('timestamp', 'metrics', 'tags', 'config')}
            for r in self.memory.records[-4:]
        ] if self.memory.records else []

        return self.llm_decide(
            context={
                'hypergraph_quality': hg_info,
                'last_c_index':       state.get('last_cindex'),
                'last_interventions': state.get('last_interventions'),
                'recent_experiments': recent,
                'base_args':          self.base_args,
                'hint': ('训练集约345例，过拟合风险高；'
                         'n_bins过大会降低C-index；干预>50次说明训练不稳定'),
            },
            goal=self.AGENT_GOAL,
            options=['run_training', 'wait'],
            schema={
                'action':        'run_training | wait',
                'lr':            '推荐学习率（float）',
                'dropout':       '推荐dropout（float，0.3~0.6）',
                'weight_decay':  '推荐权重衰减（float）',
                'n_hgnn_layers': '推荐HGNN层数（int，1~3）',
                'n_bins':        '推荐时间区间数（int，4~6）',
                'warmup_epochs': '推荐预热轮数（int）',
                'reason':        '超参选择理由',
            },
            fallback_fn=lambda ctx: {
                'action': 'run_training',
                **{k: self.base_args.get(k)
                   for k in ('lr', 'dropout', 'weight_decay',
                              'n_hgnn_layers', 'n_bins', 'warmup_epochs')},
                'reason': '规则降级：使用 base_args 默认超参',
            },
        )

    # ── 行动 ───────────────────────────────────────────────────────────

    def act(self, decision: dict) -> None:
        if decision.get('action') != 'run_training':
            return

        self.update_state(status=self.TRAINING)

        # 用决策中的超参覆盖 base_args
        merged = dict(self.base_args)
        for k in ('lr', 'dropout', 'weight_decay',
                   'n_hgnn_layers', 'n_bins', 'warmup_epochs'):
            if decision.get(k) is not None:
                merged[k] = decision[k]
                if merged[k] != self.base_args.get(k):
                    print(f"  [Agent4] 覆盖超参: {k}="
                          f"{self.base_args.get(k)} → {merged[k]}")

        # ── 训练主循环 ──────────────────────────────────────────────────
        try:
            import types as _types
            _args = _types.SimpleNamespace(
                splits_dir            = str(Path(merged.get('splits_dir',     str(self.splits_dir))).resolve()),
                hypergraph_dir        = str(Path(merged.get('hypergraph_dir', str(self.hypergraph_dir))).resolve()),
                feature_dim           = int(merged.get('feature_dim',           512)),
                n_hgnn_layers         = int(merged.get('n_hgnn_layers',         2)),
                n_bins                = int(merged.get('n_bins',                 4)),
                dropout               = float(merged.get('dropout',             0.3)),
                epochs                = int(merged.get('epochs',                100)),
                warmup_epochs         = int(merged.get('warmup_epochs',         5)),
                patience              = int(merged.get('patience',              30)),
                batch_size            = int(merged.get('batch_size_train',      1)),
                accumulate_steps      = int(merged.get('accumulate_steps',      16)),
                lr                    = float(merged.get('lr',                  1e-4)),
                weight_decay          = float(merged.get('weight_decay',        1e-5)),
                max_grad_norm         = float(merged.get('max_grad_norm',       1.0)),
                num_workers           = int(merged.get('num_workers',           0)),
                n_folds               = int(merged.get('n_folds',               5)),
                seed                  = int(merged.get('seed',                  42)),
                grad_norm_threshold   = float(merged.get('grad_norm_threshold', 5.0)),
                overfit_gap_threshold = float(merged.get('overfit_gap_threshold',0.15)),
                overfit_window        = int(merged.get('overfit_window',        5)),
                attention_hidden_dim  = int(merged.get('attention_hidden_dim',  256)),
                risk_hidden_dim       = int(merged.get('risk_hidden_dim',       256)),
                resume_run_dir        = '',
                memory_path           = str(merged.get('memory_path',  './agent_memory.json')),
                dataset_name          = str(merged.get('dataset_name', 'dataset')),
            )

            torch.manual_seed(_args.seed)
            np.random.seed(_args.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(_args.seed)

            _splits = Path(_args.splits_dir)
            _ts      = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            _run_out = self.output_dir / f'run_{_ts}'
            _run_out.mkdir(parents=True, exist_ok=True)

            with open(_run_out / 'config.json', 'w') as _f:
                json.dump(vars(_args), _f, indent=2)

            _all_results = []
            for _fi in range(_args.n_folds):
                _fn        = _fi + 1

                # ── 折级种子重置：保证每折结果只与本折数据和参数有关，
                #    不受其他折运行顺序的影响，相同数据+参数结果可完全复现。
                _fold_seed = _args.seed + _fi
                torch.manual_seed(_fold_seed)
                np.random.seed(_fold_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(_fold_seed)

                print(f"\n{'='*60}\nFold {_fn}/{_args.n_folds}")
                _fs        = _splits / f'fold_{_fn}'
                _bins_path = _fs / 'global_bins.npy'
                if not _bins_path.exists():
                    raise FileNotFoundError(f'找不到 {_bins_path}')
                _global_bins = np.load(_bins_path)
                _criterion   = NLLSurvLoss()
                _criterion.init_bins_from_array(_global_bins)
                _bins_tensor = torch.tensor(_global_bins, dtype=torch.float32)

                _train_df = pd.read_csv(_fs / 'train.csv')
                _val_df   = pd.read_csv(_fs / 'val.csv')
                _test_df  = pd.read_csv(_fs / 'test.csv')
                _result = train_fold(
                    _fi, _train_df, _val_df, _test_df,
                    _criterion, _bins_tensor, _args,
                    _run_out / f'fold_{_fn}')
                _all_results.append(_result)

            _cs   = [r['test_c_index']  for r in _all_results]
            _ibs  = [r['test_ibs']      for r in _all_results]
            _tauc = [r['test_time_auc'] for r in _all_results]
            _intr = sum(r.get('health', {}).get('total_interventions', 0)
                        for r in _all_results)

            _final_metrics = {
                'c_index':  float(np.mean(_cs)),
                'ibs':      float(np.nanmean(_ibs)),
                'time_auc': float(np.nanmean(_tauc)),
                'total_interventions': _intr,
            }
            _final_health = {
                'total_interventions': _intr,
                'grad_norm_events': sum(r.get('health', {}).get('grad_norm_events', 0)
                                        for r in _all_results),
                'overfit_events':   sum(r.get('health', {}).get('overfit_events', 0)
                                        for r in _all_results),
            }
            self.memory.save_experiment(
                dataset = _args.dataset_name,
                config  = vars(_args),
                metrics = {'c_index': float(np.mean([r['best_val_c'] for r in _all_results]))},
                health  = _final_health,
            )

            _summary = {
                'per_fold':            _all_results,
                'c_index':   {'mean': float(np.mean(_cs)),     'std': float(np.std(_cs))},
                'ibs':       {'mean': float(np.nanmean(_ibs)), 'std': float(np.nanstd(_ibs))},
                'time_auc':  {'mean': float(np.nanmean(_tauc)),'std': float(np.nanstd(_tauc))},
                'total_interventions': _intr,
                'config':    vars(_args),
            }
            with open(_run_out / 'summary.json', 'w') as _f:
                json.dump(_summary, _f, indent=2)

        except Exception as _e:
            self.update_state(status=self.IDLE)
            self.alert({'trigger': 'training_failed', 'reason': str(_e)}, priority=2)
            print(f"  [Agent4] ❌ 训练异常: {_e}")
            return

        # ── 读取训练结果 ────────────────────────────────────────────────
        mean_c = float(np.mean([r['best_val_c'] for r in _all_results]))
        total_intr = _intr
        self.update_state(status=self.DONE,
                          last_cindex=mean_c,
                          last_interventions=total_intr)

        print(f"  [Agent4] ✓ 训练完成 C-index={mean_c:.4f} "
              f"干预={total_intr}次")

        # ★ FIX C — 自检门槛：低于 pretrain_cindex_gate 则自循环，不触发 Agent5
        gate         = self.base_args.get('pretrain_cindex_gate', 0.55)
        self_retries = self.get_state().get('self_retry_count', 0)
        self_max     = self.base_args.get('pretrain_max_retries', 5)

        if mean_c < gate:
            if self_retries < self_max:
                print(f"  [Agent4] ✗ 自检未通过 C-index={mean_c:.4f} < 门槛{gate} "
                      f"(第{self_retries+1}/{self_max}次自循环)")

                # ★ FIX D — 自循环调参
                new_params = self._self_suggest_params(mean_c, total_intr, merged)

                # 更新超参，计数器 +1，重置状态
                self.base_args = {**self.base_args, **new_params}
                self.update_state(
                    status           = self.WAITING,
                    self_retry_count = self_retries + 1,
                )
                # 不通知 Agent5 / Agent0，等下一个感知周期自动重训
                return
            else:
                print(f"  [Agent4] ⚠ 自检自循环已达上限({self_max}次)，"
                      f"C-index={mean_c:.4f}，强制上报 Agent5")

        # 自检通过（或超上限兜底）→ 重置自循环计数
        self.update_state(self_retry_count=0)
        print(f"  [Agent4] ✓ 自检{'通过' if mean_c >= gate else '超上限兜底'}，"
              f"通知 Agent5 开始评估")

        # 触发 Agent5 正式评估
        self.send_to('Agent5', {
            'cmd':     'start_evaluation',
            'run_dir': str(_run_out),
            'c_index': mean_c,
        }, msg_type=_MSG_TYPE_A4.EVENT)

        self.send_to('Agent0', {'stage_complete': 'training'},
                     msg_type=_MSG_TYPE_A4.EVENT)

        # 低 C-index 告警（原有逻辑保留）
        if mean_c < 0.52:
            self.alert({
                'trigger':       'low_cindex',
                'c_index':       mean_c,
                'interventions': total_intr,
                'reason':        f'C-index={mean_c:.4f} 低于随机基线0.52',
            }, priority=2)
        elif mean_c < 0.55 and total_intr > 50:
            self.alert({
                'trigger':       'low_cindex',
                'c_index':       mean_c,
                'interventions': total_intr,
                'reason':        f'C-index={mean_c:.4f} 偏低且训练不稳定',
            }, priority=1)

    # ★ FIX D — 自循环时的调参规则
    def _self_suggest_params(self, c_index: float,
                              interventions: int, cur: dict) -> dict:
        """
        Agent4 自检不通过时的调参规则（不依赖 LLM）。
        策略：lr 衰减 0.7×，dropout 小步上调，warmup 略加长。
        """
        new_lr      = round(float(cur.get('lr',           1e-4)) * 0.7, 7)
        new_dropout = min(float(cur.get('dropout',         0.3)) + 0.05, 0.6)
        new_warmup  = int(cur.get('warmup_epochs',         5))  + 3

        print(f"  [Agent4] 自循环调参: "
              f"lr {cur.get('lr')} → {new_lr}  "
              f"dropout {cur.get('dropout')} → {new_dropout}  "
              f"warmup {cur.get('warmup_epochs')} → {new_warmup}")
        return {
            'lr':            new_lr,
            'dropout':       new_dropout,
            'warmup_epochs': new_warmup,
        }
