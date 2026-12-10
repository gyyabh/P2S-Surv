
try:
    from dotenv import load_dotenv
except ImportError:
    pass
else:
    load_dotenv()
import json
import os
import sys
import time
import pickle
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime

from agent_base import BaseAgent, FilePersistentBus
from agent_core import LLMReasoner, MSG_TYPE



def run_kmeans(features: np.ndarray, K: int, seed: int = 42) -> np.ndarray:
    """K-means 聚类，返回 K 个原型向量"""
    from sklearn.cluster import KMeans, MiniBatchKMeans
    n = len(features)
    K = min(K, n)  # patch 数不足 K 时自动降级
    if n > 5000:
        km = MiniBatchKMeans(n_clusters=K, random_state=seed,
                             batch_size=min(1024, n), n_init=3)
    else:
        km = KMeans(n_clusters=K, random_state=seed, n_init=10)
    km.fit(features)
    return km.cluster_centers_.astype(np.float32)


def run_gmm(features: np.ndarray, K: int, seed: int = 42) -> np.ndarray:
    """GMM 聚类，返回 K 个均值向量作为原型"""
    from sklearn.mixture import GaussianMixture
    K = min(K, len(features))  # patch 数不足 K 时自动降级
    try:
        gm = GaussianMixture(n_components=K, random_state=seed,
                             covariance_type='diag', max_iter=200)
        gm.fit(features)
        return gm.means_.astype(np.float32)
    except Exception as e:
        print(f"    [GMM] 失败({e})，退化为 K-means")
        return run_kmeans(features, K, seed)


def run_ot(features: np.ndarray, K: int,
           epsilon: float = 0.05, tol: float = 1e-3,
           max_iter: int = 200, seed: int = 42) -> tuple:
    """
    最优传输聚类（Sinkhorn）。
    返回 (prototypes, conv_error)。
    """
    rng = np.random.RandomState(seed)
    n, d = features.shape

    # 初始原型：从数据中随机采样（采样数不超过实际 patch 数）
    K = min(K, n)
    idx = rng.choice(n, K, replace=False)
    prototypes = features[idx].copy().astype(np.float64)
    features_d = features.astype(np.float64)

    # 均匀分布的源权重和目标权重
    a = np.ones(n)  / n
    b = np.ones(K)  / K

    conv_error = float('inf')
    for iteration in range(max_iter):
        # 代价矩阵：每个 patch 到每个原型的平方欧氏距离
        diff = features_d[:, None, :] - prototypes[None, :, :]  # (n, K, d)
        C    = np.sum(diff ** 2, axis=2)                         # (n, K)

        # Sinkhorn 迭代（log 域稳定版）
        log_K_mat = -C / epsilon                        # (n, K)
        log_u = np.zeros(n)
        log_v = np.zeros(K)
        for _ in range(50):
            log_v_new = np.log(b) - np.log(
                np.exp(log_K_mat + log_u[:, None]).sum(axis=0) + 1e-300)
            log_u_new = np.log(a) - np.log(
                np.exp(log_K_mat + log_v_new[None, :]).sum(axis=1) + 1e-300)
            if np.max(np.abs(log_u_new - log_u)) < 1e-6:
                break
            log_u, log_v = log_u_new, log_v_new

        # 传输矩阵
        T = np.exp(log_K_mat + log_u[:, None] + log_v[None, :])  # (n, K)
        T = np.clip(T, 0, None)

        # 更新原型：加权平均
        T_col_sum = T.sum(axis=0, keepdims=True) + 1e-300       # (1, K)
        new_prototypes = (T.T @ features_d) / T_col_sum.T        # (K, d)

        conv_error = float(np.max(np.abs(new_prototypes - prototypes)))
        prototypes  = new_prototypes

        if conv_error < tol:
            break

    return prototypes.astype(np.float32), conv_error


def compute_diversity(prototypes: np.ndarray) -> float:
    """原型多样性：所有原型对之间的平均余弦距离"""
    K = len(prototypes)
    if K < 2:
        return 0.0
    norms = np.linalg.norm(prototypes, axis=1, keepdims=True) + 1e-8
    normed = prototypes / norms
    sim = normed @ normed.T                     # (K, K)
    mask = ~np.eye(K, dtype=bool)
    return float(1.0 - sim[mask].mean())


def compute_proxy_cindex(features: np.ndarray,
                         prototypes: np.ndarray) -> float:

    diff  = features[:, None, :] - prototypes[None, :, :]   # (n, K, d)
    dists = np.linalg.norm(diff, axis=2)                    # (n, K)
    min_dists = dists.min(axis=1)                           # (n,)
    mean_dist = float(min_dists.mean())

    return float(1.0 / (1.0 + mean_dist / (np.linalg.norm(features, axis=1).mean() + 1e-8)))


def load_wsi_features(feature_dir: Path, max_patches: int = 5000,
                      seed: int = 42) -> dict:

    rng   = np.random.RandomState(seed)
    wsi_data = {}

    pkl_files = list(feature_dir.glob('*.pkl'))
    pt_files  = list(feature_dir.glob('*.pt'))

    if pkl_files:
        for f in pkl_files:
            try:
                with open(f, 'rb') as fh:
                    d = pickle.load(fh)
                feats = np.array(d.get('features', d.get('feat', [])),
                                 dtype=np.float32)
                pos   = np.array(d.get('positions', d.get('coords', [])),
                                 dtype=np.float32)
                if len(feats) == 0:
                    continue
                # 随机采样控制规模（采样数不超过实际 patch 数）
                if len(feats) > max_patches:
                    sample_n = min(max_patches, len(feats))
                    idx      = rng.choice(len(feats), sample_n, replace=False)
                    feats    = feats[idx]
                    if len(pos) > 0 and len(pos) >= sample_n:
                        pos = pos[idx]
                wsi_data[f.stem] = {'features': feats, 'positions': pos}
            except Exception as e:
                print(f"  [Step2] 跳过 {f.name}: {e}")

    elif pt_files:
        try:
            import torch
        except ImportError:
            print("  [Step2] 警告：未安装 torch，无法读取 .pt 文件")
            return {}
        for f in pt_files:
            try:
                d = torch.load(f, map_location='cpu')
                if isinstance(d, torch.Tensor):
                    feats = d.numpy().astype(np.float32)
                    pos   = np.zeros((len(feats), 2), dtype=np.float32)
                elif isinstance(d, dict):
                    feats = np.array(d.get('features', d.get('feat', [])),
                                     dtype=np.float32)
                    pos   = np.array(d.get('positions', d.get('coords',
                                     np.zeros((len(feats), 2)))),
                                     dtype=np.float32)
                else:
                    continue
                if len(feats) == 0:
                    continue
                if len(feats) > max_patches:
                    sample_n = min(max_patches, len(feats))
                    idx      = rng.choice(len(feats), sample_n, replace=False)
                    feats    = feats[idx]
                    if len(pos) > 0 and len(pos) >= sample_n:
                        pos = pos[idx]
                wsi_data[f.stem] = {'features': feats, 'positions': pos}
            except Exception as e:
                print(f"  [Step2] 跳过 {f.name}: {e}")
    else:
        print(f"  [Step2] 警告：{feature_dir} 下没有找到 .pkl 或 .pt 文件")

    return wsi_data


def cluster_one_wsi(wsi_name: str, features: np.ndarray,
                    positions: np.ndarray, K: int,
                    method: str, epsilon: float = 0.05,
                    tol: float = 1e-3, seed: int = 42) -> dict:
    """对单张 WSI 执行聚类，返回结果 dict"""
    n = len(features)
    if n < K:
        print(f"    [Step2] {wsi_name}: patch数({n})<K({K})，自动降K={max(2, n//2)}")
        K = max(2, n // 2)
    conv_error = 0.0
    if method == 'ot':
        prototypes, conv_error = run_ot(features, K, epsilon, tol,
                                        seed=seed)
    elif method == 'gmm':
        prototypes = run_gmm(features, K, seed)
    else:
        prototypes = run_kmeans(features, K, seed)

    # 为每个原型找最近 patch 的坐标作为空间位置
    if len(positions) == len(features) and len(positions) > 0:
        diff      = features[:, None, :] - prototypes[None, :, :]
        assign    = np.argmin(np.linalg.norm(diff, axis=2), axis=0)
        proto_pos = positions[assign]
    else:
        proto_pos = np.zeros((K, 2), dtype=np.float32)

    diversity   = compute_diversity(prototypes)
    proxy_cindex= compute_proxy_cindex(features, prototypes)

    return {
        'wsi_name':            wsi_name,
        'prototypes':          prototypes,
        'prototype_positions': proto_pos,
        'K':                   K,
        'method':              method,
        'epsilon':             epsilon,
        'mean_diversity':      diversity,
        'proxy_cindex':        proxy_cindex,
        'conv_error':          conv_error,
    }


def search_best_config(feature_dir: Path, output_dir: Path,
                       search_k: list, methods: list,
                       ot_epsilon_list: list, ot_tol: float = 1e-3,
                       n_sample_kmeans: int = 500,
                       seed: int = 42) -> dict:

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"  [Step2] 加载特征文件...")
    wsi_data = load_wsi_features(feature_dir, max_patches=n_sample_kmeans,
                                 seed=seed)
    if not wsi_data:
        raise RuntimeError(f"特征目录 {feature_dir} 下没有有效的特征文件")
    print(f"  [Step2] 共 {len(wsi_data)} 张 WSI")

    configs = []
    for K in search_k:
        for method in methods:
            eps_list = ot_epsilon_list if method == 'ot' else [0.05]
            for epsilon in eps_list:
                configs.append({'K': K, 'method': method, 'epsilon': epsilon})

    print(f"  [Step2] 搜索配置数: {len(configs)}")

    best_score   = -1.0
    best_config  = None
    all_results  = []

    for cfg in configs:
        K, method, epsilon = cfg['K'], cfg['method'], cfg['epsilon']
        tag = f"K{K}_{method}_eps{epsilon}"
        print(f"  [Step2] 评估: {tag}")

        cfg_dir = output_dir / tag
        cfg_dir.mkdir(exist_ok=True)

        diversities  = []
        proxy_cindexes = []
        conv_errors  = []
        success = 0

        for wsi_name, d in wsi_data.items():
            out_path = cfg_dir / f'{wsi_name}.pkl'
            if out_path.exists():
                # 断点续跑：已有结果直接读
                try:
                    with open(out_path, 'rb') as f:
                        res = pickle.load(f)
                    diversities.append(res['mean_diversity'])
                    proxy_cindexes.append(res['proxy_cindex'])
                    conv_errors.append(res.get('conv_error', 0))
                    success += 1
                    continue
                except Exception:
                    pass

            try:
                res = cluster_one_wsi(
                    wsi_name, d['features'], d['positions'],
                    K, method, epsilon, ot_tol, seed)
                tmp = out_path.with_suffix('.tmp')
                with open(tmp, 'wb') as f:
                    pickle.dump(res, f, protocol=4)
                tmp.rename(out_path)
                diversities.append(res['mean_diversity'])
                proxy_cindexes.append(res['proxy_cindex'])
                conv_errors.append(res.get('conv_error', 0))
                success += 1
            except Exception as e:
                print(f"    [Step2] {wsi_name} 失败: {e}")

        if not diversities:
            continue

        mean_div   = float(np.mean(diversities))
        mean_proxy = float(np.mean(proxy_cindexes))
        mean_conv  = float(np.mean(conv_errors))
        # 联合评分：proxy_cindex 权重 0.6，diversity 权重 0.4
        score = 0.6 * mean_proxy + 0.4 * mean_div

        cfg_result = {
            'K':              K,
            'method':         method,
            'epsilon':        epsilon,
            'config_dir':     tag,
            'n_wsi':          success,
            'mean_diversity': mean_div,
            'proxy_cindex':   mean_proxy,
            'mean_conv_error':mean_conv,
            'score':          score,
        }
        all_results.append(cfg_result)
        print(f"    diversity={mean_div:.4f} proxy_C={mean_proxy:.4f} "
              f"score={score:.4f}")

        if score > best_score:
            best_score  = score
            best_config = cfg_result

    if best_config is None:
        raise RuntimeError("所有配置均失败，无法选出最优结果")

    print(f"\n  [Step2] ✓ 最优配置: K={best_config['K']} "
          f"method={best_config['method']} "
          f"diversity={best_config['mean_diversity']:.4f} "
          f"proxy_C={best_config['proxy_cindex']:.4f}")

    report = {
        'generated_at': datetime.now().isoformat(),
        'best_config':  best_config,
        'all_configs':  all_results,
    }
    with open(output_dir / 'search_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report



class ClusteringAgent(BaseAgent):
    """Agent 2 — 自主原型聚类智能体"""

    AGENT_GOAL = '为每张WSI找到最优原型集合，最大化原型多样性和代理C-index'
    AGENT_ROLE = '原型聚类专家，负责将WSI的patch特征压缩为K个高质量原型'

    IDLE             = 'idle'
    WAITING_FEATURES = 'waiting_features'
    CLUSTERING       = 'clustering'
    DONE             = 'done'

    def __init__(self, bus: FilePersistentBus, reasoner: LLMReasoner,
                 work_dir: Path, feature_dir: Path, data_csv: str,
                 output_dir: Path, **cluster_kwargs):
        super().__init__('Agent2', bus, reasoner, work_dir)
        self.feature_dir    = Path(feature_dir)
        self.data_csv       = data_csv
        self.output_dir     = Path(output_dir)
        self.cluster_kwargs = cluster_kwargs
        # ★ ABLATION SWITCH — 从 cluster_kwargs 中弹出，避免混入
        #   search_best_config() 的关键字参数
        self.disable_closed_loop = bool(
            cluster_kwargs.pop('disable_closed_loop', False))
        if self.disable_closed_loop:
            print("  [Agent2] ⚠ disable_closed_loop=True — "
                  "Agent3的跨阶段重聚类请求将被忽略（no-loop 消融模式）")

        self.update_state(
            status          = self.IDLE,
            current_task_id = None,
            last_result     = None,
            retry_count     = 0,
        )

    # ── 感知 ────────────────────────────────────────────────────────────

    def perceive(self) -> dict:
        msgs   = self.receive_messages()
        state  = self.get_state()
        status = state['status']

        perception = {
            'messages':          msgs,
            'current_status':    status,
            'feature_dir_ready': self._check_features_ready(),
            'has_new':           False,
        }

        # Agent3 的重聚类请求
        rerun_requests = [
            m for m in msgs
            if m['type'] == MSG_TYPE.REQUEST
            and m.get('from') == 'Agent3'
            and m['content'].get('request_action') == 'rerun_clustering'
        ]


        if rerun_requests and self.disable_closed_loop:
            for req in rerun_requests:
                self.respond('Agent3', {
                    'status':  'skipped',
                    'message': 'no-loop ablation: rerun_clustering disabled',
                }, reply_to=req['msg_id'])
            print(f"  [Agent2] ⏭ 忽略 {len(rerun_requests)} 条 Agent3 重聚类请求"
                  f"（no-loop 消融模式）")
            rerun_requests = []

        if rerun_requests:
            req = rerun_requests[-1]
            perception['rerun_request']    = req['content']
            perception['rerun_request_id'] = req['msg_id']
            perception['has_new']          = True
            fb = req['content'].get('fallback_rate', 0)
            print(f"  [Agent2] 感知到 Agent3 重聚类请求: "
                  f"fallback_rate={fb:.2%}")

        # Agent0 的 start_clustering 指令
        start_cmds = [
            m for m in msgs
            if m['type'] == MSG_TYPE.EVENT
            and m['content'].get('cmd') == 'start_clustering'
        ]
        if start_cmds:
            perception['start_cmd'] = start_cmds[-1]['content']
            perception['has_new']   = True

        return perception

    def _check_features_ready(self) -> bool:
        if not self.feature_dir.exists():
            return False
        return (len(list(self.feature_dir.glob('*.pkl'))) > 0 or
                len(list(self.feature_dir.glob('*.pt')))  > 0)

    # ── 决策 ────────────────────────────────────────────────────────────

    def decide(self, perception: dict) -> dict:
        state = self.get_state()

        if 'rerun_request' in perception:
            req = perception['rerun_request']
            return self.llm_decide(
                context={
                    'trigger':       'agent3_rerun_request',
                    'fallback_rate': req.get('fallback_rate'),
                    'suggested_k':   req.get('suggested_k'),
                    'reason':        req.get('reason'),
                    'current_retry': state['retry_count'],
                    'last_result':   state.get('last_result'),
                },
                goal='响应Agent3的请求，找到空间分布更均匀的原型配置',
                options=['expand_k_and_rerun', 'change_method_and_rerun', 'abort'],
                schema={
                    'action':     'expand_k_and_rerun | change_method_and_rerun | abort',
                    'new_k_list': '新的K值搜索列表（list of int）',
                    'methods':    '使用的聚类方法列表',
                    'reason':     '选择理由',
                },
                fallback_fn=self._rule_decide_rerun,
            )

        feature_count = (len(list(self.feature_dir.glob('*.pkl'))) +
                         len(list(self.feature_dir.glob('*.pt')))) \
                        if self.feature_dir.exists() else 0
        return self.llm_decide(
            context={
                'trigger':       'auto' if perception.get('auto_trigger') else 'start_cmd',
                'feature_count': feature_count,
                'data_csv':      self.data_csv,
                'retry_count':   state['retry_count'],
                'last_result':   state.get('last_result'),
                'hint':          '小数据集（<600例）推荐K=32左右；特征数量多时可尝试K=64',
            },
            goal=self.AGENT_GOAL,
            options=['run_clustering', 'wait'],
            schema={
                'action':         'run_clustering | wait',
                'search_k':       'K值搜索列表（list of int，如[16,32,64]）',
                'methods':        '聚类方法列表（如["ot","kmeans"]）',
                'ot_epsilon_list':'OT epsilon列表（list of float）',
                'reason':         '参数选择理由',
            },
            fallback_fn=self._rule_decide_initial,
        )

    def _rule_decide_initial(self, context: dict) -> dict:
        return {
            'action':          'run_clustering',
            'search_k':        [16, 32, 64],
            'methods':         ['ot', 'kmeans', 'gmm'],
            'ot_epsilon_list': [0.01, 0.05, 0.1, 0.2],
            'reason':          '规则降级：使用默认搜索参数',
        }

    def _rule_decide_rerun(self, context: dict) -> dict:
        current_max = max(context.get('new_k_list') or [64])
        return {
            'action':     'expand_k_and_rerun',
            'new_k_list': [current_max, current_max * 2],
            'methods':    ['ot', 'kmeans'],
            'reason':     '规则降级：扩大K值上限应对高回退率',
        }

    # ── 行动 ────────────────────────────────────────────────────────────

    def act(self, decision: dict) -> None:
        action = decision.get('action', 'wait')

        if action == 'wait':
            self.update_state(status=self.WAITING_FEATURES)
            return

        if action in ('run_clustering', 'expand_k_and_rerun',
                      'change_method_and_rerun'):
            self._do_clustering(decision)
        elif action == 'abort':
            self.alert({'trigger': 'clustering_abort',
                        'reason':  decision.get('reason', '智能体主动中止')},
                       priority=2)

    def _do_clustering(self, decision: dict):
        self.update_state(status=self.CLUSTERING)

        # 优先从 config.json 传入的 cluster_kwargs 读取，
        # 其次用 LLM 决策的参数，最后才用默认值
        search_k = decision.get('new_k_list') or self.cluster_kwargs.get('search_k',
                                           decision.get('search_k', [16, 32, 64]))
        methods = self.cluster_kwargs.get('methods',
                                          decision.get('methods', ['ot', 'kmeans']))
        ot_epsilon_list = self.cluster_kwargs.get('ot_epsilon_list',
                                                  decision.get('ot_epsilon_list', [0.01, 0.05, 0.1, 0.2]))
        ot_tol = self.cluster_kwargs.get('ot_tol', 1e-3)
        n_sample_kmeans = self.cluster_kwargs.get('n_sample_kmeans', 500)
        seed = self.cluster_kwargs.get('seed', 42)

        print(f"  [Agent2] 开始聚类: K={search_k} methods={methods}")

        try:
            # ★ 直接调用本文件的聚类函数，不再用 subprocess
            report = search_best_config(
                feature_dir     = self.feature_dir,
                output_dir      = self.output_dir,
                search_k        = search_k,
                methods         = methods,
                ot_epsilon_list = ot_epsilon_list,
                ot_tol          = ot_tol,
                n_sample_kmeans = n_sample_kmeans,
                seed            = seed,
            )
        except Exception as e:
            self.update_state(
                status      = self.IDLE,
                retry_count = self.get_state()['retry_count'] + 1,
            )
            self.alert({'trigger': 'clustering_failed', 'reason': str(e)},
                       priority=1)
            return

        best = report.get('best_config', {})
        self.update_state(
            status      = self.DONE,
            last_result = {
                'best_K':       best.get('K'),
                'best_method':  best.get('method'),
                'config_dir':   str((self.output_dir / best['config_dir']).resolve()),
                'diversity':    best.get('mean_diversity'),
                'proxy_cindex': best.get('proxy_cindex'),
            },
            retry_count = 0,
        )

        print(f"  [Agent2] ✓ 聚类完成: K={best.get('K')} "
              f"diversity={best.get('mean_diversity', 0):.4f} "
              f"proxy_C={best.get('proxy_cindex', 0):.4f}")

        self.send_to('Agent0', {'stage_complete': 'clustering'})
        # 通知 Agent3
        self.send_to('Agent3', {
            'cmd':          'hypergraph_ready_to_build',
            'best_K':       best.get('K'),
            'config_dir':   str((self.output_dir / best['config_dir']).resolve()),
            'proxy_cindex': best.get('proxy_cindex'),
            'diversity':    best.get('mean_diversity'),
        }, msg_type=MSG_TYPE.EVENT)

        # 若是响应 Agent3 的 request，回送 RESPONSE
        state  = self.get_state()
        req_id = state.get('pending_request_id')
        if req_id:
            self.respond('Agent3', {
                'status':        'done',
                'new_best_K':    best.get('K'),
                'new_config_dir':best.get('config_dir'),
                'message':       f'Agent2 重聚类完成，最优K={best.get("K")}',
            }, reply_to=req_id)
            self.update_state(pending_request_id=None)

        # 质量极差时告警
        if (best.get('mean_diversity', 1) < 0.10 or
                best.get('proxy_cindex', 1) < 0.50):
            self.alert({
                'trigger':   'low_prototype_quality',
                'diversity': best.get('mean_diversity'),
                'proxy_c':   best.get('proxy_cindex'),
                'reason':    'Agent2: 原型质量不达标，建议扩大K值范围',
            }, priority=1)


# ═══════════════════════════════════════════════════════════════════════
# 命令行入口（独立运行）
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='原型聚类（独立运行模式）',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--feature_dir',     required=True,
                        help='特征文件目录（.pkl 或 .pt）')
    parser.add_argument('--output_dir',      required=True,
                        help='原型输出目录')
    parser.add_argument('--data_csv',        default='',
                        help='数据表路径（可选，仅用于记录）')
    parser.add_argument('--search_k',        nargs='+', type=int,
                        default=[16, 32, 64],
                        help='K 值搜索列表')
    parser.add_argument('--methods',         nargs='+',
                        default=['ot', 'kmeans', 'gmm'],
                        help='聚类方法列表（ot/kmeans/gmm）')
    parser.add_argument('--ot_epsilon_list', nargs='+', type=float,
                        default=[0.01, 0.05, 0.1, 0.2],
                        help='OT epsilon 搜索列表')
    parser.add_argument('--ot_tol',          type=float, default=1e-3)
    parser.add_argument('--n_sample_kmeans', type=int,   default=500,
                        help='每张 WSI 最多采样的 patch 数')
    parser.add_argument('--seed',            type=int,   default=42)
    args = parser.parse_args()

    report = search_best_config(
        feature_dir     = Path(args.feature_dir),
        output_dir      = Path(args.output_dir),
        search_k        = args.search_k,
        methods         = args.methods,
        ot_epsilon_list = args.ot_epsilon_list,
        ot_tol          = args.ot_tol,
        n_sample_kmeans = args.n_sample_kmeans,
        seed            = args.seed,
    )

    best = report['best_config']
    print(f"\n搜索报告: {Path(args.output_dir) / 'search_report.json'}")
    print(f"最优配置: K={best['K']} method={best['method']} "
          f"diversity={best['mean_diversity']:.4f} "
          f"proxy_C={best['proxy_cindex']:.4f}")


if __name__ == '__main__':
    main()
