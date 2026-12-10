

try:
    from dotenv import load_dotenv
except ImportError:
    pass
else:
    load_dotenv()
import json
import pickle
import argparse
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
from tqdm import tqdm

warnings.filterwarnings('ignore')


# -----------------------------------------------------------------------
# 语义超图
# -----------------------------------------------------------------------

def build_semantic_H(prototypes: np.ndarray, k_sem: int) -> np.ndarray:
    K = len(prototypes)
    k = min(k_sem, K - 1)
    p = prototypes / np.linalg.norm(
        prototypes, axis=1, keepdims=True).clip(min=1e-8)
    sim = p @ p.T
    H   = np.zeros((K, K), dtype=np.float32)
    for i in range(K):
        s = sim[i].copy()
        s[i] = -np.inf
        top  = np.argsort(s)[::-1][:k]
        H[top, i] = 1.0
        H[i,   i] = 1.0
    return H


# -----------------------------------------------------------------------
# 空间超图
# -----------------------------------------------------------------------

def _filter_pct(K: int) -> float:
    if K >= 64: return 90.0
    if K >= 32: return 93.0
    if K >= 16: return 96.0
    return 100.0


def build_delaunay_H(positions: np.ndarray):
    K = len(positions)
    if len(np.unique(positions, axis=0)) < 3:
        return None, 'insufficient_points'
    try:
        from scipy.spatial import Delaunay
        pts = positions + np.random.default_rng(42).normal(0, 1e-8, positions.shape)
        tri = Delaunay(pts)
        simplices = tri.simplices
        if len(simplices) == 0:
            return None, 'empty'

        lengths = [np.linalg.norm(positions[s[a]] - positions[s[b]])
                   for s in simplices for a, b in [(0,1),(0,2),(1,2)]]
        threshold = np.percentile(lengths, _filter_pct(K))
        valid = [s for s in simplices
                 if max(np.linalg.norm(positions[s[a]] - positions[s[b]])
                        for a, b in [(0,1),(0,2),(1,2)]) <= threshold]
        if not valid:
            return None, 'all_filtered'

        H = np.zeros((K, len(valid)), dtype=np.float32)
        for e, s in enumerate(valid):
            for n in s:
                H[n, e] = 1.0
        return H, 'delaunay'
    except Exception as ex:
        return None, f'exception:{ex}'


def build_knn_H(positions: np.ndarray, k: int = 3) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors
    K   = len(positions)
    k   = min(k, K - 1)
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(positions)
    _, idx = nbrs.kneighbors(positions)
    edges = list({tuple(sorted([i, j]))
                  for i in range(K) for j in idx[i][1:]})
    H = np.zeros((K, len(edges)), dtype=np.float32)
    for e, (a, b) in enumerate(edges):
        H[a, e] = H[b, e] = 1.0
    return H


def build_spatial_H(positions: np.ndarray):
    H, status = build_delaunay_H(positions)
    if H is not None:
        return H, status
    try:
        return build_knn_H(positions, k=3), 'knn_fallback'
    except Exception:
        pass
    K = len(positions)
    print(f"  [警告] 完全回退为单位矩阵 K={K}")
    return np.eye(K, dtype=np.float32), 'identity_fallback'


# -----------------------------------------------------------------------
# 主函数
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--prototype_dir', required=True)
    parser.add_argument('--output_dir',    required=True)
    parser.add_argument('--k_sem',         type=int, default=5)
    # 消息总线目录：读取 Agent2 发来的建议
    parser.add_argument('--msg_dir',       default='',
                        help='Agent2 的输出目录，用于读取消息总线建议')
    args = parser.parse_args()

    # ── LLM 使用状态（运行时检测）────────────────────────────────
    import os as _os_banner
    _api_key   = _os_banner.environ.get('OPENAI_API_KEY', '')
    _llm_model = _os_banner.environ.get('LLM_MODEL', 'gpt-4o-mini')
    _llm_on    = bool(_api_key)
    print("=" * 60)
    print(f"  [Agent3 · LLM 状态]  {'✅ 已启用' if _llm_on else '⚠️  未启用（规则降级模式）'}")
    if _llm_on:
        print(f"    模型  : {_llm_model}")
        print(f"    用途  : 读取 Agent2 消息后，对 k_sem / 空间过滤策略做推理")
        print(f"           输出 recommended_k_sem / spatial_filter_advice / strategy_note")
    else:
        print(f"    原因  : 未检测到环境变量 OPENAI_API_KEY")
        print(f"    降级  : 按 K 值范围规则调整 k_sem，流程不中断")
        print(f"    启用  : export OPENAI_API_KEY=<your_key>  # 可选 LLM_MODEL=gpt-4o")
    print("=" * 60)

    proto_dir  = Path(args.prototype_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'verify').mkdir(exist_ok=True)

    # ★ 读取来自 Agent2 的消息，动态调整策略
    import sys, os
    sys.path.insert(0, str(Path(__file__).parent))
    from agent_core import AgentMessageBus, LLMReasoner, MSG_TYPE

    k_sem_final = args.k_sem
    agent2_advice = ''

    if args.msg_dir and Path(args.msg_dir).exists():
        bus  = AgentMessageBus(log_dir=Path(args.msg_dir))
        msgs = bus.receive('Agent3')
        for msg in msgs:

            # ★ 优先处理 Agent2 对我方 REQUEST 的 RESPONSE（直接协商回复）
            if msg.get('type') == MSG_TYPE.RESPONSE and msg.get('from') == 'Agent2':
                r = msg['content']
                new_config_dir = r.get('new_config_dir', '')
                new_k          = r.get('new_best_K')
                if new_config_dir and Path(new_config_dir).exists():
                    proto_dir = Path(new_config_dir)
                    print(f"\n  [Agent3] ★ 收到 Agent2 直接协商回复")
                    print(f"  [Agent3]   新原型目录: {proto_dir}")
                    print(f"  [Agent3]   {r.get('message', '')}")
                    if new_k:
                        # 同步调整 k_sem
                        if new_k >= 64 and k_sem_final < 7:
                            k_sem_final = 7
                        print(f"  [Agent3]   k_sem 同步调整为 {k_sem_final}")
                continue   # 处理完 RESPONSE，继续看其他消息

            # 普通 event：clustering_result（原有逻辑不变）
            if msg['type'] == 'clustering_result':
                c = msg['content']
                best_K    = c.get('best_K', 64)
                ot_ok     = c.get('ot_convergence_ok', True)
                advice    = c.get('downstream_advice', '')
                agent2_advice = advice

                if best_K >= 64 and k_sem_final < 7:
                    k_sem_final = 7
                elif best_K <= 16 and k_sem_final > 4:
                    k_sem_final = 4

                if not ot_ok:
                    print(f"  [Agent3] 收到 Agent2 警告：OT 收敛差，"
                          f"将放宽 Delaunay 过滤阈值")

                print(f"  [Agent3] 收到 Agent2 建议：K={best_K}，"
                      f"k_sem 调整为 {k_sem_final}")
                if advice:
                    print(f"  [Agent3] Agent2 建议内容：{advice}")

    # ★ LLM 推理：分析构建策略
    reasoner = LLMReasoner(
        api_key  = os.environ.get('OPENAI_API_KEY', ''),
        base_url=os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1'),
        model    = os.environ.get('LLM_MODEL', 'gpt-4o-mini'),
        rule_only= not bool(os.environ.get('OPENAI_API_KEY', '')),
    )

    llm_strategy = None
    if reasoner.available:
        K_inferred = int(proto_dir.name.split('_')[0].replace('K', ''))
        llm_strategy = reasoner.reason(
            prompt = f"""
你是超图构建智能体。当前参数：K={K_inferred}，k_sem={k_sem_final}。
来自聚类智能体的建议：{agent2_advice if agent2_advice else '无'}

请建议最优的超图构建策略，考虑：
1. K={K_inferred} 时语义超边大小 k_sem 是否合适
2. 空间超图过滤阈值是否需要调整
3. 是否有其他注意事项
""",
            output_schema = {
                'recommended_k_sem':       '推荐的语义近邻数（int）',
                'spatial_filter_advice':   '空间超图过滤建议',
                'strategy_note':           '构建策略说明',
            },
            fallback   = None,
            agent_name = 'Agent3-超图构建智能体',
        )
        if llm_strategy:
            llm_k_sem = llm_strategy.get('recommended_k_sem')
            if llm_k_sem and isinstance(llm_k_sem, int):
                k_sem_final = llm_k_sem
                print(f"  [Agent3-LLM] 推荐 k_sem={k_sem_final}: "
                      f"{llm_strategy.get('strategy_note', '')}")

    print(f"共 {len(sorted(proto_dir.glob('*.pkl')))} 个原型文件，"
          f"k_sem={k_sem_final}，已完成的将跳过")

    pkl_files = sorted(proto_dir.glob('*.pkl'))
    success, fail = 0, 0
    spa_status_cnt: dict = {}
    all_scores = []

    for pkl_path in tqdm(pkl_files, desc='超图构建'):
        out_path = output_dir / pkl_path.name

        if out_path.exists():
            success += 1
            continue

        try:
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f)

            prototypes = np.array(data['prototypes'],          dtype=np.float32)
            positions  = np.array(data['prototype_positions'], dtype=np.float32)
            K = len(prototypes)

            H_sem              = build_semantic_H(prototypes, k_sem_final)
            H_spa, spa_status  = build_spatial_H(positions)

            spa_status_cnt[spa_status] = spa_status_cnt.get(spa_status, 0) + 1

            score = 1.0
            if 'fallback' in spa_status or 'identity' in spa_status:
                score = 0.3
            score -= int((H_spa.sum(axis=1) == 0).sum()) * 0.05
            all_scores.append(score)

            result = {
                'wsi_name':            data['wsi_name'],
                'prototypes':          prototypes,
                'prototype_positions': positions,
                'H_sem':               H_sem,
                'H_spa':               H_spa,
                'n_sem_edges':         int(H_sem.shape[1]),
                'n_spa_edges':         int(H_spa.shape[1]),
                'spa_status':          spa_status,
                'K':                   K,
                'k_sem':               k_sem_final,
                'spa_quality_score':   score,
            }
            tmp = out_path.with_suffix('.tmp')
            with open(tmp, 'wb') as f:
                pickle.dump(result, f, protocol=4)
            tmp.replace(out_path)
            success += 1

        except Exception as e:
            print(f"  [失败] {pkl_path.stem}: {e}")
            fail += 1

    total         = success + fail
    fallback_rate = 1.0 - spa_status_cnt.get('delaunay', 0) / max(total, 1)

    print(f"\n完成={success}  失败={fail}")
    print(f"空间超图状态: {spa_status_cnt}")
    print(f"回退率: {fallback_rate*100:.1f}%  "
          f"{'⚠ 超过10%' if fallback_rate > 0.1 else '✓ 正常'}")

    # ★ 向 Agent4 发送超图质量信息
    bus_out = AgentMessageBus(log_dir=output_dir)
    bus_out.send(
        from_agent = 'Agent3',
        to_agent   = 'Agent4',
        msg_type   = 'hypergraph_quality',
        content    = {
            'fallback_rate':    fallback_rate,
            'mean_spa_score':   float(np.mean(all_scores)) if all_scores else 0.0,
            'spa_status':       spa_status_cnt,
            'quality_ok':       fallback_rate <= 0.1,
            'k_sem_used':       k_sem_final,
        }
    )

    if fallback_rate > 0.30:
        bus_out.send_request(
            from_agent = 'Agent3',
            to_agent   = 'Agent2',
            content    = {
                'request_action':   'rerun_clustering',
                'fallback_rate':    fallback_rate,
                'suggested_k':      int(k_sem_final * 8),   # 推测更合理的 K
                'reason':           f'Delaunay回退率={fallback_rate*100:.1f}%，'
                                    f'原型空间分布过差，请用更大K重新聚类',
                'spa_status':       spa_status_cnt,
            },
        )
        print(f"  [Agent3] ★ 已直接向 Agent2 发送 REQUEST（绕过 Agent0）"
              f"  fallback_rate={fallback_rate:.2%}")


        bus_out.send_alert(
            from_agent = 'Agent3',
            content    = {
                'trigger':       'high_fallback_rate',
                'fallback_rate': fallback_rate,
                'reason':        'Agent3已直接向Agent2发出重聚类请求，同步通知编排器',
                'direct_request_sent': True,
            },
            priority = 1,   # 普通优先级（Agent2已知晓，不需要紧急处理）
        )

    summary = {
        'generated_at':    datetime.now().isoformat(),
        'k_sem':           k_sem_final,
        'total':           total,
        'success':         success,
        'fail':            fail,
        'spa_status':      spa_status_cnt,
        'fallback_rate':   fallback_rate,
        'mean_spa_score':  float(np.mean(all_scores)) if all_scores else None,
        'quality_gate_pass': fallback_rate <= 0.1,
        'llm_strategy':    llm_strategy,
    }
    with open(output_dir / 'verify' / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"质量报告: {output_dir}/verify/summary.json")


if __name__ == '__main__':
    main()



import sys as _sys
_sys.path.insert(0, str(Path(__file__).parent))
from agent_base import BaseAgent, FilePersistentBus
from agent_core import MSG_TYPE


class HypergraphAgent(BaseAgent):


    AGENT_GOAL = '为每个WSI构建高质量双流超图，最小化Delaunay回退率'
    AGENT_ROLE = '超图构建专家，负责从原型特征构建语义超图和空间超图'

    IDLE       = 'idle'
    WAITING    = 'waiting_prototypes'
    BUILDING   = 'building'
    DONE       = 'done'

    def __init__(self, bus: FilePersistentBus, reasoner,
                 work_dir: Path, proto_dir: Path, output_dir: Path,
                 k_sem: int = 5, msg_dir: str = ''):
        super().__init__('Agent3', bus, reasoner, work_dir)
        self.proto_dir  = Path(proto_dir)
        self.output_dir = Path(output_dir)
        self.k_sem      = k_sem
        self.msg_dir    = msg_dir
        self.update_state(status=self.WAITING, last_fallback_rate=None,
                          pending_request_id=None)

    # ── 感知 ───────────────────────────────────────────────────────────
    def perceive(self) -> dict:
        msgs  = self.receive_messages()
        state = self.get_state()

        # Agent2 直接协商回复（RESPONSE）
        agent2_response = next(
            (m for m in msgs
             if m['type'] == MSG_TYPE.RESPONSE and m.get('from') == 'Agent2'),
            None)

        # 编排器启动指令
        start_cmd = next(
            (m for m in msgs
             if m['type'] == MSG_TYPE.EVENT
             and m['content'].get('cmd') == 'start_hypergraph'),
            None)

        # Agent2 聚类结果广播
        cluster_result = next(
            (m for m in msgs
             if m['type'] == MSG_TYPE.EVENT
             and m['content'].get('cmd') == 'hypergraph_ready_to_build'),
            None)


        if cluster_result:
            cdir = cluster_result['content'].get('config_dir', '')
            if cdir and Path(cdir).exists():
                self.proto_dir = Path(cdir)
                print(f"  [Agent3] ★ proto_dir 切换为: {self.proto_dir}")

        if start_cmd and (self.proto_dir / 'search_report.json').is_file():
            with open(self.proto_dir / 'search_report.json', encoding='utf-8') as stream:
                self.proto_dir /= json.load(stream)['best_config']['config_dir']
        proto_ready = (self.proto_dir.exists()
                       and len(list(self.proto_dir.glob('*.pkl'))) > 0)

        has_new = bool(agent2_response or start_cmd or cluster_result
                       )

        return {
            'messages':       msgs,
            'agent2_response':agent2_response,
            'start_cmd':      start_cmd,
            'cluster_result': cluster_result,
            'proto_ready':    proto_ready,
            'current_status': state['status'],
            'has_new':        has_new,
        }

    # ── 决策：用本智能体自己的 LLM 推理超图参数 ───────────────────────
    def decide(self, perception: dict) -> dict:
        # 若收到 Agent2 的新原型目录，优先切换
        if perception['agent2_response']:
            r = perception['agent2_response']['content']
            new_dir = r.get('new_config_dir', '')
            if new_dir and Path(new_dir).exists():
                self.proto_dir = Path(new_dir)
                new_k = r.get('new_best_K')
                print(f"  [Agent3] ★ 收到 Agent2 协商回复，切换原型目录 K={new_k}")

        # 不需要行动的情况
        if not perception['proto_ready']:
            self.update_state(status=self.WAITING)
            return {'action': 'wait'}

        if perception['current_status'] == self.BUILDING:
            return {'action': 'wait'}

        # ★ 用自己的 LLM 决定 k_sem 和过滤策略
        cluster_info = {}
        if perception['cluster_result']:
            cluster_info = perception['cluster_result']['content']

        return self.llm_decide(
            context={
                'proto_dir':    str(self.proto_dir),
                'n_pkl_files':  len(list(self.proto_dir.glob('*.pkl'))),
                'current_k_sem':self.k_sem,
                'cluster_info': cluster_info,
                'last_fallback_rate': self.get_state().get('last_fallback_rate'),
            },
            goal=self.AGENT_GOAL,
            options=['build_hypergraph', 'wait'],
            schema={
                'action':              'build_hypergraph | wait',
                'k_sem':               '推荐的语义近邻数（int，3~10）',
                'spatial_filter_note': '空间过滤策略备注',
                'reason':              '决策理由',
            },
            fallback_fn=lambda ctx: {
                'action': 'build_hypergraph',
                'k_sem':  self.k_sem,
                'reason': '规则降级：使用默认k_sem',
            },
        )

    # ── 行动：调用原有构建逻辑 + 发消息 ────────────────────────────────
    def act(self, decision: dict) -> None:
        if decision.get('action') != 'build_hypergraph':
            return

        # LLM 可能给出更好的 k_sem，用它覆盖默认值
        k_sem_use = decision.get('k_sem', self.k_sem)
        self.update_state(status=self.BUILDING)

        print(f"  [Agent3] 开始构建超图: k_sem={k_sem_use}")

        # ── 调用原有核心逻辑（函数级复用，不重写） ──────────────────
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / 'verify').mkdir(exist_ok=True)

        pkl_files      = sorted(self.proto_dir.glob('*.pkl'))
        success = fail = 0
        spa_status_cnt: dict = {}
        all_scores     = []

        for pkl_path in pkl_files:
            out_path = self.output_dir / pkl_path.name
            try:
                with open(pkl_path, 'rb') as f:
                    data = pickle.load(f)
                prototypes = np.array(data['prototypes'],          dtype=np.float32)
                positions  = np.array(data['prototype_positions'], dtype=np.float32)
                K = len(prototypes)

                H_sem             = build_semantic_H(prototypes, k_sem_use)
                H_spa, spa_status = build_spatial_H(positions)
                spa_status_cnt[spa_status] = spa_status_cnt.get(spa_status, 0) + 1

                score = 1.0
                if 'fallback' in spa_status or 'identity' in spa_status:
                    score = 0.3
                score -= int((H_spa.sum(axis=1) == 0).sum()) * 0.05
                all_scores.append(score)

                result = {
                    'wsi_name':            data['wsi_name'],
                    'prototypes':          prototypes,
                    'prototype_positions': positions,
                    'H_sem': H_sem, 'H_spa': H_spa,
                    'n_sem_edges': int(H_sem.shape[1]),
                    'n_spa_edges': int(H_spa.shape[1]),
                    'spa_status':  spa_status,
                    'K': K, 'k_sem': k_sem_use,
                    'spa_quality_score': score,
                }
                tmp = out_path.with_suffix('.tmp')
                with open(tmp, 'wb') as f:
                    pickle.dump(result, f, protocol=4)
                tmp.replace(out_path)
                success += 1
            except Exception as e:
                print(f"  [Agent3] 失败 {pkl_path.stem}: {e}")
                fail += 1

        if fail or not success:
            raise RuntimeError(f"Hypergraph construction: {success} completed, {fail} failed")
        total         = success + fail
        fallback_rate = 1.0 - spa_status_cnt.get('delaunay', 0) / max(total, 1)
        self.update_state(status=self.DONE, last_fallback_rate=fallback_rate)

        # 写 summary
        summary = {
            'generated_at': datetime.now().isoformat(),
            'k_sem': k_sem_use, 'total': total,
            'success': success, 'fail': fail,
            'spa_status': spa_status_cnt,
            'fallback_rate': fallback_rate,
            'mean_spa_score': float(np.mean(all_scores)) if all_scores else None,
            'quality_gate_pass': fallback_rate <= 0.1,
        }
        with open(self.output_dir / 'verify' / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"  [Agent3] ✓ 超图构建完成 fallback_rate={fallback_rate:.1%}")

        # ── 回退率严重时直接向 Agent2 发 REQUEST（原有逻辑保留） ────
        if fallback_rate > 0.30 and not self.get_state().get('pending_request_id'):
            req_id = self.request('Agent2', {
                'request_action': 'rerun_clustering',
                'fallback_rate':  fallback_rate,
                'suggested_k':    int(k_sem_use * 8),
                'reason':         f'Delaunay回退率={fallback_rate:.1%}，请重新聚类',
                'spa_status':     spa_status_cnt,
            })
            self.update_state(pending_request_id=req_id)
            print(f"  [Agent3] ★ 直接向 Agent2 发 REQUEST (绕过 Agent0)")

            self.alert({
                'trigger':       'high_fallback_rate',
                'fallback_rate': fallback_rate,
                'direct_request_sent': True,
            }, priority=1)
            return

        # ── 通知 Agent4 ─────────────────────────────────────────────
        self.send_to('Agent4', {
            'cmd':           'start_training',
            'fallback_rate': fallback_rate,
            'mean_spa_score':float(np.mean(all_scores)) if all_scores else 0.0,
            'k_sem_used':    k_sem_use,
            'quality_ok':    fallback_rate <= 0.1,
        }, msg_type=MSG_TYPE.EVENT)

        # 通知 Agent0 阶段完成
        self.send_to('Agent0', {'stage_complete': 'hypergraph'},
                     msg_type=MSG_TYPE.EVENT)

