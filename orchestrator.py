import json
import importlib
import time
import threading
from pathlib import Path
from datetime import datetime

from agent_base import BaseAgent, FilePersistentBus, AgentRunner
from agent_core import LLMReasoner, OrchestratorMemory, MSG_TYPE

# ── 导入各 Agent 类 ────────────────────────────────────────────────────
from extract_features    import FeatureExtractionAgent
from cluster_prototypes  import ClusteringAgent
from build_hypergraphs   import HypergraphAgent
_step4 = importlib.import_module('train')
TrainingAgent = _step4.TrainingAgent
from evaluation_agent    import EvaluationAgent
from qa_agent                  import QAAgent
from resource_scheduler        import SchedulerAgent





class OrchestratorAgent(BaseAgent):

    AGENT_GOAL = '协调所有智能体完成生存分析流水线，确保质量达标'
    AGENT_ROLE = '多智能体系统协调者，负责冲突仲裁、全局监控和自动超参优化'

    PIPELINE_STAGES = ['features', 'clustering', 'hypergraph', 'training', 'evaluation']

    def __init__(self, bus: FilePersistentBus, reasoner: LLMReasoner,
                 memory: OrchestratorMemory, work_dir: Path, config: dict):
        super().__init__('Agent0', bus, reasoner, work_dir)
        self.memory        = memory
        self.config        = config
        self.cindex_target = config.get('cindex_target', 0.60)
        self.max_retries   = config.get('max_retries',   3)

        self.update_state(
            phase                 = 'init',
            completed_stages      = [],
            alerts_handled        = [],
            retry_count           = 0,
            last_cindex           = None,
            current_params        = self._extract_train_params(config),
            start_time            = datetime.now().isoformat(),
            # ★ FIX 4 新增：聚类仲裁去重计数器
            clustering_retry_count= 0,
        )


    def perceive(self) -> dict:
        if not hasattr(self, '_pending'):
            from collections import deque
            self._pending = deque()
        self._pending.extend(self.receive_messages())
        msgs = [self._pending.popleft()] if self._pending else []
        state = self.get_state()

        # 未读告警（优先级 >= 1）
        unread_alerts = [m for m in msgs if m['type'] == MSG_TYPE.ALERT]
        critical      = [a for a in unread_alerts if a['priority'] >= 1]

        # 阶段完成通知
        status_updates = [
            m for m in msgs
            if m['type'] == MSG_TYPE.EVENT
            and 'stage_complete' in m['content']
        ]

        # 提取评估结果中的 c_index（Agent5 发来）
        eval_update = next(
            (m for m in status_updates
             if m['content'].get('stage_complete') == 'evaluation'),
            None
        )
        last_cindex = eval_update['content'].get('c_index') \
                      if eval_update else state.get('last_cindex')

        # abort 广播检查
        abort_cmd = next(
            (m for m in msgs
             if m['type'] == MSG_TYPE.EVENT
             and m['content'].get('cmd') == 'abort'),
            None
        )

        return {
            'messages':       msgs,
            'critical_alerts':critical,
            'status_updates': status_updates,
            'eval_update':    eval_update,
            'last_cindex':    last_cindex,
            'abort_cmd':      abort_cmd,
            'current_phase':  state['phase'],
            'has_new':        bool(critical or status_updates or abort_cmd),
        }

    # ── 决策 ────────────────────────────────────────────────────────────

    def decide(self, perception: dict) -> dict:
        state = self.get_state()



        # abort 最高优先
        if perception['abort_cmd']:
            return {'action': 'abort',
                    'reason': perception['abort_cmd']['content'].get('reason', ''),
                    'is_llm': False}


        # ★ FIX 2 — 告警仲裁：附带 alert_id + 聚类去重保护
        if perception['critical_alerts']:
            alert   = perception['critical_alerts'][0]
            content = alert.get('content', {})
            trigger = content.get('trigger', '')
            alert_id = alert.get('msg_id')  # ★ 取出告警 ID

            # ★ FIX 2 — 聚类去重：已重试 >= 2 次则跳过，防告警风暴
            clustering_retries = state.get('clustering_retry_count', 0)
            if trigger == 'high_fallback_rate' and clustering_retries >= 2:
                print(f"  [Agent0] ⚠ 聚类已重试 {clustering_retries} 次，"
                      f"跳过本次 rerun_clustering 仲裁")
                # 仍然标记已读，避免下次还被感知到
                return {
                    'action':   'continue',
                    'reason':   f'聚类已重试{clustering_retries}次，跳过',
                    'is_llm':   False,
                    '_alert_id': alert_id,  # ★ 透传，让 act() 能标记已读
                }

            if trigger in {'agent_error', 'extraction_failed', 'clustering_failed', 'clustering_abort',
                           'training_failed', 'evaluation_summary_missing', 'qa_halt'}:
                return {'action': 'abort', 'reason': str(content)}
            if trigger == 'low_cindex' or content.get('direct_request_sent'):
                return {'action': 'continue', '_alert_id': alert_id}
            recent = [
                {k: r.get(k) for k in ('timestamp', 'metrics', 'tags')}
                for r in self.memory.records[-4:]
            ] if self.memory.records else []

            result = self.llm_decide(
                context={
                    'alert_from':            alert.get('from'),
                    'alert_trigger':         trigger,
                    'alert_content':         content,
                    'system_state':          state,
                    'recent_history':        recent,
                    'clustering_retry_count': clustering_retries,
                },
                goal='以最小代价解决当前问题，保证最终模型质量',
                options=['continue', 'rerun_clustering', 'rerun_hypergraph',
                         'rerun_training', 'abort'],
                schema={
                    'action':       'continue|rerun_clustering|rerun_hypergraph|rerun_training|abort',
                    'target_agent': '目标智能体',
                    'params':       '传给目标智能体的参数 dict',
                    'reason':       '仲裁理由',
                },
                fallback_fn=self._rule_arbitrate,
            )
            result['_alert_id'] = alert_id  # ★ 附上 alert_id，供 act() 透传
            # 在告警仲裁逻辑中，提前识别文件缺失类错误
            reason_str = str(content.get('reason', ''))
            if 'FileNotFoundError' in reason_str or '找不到' in reason_str:
                return {
                    'action': 'abort',
                    'reason': f'路径配置错误（非聚类质量问题）：{reason_str}',
                    'is_llm': False,
                    '_alert_id': alert_id,
                }
            return result

        # 评估完成 → 判断是否需要自动重训练
        if perception['eval_update']:
            c_index     = perception['last_cindex']
            retry_count = state['retry_count']

            if c_index is not None and \
               c_index < self.cindex_target and \
               retry_count < self.max_retries:
                print(f"\n  [Agent0] C-index={c_index:.4f} 未达标 "
                      f"(目标={self.cindex_target:.2f})，"
                      f"第 {retry_count+1}/{self.max_retries} 次自动重训练...")
                return self.llm_decide(
                    context={
                        'c_index':        c_index,
                        'cindex_target':  self.cindex_target,
                        'retry_count':    retry_count,
                        'max_retries':    self.max_retries,
                        'current_params': state['current_params'],
                        'memory_records': self.memory.records[-6:],
                    },
                    goal='推荐新超参，使下次训练C-index超过目标值',
                    options=['rerun_training'],
                    schema={
                        'action':       'rerun_training',
                        'new_params':   '新超参 dict，包含 lr/dropout/weight_decay/'
                                        'n_hgnn_layers/n_bins/warmup_epochs',
                        'reason':       '调参理由',
                    },
                    fallback_fn=self._rule_suggest_params,
                )
            elif c_index is not None and c_index >= self.cindex_target:
                print(f"  [Agent0] ✓ C-index={c_index:.4f} 已达标，流水线结束")

        # 阶段推进
        for update in perception['status_updates']:
            stage = update['content'].get('stage_complete')
            if stage and stage not in state['completed_stages'] \
                    and not stage.startswith('qa_'):
                return {'action': 'advance_stage', 'stage': stage,
                        'is_llm': False}

        return {'action': 'monitor', 'is_llm': False}

    def _rule_arbitrate(self, context: dict) -> dict:
        trigger = context.get('alert_trigger', '')
        rules = {
            'low_cindex':         {'action': 'rerun_training',
                                   'target_agent': 'Agent4',
                                   'params': {}},
            'high_fallback_rate': {'action': 'rerun_clustering',
                                   'target_agent': 'Agent2',
                                   'params': {'expand_k': True}},
            'qa_halt':            {'action': 'abort',
                                   'target_agent': '',
                                   'params': {}},
            'evaluation_rollback':{'action': 'rerun_training',
                                   'target_agent': 'Agent4',
                                   'params': {}},
        }
        result = rules.get(trigger, {
            'action': 'continue', 'target_agent': '', 'params': {}
        })
        result['reason'] = f'规则仲裁: trigger={trigger}'
        result['is_llm'] = False
        return result

    def _rule_suggest_params(self, context: dict) -> dict:
        """无 LLM 时的规则超参建议：保守地降 lr、提高正则化"""
        cur = context.get('current_params', {})
        new_lr      = round(float(cur.get('lr', 1e-4)) * 0.5, 6)
        new_dropout = min(float(cur.get('dropout', 0.3)) + 0.1, 0.6)
        return {
            'action': 'rerun_training',
            'new_params': {
                'lr':           new_lr,
                'dropout':      new_dropout,
                'weight_decay': float(cur.get('weight_decay', 1e-5)) * 2,
                'warmup_epochs':int(cur.get('warmup_epochs', 5)) + 5,
            },
            'reason': f'规则降级：lr={new_lr}, dropout={new_dropout}',
            'is_llm': False,
        }

    # ── 行动 ────────────────────────────────────────────────────────────

    def act(self, decision: dict) -> None:
        action   = decision.get('action', 'monitor')
        state    = self.get_state()
        alert_id = decision.get('_alert_id')  # ★ FIX 3 — 统一取 alert_id

        if action == 'advance_stage':
            stage     = decision['stage']
            completed = state['completed_stages'] + [stage]
            self.update_state(completed_stages=completed,
                              last_cindex=state.get('last_cindex'))
            next_stage = self._next_stage(stage)
            if not next_stage:
                print(f"  [Agent0] ✓ 所有阶段完成，系统正常退出")
                self.update_state(phase='done')
                self.stop()

        elif action == 'rerun_training':
            new_params = decision.get('new_params', {})
            merged     = {**state['current_params'], **new_params}
            self.update_state(
                current_params   = merged,
                retry_count      = state['retry_count'] + 1,
                last_cindex      = None,
                completed_stages = [s for s in state['completed_stages']
                                    if s not in ('training', 'evaluation')],
            )
            print(f"  [Agent0] ★ 自动重训练 "
                  f"(第{state['retry_count']+1}次)，新参数: "
                  f"lr={merged.get('lr')} dropout={merged.get('dropout')}")
            self.bus.send_request('Agent0', 'Agent4', {
                'request_action': 'rerun_training',
                'params':         merged,
                'reason':         decision.get('reason', ''),
            })
            # ★ FIX 3 — 透传 alert_id
            self._mark_alert_handled(decision, alert_id=alert_id)

        elif action == 'rerun_clustering':
            target = decision.get('target_agent', 'Agent2')
            print(f"  [Agent0] ★ 仲裁：要求 {target} 重新聚类")
            self.bus.send_request('Agent0', target, {
                'request_action': 'rerun_clustering',
                'params':         decision.get('params', {}),
                'reason':         decision.get('reason', ''),
            })
            # ★ FIX 4 — 更新聚类重试计数
            self.update_state(
                completed_stages       = [s for s in state['completed_stages']
                                          if s not in ('clustering', 'hypergraph',
                                                       'training', 'evaluation')],
                clustering_retry_count = state.get('clustering_retry_count', 0) + 1,
            )
            # ★ FIX 3 — 透传 alert_id
            self._mark_alert_handled(decision, alert_id=alert_id)

        elif action == 'rerun_hypergraph':
            print(f"  [Agent0] ★ 仲裁：要求 Agent3 重建超图")
            self.bus.send_request('Agent0', 'Agent3', {
                'request_action': 'rerun_hypergraph',
                'params':         decision.get('params', {}),
            })
            self.update_state(
                completed_stages=[s for s in state['completed_stages']
                                  if s not in ('hypergraph', 'training', 'evaluation')]
            )
            # ★ FIX 3 — 透传 alert_id
            self._mark_alert_handled(decision, alert_id=alert_id)

        elif action == 'continue':
            # ★ FIX 2 — continue 分支：仅标记已读（如聚类重试超限时使用）
            self._mark_alert_handled(decision, alert_id=alert_id)

        elif action == 'abort':
            print(f"  [Agent0] ❌ 终止流程 — {decision.get('reason', '')}")
            self.update_state(phase='failed', reason=decision.get('reason', 'aborted'))
            self.bus.send('Agent0', 'broadcast', MSG_TYPE.EVENT,
                          {'cmd': 'abort', 'reason': decision.get('reason', '')})
            self.stop()

    # ── 内部工具 ────────────────────────────────────────────────────────

    def _next_stage(self, completed: str):
        idx = self.PIPELINE_STAGES.index(completed) \
              if completed in self.PIPELINE_STAGES else -1
        if idx < 0 or idx + 1 >= len(self.PIPELINE_STAGES):
            return None
        return self.PIPELINE_STAGES[idx + 1]

    def _trigger_stage(self, stage: str):
        stage_to_agent = {
            'clustering': 'Agent2',
            'hypergraph': 'Agent3',
            'training':   'Agent4',
            'evaluation': 'Agent5',
        }
        target = stage_to_agent.get(stage)
        if target:
            print(f"  [Agent0] → 触发 {target} 开始 {stage}")
            self.send_to(target,
                         {'cmd':    f'start_{stage}',
                          'config': self.config,
                          'params': self.get_state()['current_params']},
                         msg_type=MSG_TYPE.EVENT)

    # ★ FIX 1 — 补充 bus.mark_alert_read，防止同一告警被无限重复处理
    def _mark_alert_handled(self, decision: dict, alert_id=None):
        state   = self.get_state()
        handled = state['alerts_handled'] + [
            {'time': datetime.now().isoformat(), 'decision': decision}
        ]
        self.update_state(alerts_handled=handled)

        # ★ FIX 1 核心：在总线上将该告警标记为已读
        # 若 alert_id 为 None（非告警触发的分支）则跳过
        if alert_id is not None:
            try:
                self.bus.mark_alert_read(alert_id)
            except Exception as e:
                # bus 若暂不支持此方法，记录警告但不中断流程
                print(f"  [Agent0] ⚠ mark_alert_read 调用失败（{e}），"
                      f"请检查 FilePersistentBus 是否实现该方法")

    @staticmethod
    def _extract_train_params(config: dict) -> dict:
        """从 config 提取训练相关超参，作为首次训练的基准"""
        keys = [
            'feature_dim', 'n_hgnn_layers', 'n_bins', 'dropout',
            'epochs', 'warmup_epochs', 'patience', 'accumulate_steps', 'batch_size_train',
            'lr', 'weight_decay', 'max_grad_norm', 'num_workers',
            'n_folds', 'seed', 'grad_norm_threshold',
            'overfit_gap_threshold', 'overfit_window',
            'dataset_name', 'attention_hidden_dim', 'risk_hidden_dim',
            # ★ FIX 5 — 把 Agent4 自检配置一并传下去
            'pretrain_cindex_gate', 'pretrain_max_retries',
        ]
        return {k: config[k] for k in keys if k in config}

    def bootstrap(self):
        skip = self.config.get('skip_stages', [])
        if skip != self.PIPELINE_STAGES[:len(skip)] or len(skip) > 3:
            raise ValueError('skip_stages must be a consecutive prefix ending before training')

        if skip:
            print(f"  [Agent0] ⏩ 跳过已完成阶段: {skip}")
            self.update_state(phase='running', completed_stages=skip)
            next_stage = self._next_stage(skip[-1])
            if next_stage:
                self._trigger_stage(next_stage)
        else:
            print(f"  [Agent0] ▶ 广播系统启动信号")
            self.bus.send('Agent0', 'Agent1', MSG_TYPE.EVENT, {
                'cmd': 'start_feature_extraction',
                'config': self.config,
            })
            self.update_state(phase='running')


# ═══════════════════════════════════════════════════════════════════════
# 系统启动函数
# ═══════════════════════════════════════════════════════════════════════

def launch_system(config: dict, work_dir: str):

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    from tempfile import mkdtemp
    work_dir = Path(mkdtemp(prefix='session_', dir=work_dir))
    bus = FilePersistentBus(work_dir / 'message_bus.json')

    def make_reasoner():
        return LLMReasoner(
            api_key  = config.get('api_key', ''),
            base_url = config.get('llm_base_url', 'https://api.openai.com/v1'),
            model    = config.get('llm_model', 'gpt-4o-mini'),
            rule_only= not bool(config.get('api_key', '')),
        )

    memory = OrchestratorMemory(
        memory_path = config.get('memory_path',
                                 str(work_dir / 'agent_memory.json')),
        reasoner    = make_reasoner(),
    )

    scheduler = SchedulerAgent(
        n_gpu_slots = config.get('n_gpu_slots', 1),
        n_cpu_slots = config.get('n_cpu_slots', 4),
        log_dir     = work_dir / 'agent7',
        timeout     = config.get('scheduler_timeout', 300.0),
    )

    # ── 实例化所有 Agent ──────────────────────────────────────────────

    agent0 = OrchestratorAgent(
        bus=bus, reasoner=make_reasoner(), memory=memory,
        work_dir=work_dir / 'agent0', config=config,
    )

    agent1 = FeatureExtractionAgent(
        bus=bus, reasoner=make_reasoner(),
        work_dir            = work_dir / 'agent1',
        data_csv            = config['data_csv'],
        output_dir          = Path(config['feature_dir']),
        patch_root          = config.get('patch_root', ''),
        checkpoint          = config.get('conch_checkpoint', ''),
        device              = config.get('device', 'cuda'),
        batch_size          = config.get('batch_size', 256),
        retention_threshold = config.get('retention_threshold', 0.3),
        shift_threshold     = config.get('shift_threshold', 0.3),
    )

    agent2 = ClusteringAgent(
        bus=bus, reasoner=make_reasoner(),
        work_dir        = work_dir / 'agent2',
        feature_dir     = Path(config['feature_dir']),
        data_csv        = config['data_csv'],
        output_dir      = Path(config['prototype_dir']),
        ot_tol          = config.get('ot_tol', 1e-3),
        n_sample_kmeans = config.get('n_sample_kmeans', 500),
        search_k        = config.get('search_k', [16, 32, 64]),
        methods         = config.get('methods', ['ot', 'kmeans', 'gmm']),
        ot_epsilon_list = config.get('ot_epsilon_list', [0.01, 0.05, 0.1, 0.2]),
    )

    agent3 = HypergraphAgent(
        bus=bus, reasoner=make_reasoner(),
        work_dir   = work_dir / 'agent3',
        proto_dir  = Path(config['prototype_dir']),
        output_dir = Path(config['hypergraph_dir']),
        k_sem      = config.get('k_sem', 5),
        msg_dir    = str(Path(config['prototype_dir'])),
    )

    agent4 = TrainingAgent(
        bus=bus, reasoner=make_reasoner(),
        work_dir       = work_dir / 'agent4',
        splits_dir     = Path(config['splits_dir']),
        hypergraph_dir = Path(config['hypergraph_dir']),
        output_dir     = Path(config['output_dir']),
        memory         = memory,
        base_args      = OrchestratorAgent._extract_train_params(config),
    )

    agent5 = EvaluationAgent(
        bus=bus, reasoner=make_reasoner(),
        work_dir   = work_dir / 'agent5',
        output_dir = Path(config['output_dir']),
    )

    agent6 = QAAgent(
        bus        = bus,
        output_dir = work_dir / 'agent6',
        reasoner   = make_reasoner(),
    )

    # ── 注册并启动 ────────────────────────────────────────────────────
    runner = AgentRunner()
    for agent in [agent0, agent1, agent2, agent3, agent4, agent5, agent6]:
        agent.poll_interval = max(0.05, float(config.get('poll_interval', 2)))
        runner.register(agent)

    print(f"\n{'='*60}")
    print(f"  多智能体生存分析系统启动")
    print(f"  LLM: {'已启用 ' + config.get('llm_model','') if config.get('api_key') else '规则降级模式'}")
    print(f"  目标 C-index: {config.get('cindex_target', 0.60)}")
    print(f"  最大重训次数 (Agent0): {config.get('max_retries', 3)}")
    print(f"  Agent4 自检门槛: {config.get('pretrain_cindex_gate', 0.55)}")
    print(f"  Agent4 自循环上限: {config.get('pretrain_max_retries', 5)}")
    print(f"  工作目录: {work_dir}")
    print(f"{'='*60}\n")

    agent0.bootstrap()
    runner.start_all()

    timeout = config.get('timeout_hours', 24) * 3600
    try:
        runner.wait_for(agent0, timeout)
    finally:
        runner.stop_all()
        runner.wait(timeout=1)
    if agent0.get_state()['phase'] != 'done':
        raise RuntimeError(agent0.get_state().get('reason', 'Coordinator stopped'))

    print(f"\n{'='*60}")
    print(f"  系统结束")
    final_status = runner.status()
    for name, s in final_status.items():
        state = s.get('state', {})
        c = state.get('last_cindex')
        retries = state.get('retry_count', 0)
        if c is not None:
            print(f"  {name}: C-index={c:.4f}  重训次数={retries}")
    print(f"{'='*60}\n")

    memory.print_summary(dataset=config.get('dataset_name', ''))


# ═══════════════════════════════════════════════════════════════════════
# 命令行入口
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='多智能体病理图像生存分析系统',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--config',   required=True, help='config.json 路径')
    parser.add_argument('--work_dir', required=True, help='工作目录（日志/总线/经验库）')
    args = parser.parse_args()

    with open(args.config, encoding='utf-8') as f:
        config = json.load(f)

    # 过滤掉 config.json 里的注释 key（__section_* 等）
    config = {k: v for k, v in config.items()
              if not k.startswith('_')}

    launch_system(config, args.work_dir)
