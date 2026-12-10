import json
import os
import time
from pathlib import Path
from datetime import datetime
from typing import Any


# -----------------------------------------------------------------------
# 0. 消息类型常量  ★ 新增
# -----------------------------------------------------------------------

class MSG_TYPE:
    EVENT    = 'event'      # 广播/通知（原有）
    ALERT    = 'alert'      # 告警，触发编排器强制决策（新增）
    REQUEST  = 'request'    # 点对点请求，期待回应（新增）
    RESPONSE = 'response'   # 对 request 的回应（新增）


# -----------------------------------------------------------------------
# 1. LLM 推理引擎（保持不变）
# -----------------------------------------------------------------------

class LLMReasoner:


    def __init__(
        self,
        api_key:    str  = '',
        base_url:   str  = '',
        model:      str  = '',
        rule_only:  bool = False,
        timeout:    int  = 60,
        max_retries:int  = 3,
    ):
        self.model      = model
        self.rule_only  = rule_only
        self.timeout    = timeout
        self.max_retries= max_retries
        self._client    = None

        self.api_key = api_key or os.environ.get('OPENAI_API_KEY', '')
        self.base_url = base_url

        if not rule_only and self.api_key:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key  = self.api_key,
                    base_url = self.base_url,
                    timeout  = self.timeout,
                )
                print(f"  [LLM] ✓ 已连接: {model} @ {base_url}")
            except ImportError:
                print("  [LLM] openai 包未安装，退化为规则模式")
            except Exception as e:
                print(f"  [LLM] 连接失败: {e}，退化为规则模式")
        else:
            print("  [LLM] 规则模式（无 LLM）")

    @property
    def available(self) -> bool:
        return self._client is not None and not self.rule_only

    def reason(
        self,
        prompt:         str,
        output_schema:  dict | None = None,
        fallback:       Any = None,
        agent_name:     str = 'Agent',
    ) -> Any:
        if not self.available:
            return fallback

        schema_hint = ''
        if output_schema:
            schema_hint = f"\n\n请严格输出如下 JSON 格式，不要包含任何其他文字：\n{json.dumps(output_schema, ensure_ascii=False, indent=2)}"

        system_msg = (
            f"你是病理图像生存分析系统中的 {agent_name}，"
            "负责根据观测数据做出专业决策。"
            "你的输出将直接被程序解析，必须是合法的 JSON。"
        )

        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(
                    model    = self.model,
                    messages = [
                        {'role': 'system', 'content': system_msg},
                        {'role': 'user',   'content': prompt + schema_hint},
                    ],
                    temperature        = 0.1,
                    response_format    = {'type': 'json_object'},
                )
                text   = resp.choices[0].message.content
                result = json.loads(text)
                return result

            except Exception as e:
                wait = 2 ** attempt
                print(f"  [LLM] {agent_name} 推理失败(attempt {attempt+1}): {e}"
                      f"，{wait}s 后重试")
                time.sleep(wait)

        print(f"  [LLM] {agent_name} 全部重试失败，使用 fallback")
        return fallback


# -----------------------------------------------------------------------
# 2. 智能体消息总线（升级版）
# -----------------------------------------------------------------------

class AgentMessageBus:


    def __init__(self, log_dir: Path | None = None):
        self._channels: dict[str, list] = {}
        self._history:  list            = []
        self._log_path  = Path(log_dir) / 'message_history.json' \
                          if log_dir else None
        self._msg_counter = 0

    def _new_id(self) -> str:
        self._msg_counter += 1
        return f"msg_{datetime.now().strftime('%H%M%S')}_{self._msg_counter:04d}"

    def send(
        self,
        from_agent: str,
        to_agent:   str,
        msg_type:   str,
        content:    dict,
        priority:   int = 0,
        reply_to:   str = '',
    ):
        msg_id = self._new_id()
        msg = {
            'msg_id':    msg_id,
            'from':      from_agent,
            'to':        to_agent,
            'type':      msg_type,
            'content':   content,
            'priority':  priority,
            'reply_to':  reply_to,
            'timestamp': datetime.now().isoformat(),
            'read':      False,
        }
        if to_agent == 'broadcast':
            for ch in self._channels:
                self._channels[ch].append(msg.copy())
        else:
            if to_agent not in self._channels:
                self._channels[to_agent] = []
            self._channels[to_agent].append(msg)

        self._history.append(msg)
        self._persist()

        pri_label = {0: '', 1: '[高优先级]', 2: '[紧急]'}.get(priority, '')
        print(f"  [消息总线] {from_agent} → {to_agent} | "
              f"类型={msg_type}{pri_label} | {str(content)[:80]}...")
        return msg_id

    def send_alert(
        self,
        from_agent: str,
        content:    dict,
        priority:   int = 1,
    ) -> str:

        content.setdefault('trigger', 'unknown')
        return self.send(
            from_agent = from_agent,
            to_agent   = 'Agent0',
            msg_type   = MSG_TYPE.ALERT,
            content    = content,
            priority   = priority,
        )


    def send_request(
        self,
        from_agent: str,
        to_agent:   str,
        content:    dict,
    ) -> str:
        """发送 request 消息，返回 msg_id 用于等待 response"""
        return self.send(
            from_agent = from_agent,
            to_agent   = to_agent,
            msg_type   = MSG_TYPE.REQUEST,
            content    = content,
            priority   = 1,
        )

    def send_response(
        self,
        from_agent:  str,
        to_agent:    str,
        content:     dict,
        reply_to:    str,
    ) -> str:
        return self.send(
            from_agent = from_agent,
            to_agent   = to_agent,
            msg_type   = MSG_TYPE.RESPONSE,
            content    = content,
            reply_to   = reply_to,
        )


    def receive(self, agent_id: str) -> list:
        msgs = self._channels.pop(agent_id, [])
        for m in msgs:
            m['read'] = True
        return msgs

    def peek(self, agent_id: str) -> list:
        return list(self._channels.get(agent_id, []))


    def get_alerts(self, unread_only: bool = False) -> list:
        alerts = [m for m in self._history if m['type'] == MSG_TYPE.ALERT]
        if unread_only:
            alerts = [m for m in alerts if not m['read']]
        return sorted(alerts, key=lambda m: -m.get('priority', 0))

    def get_history(
        self,
        from_agent: str | None = None,
        msg_type:   str | None = None,
    ) -> list:
        result = self._history
        if from_agent:
            result = [m for m in result if m['from'] == from_agent]
        if msg_type:
            result = [m for m in result if m['type'] == msg_type]
        return result

    def _persist(self):
        if self._log_path:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._log_path, 'w') as f:
                json.dump(self._history, f, indent=2, ensure_ascii=False)




class OrchestratorMemory:


    def __init__(
        self,
        memory_path: str      = './agent_memory.json',
        reasoner:    LLMReasoner | None = None,
    ):
        self.path     = Path(memory_path)
        self.reasoner = reasoner
        self.records  = self._load()

    def _load(self) -> list:
        if self.path.exists():
            with open(self.path, encoding='utf-8') as f:
                records = json.load(f)
            print(f"  [经验库] 加载 {len(records)} 条历史记录")
            return records
        return []

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, 'w', encoding='utf-8') as f:
            json.dump(self.records, f, indent=2, ensure_ascii=False)

    def _auto_tag(self, config: dict, metrics: dict, health: dict) -> list:
        tags = []
        c    = metrics.get('c_index',  0)
        ibs  = metrics.get('ibs',      1)
        intr = health.get('total_interventions', 0)

        if c > 0.60:    tags.append('excellent_cindex')
        elif c > 0.58:  tags.append('good_cindex')
        elif c > 0.55:  tags.append('acceptable_cindex')
        else:           tags.append('poor_cindex')

        if ibs < 0.35:   tags.append('good_calibration')
        elif ibs < 0.40: tags.append('acceptable_calibration')
        else:            tags.append('poor_calibration')

        if intr > 50:    tags.append('very_unstable')
        elif intr > 20:  tags.append('unstable')
        elif intr > 5:   tags.append('slightly_unstable')
        else:            tags.append('stable')

        lr = config.get('lr', 0)
        if lr >= 1e-4:   tags.append('high_lr')
        elif lr >= 5e-5: tags.append('medium_lr')
        else:            tags.append('low_lr')

        return tags

    def save_experiment(self, dataset: str, config: dict,
                        metrics: dict, health: dict):
        tags   = self._auto_tag(config, metrics, health)
        record = {
            'timestamp': datetime.now().isoformat(),
            'dataset':   dataset,
            'config':    config,
            'metrics':   metrics,
            'health':    health,
            'tags':      tags,
        }
        if self.reasoner and self.reasoner.available:
            summary = self.reasoner.reason(
                prompt = (
                    f"请用一句话总结以下实验结果，重点说明主要问题或亮点：\n"
                    f"配置: lr={config.get('lr')}, dropout={config.get('dropout')}, "
                    f"weight_decay={config.get('weight_decay')}, "
                    f"n_hgnn_layers={config.get('n_hgnn_layers')}\n"
                    f"结果: C-index={metrics.get('c_index','?'):.4f}, "
                    f"IBS={metrics.get('ibs','?'):.4f}, "
                    f"干预次数={health.get('total_interventions','?')}\n"
                    f"标签: {tags}"
                ),
                output_schema  = {'summary': '一句话总结'},
                fallback       = {'summary': ''},
                agent_name     = '经验总结智能体',
            )
            record['llm_note'] = summary.get('summary', '')

        self.records.append(record)
        self._save()
        print(f"  [经验库] 已保存实验记录，当前共 {len(self.records)} 条")
        if 'llm_note' in record and record['llm_note']:
            print(f"  [经验库] LLM 总结: {record['llm_note']}")

    def suggest_next_config(self, dataset: str, current_config: dict,
                            current_metrics: dict) -> dict:
        if not self.reasoner or not self.reasoner.available:
            return {}

        dataset_records = [r for r in self.records if r.get('dataset') == dataset]
        if not dataset_records:
            dataset_records = self.records
        recent = dataset_records[-6:]
        history_text = json.dumps([
            {
                'lr':           r['config'].get('lr'),
                'dropout':      r['config'].get('dropout'),
                'weight_decay': r['config'].get('weight_decay'),
                'n_hgnn_layers':r['config'].get('n_hgnn_layers'),
                'n_bins':       r['config'].get('n_bins'),
                'c_index':      r['metrics'].get('c_index'),
                'ibs':          r['metrics'].get('ibs'),
                'interventions':r['health'].get('total_interventions'),
                'tags':         r['tags'],
            }
            for r in recent
        ], indent=2, ensure_ascii=False)

        prompt = f"""
你是一个病理图像生存分析的超参数优化专家智能体。

数据集信息：{dataset}（约 600 例，事件率约 35%，训练集约 345 例）

历史实验记录（最近 {len(recent)} 次）：
{history_text}

当前实验结果：
- C-index: {current_metrics.get('c_index', '?')}
- IBS: {current_metrics.get('ibs', '?')}
- 干预次数: {current_metrics.get('total_interventions', '?')}

请分析以上实验趋势，推荐下一组超参数。
注意事项：
- 训练集只有 345 例，过拟合风险高
- 当前最佳 C-index 约 0.58，目标是稳定超过 0.60
- 干预次数 > 50 说明训练不稳定，需要降低 lr 或增大正则化
- n_bins 过大（如 6）会降低 C-index，当前数据量适合 n_bins=4
"""
        schema = {
            'lr':            '推荐的学习率（float）',
            'dropout':       '推荐的 dropout（float，0.3~0.6）',
            'weight_decay':  '推荐的权重衰减（float）',
            'n_hgnn_layers': '推荐的 HGNN 层数（int，1~3）',
            'n_bins':        '推荐的时间区间数（int，4~6）',
            'warmup_epochs': '推荐的预热轮数（int）',
            'reasoning':     '推荐理由（中文，说明调整依据）',
            'expected_improvement': '预期改善方向（字符串）',
        }
        result = self.reasoner.reason(
            prompt        = prompt,
            output_schema = schema,
            fallback      = {},
            agent_name    = '超参推荐智能体',
        )
        if result:
            print(f"\n  [经验库] LLM 推荐超参：")
            for k, v in result.items():
                if k != 'reasoning':
                    print(f"    {k} = {v}")
            print(f"  [经验库] 推荐理由: {result.get('reasoning', '')}")
        return result

    def get_best_config(self, dataset: str = '') -> dict | None:
        records = [r for r in self.records
                   if not dataset or r.get('dataset') == dataset]
        if not records:
            return None
        return max(records, key=lambda r: r['metrics'].get('c_index', 0))

    def print_summary(self, dataset: str = ''):
        records = [r for r in self.records
                   if not dataset or r.get('dataset') == dataset]
        if not records:
            print("  [经验库] 暂无历史记录")
            return
        print(f"\n  [经验库] 历史实验汇总（{len(records)} 条）")
        print(f"  {'时间':<20} {'C-index':>8} {'IBS':>8} {'干预':>6} {'标签'}")
        print(f"  {'-'*70}")
        for r in records[-10:]:
            ts   = r['timestamp'][:16]
            c    = r['metrics'].get('c_index', 0)
            ibs  = r['metrics'].get('ibs',     0)
            intr = r['health'].get('total_interventions', 0)
            tags = ','.join(r.get('tags', [])[:3])
            print(f"  {ts:<20} {c:>8.4f} {ibs:>8.4f} {intr:>6} {tags}")


# -----------------------------------------------------------------------
# 4. AlertHandler  ★ 全新组件
# -----------------------------------------------------------------------

class AlertHandler:

    # 规则降级决策表
    _RULE_DECISIONS = {
        'low_cindex': {
            'action': 'rerun_step2',
            'target_agent': 'Agent2',
            'params': {'expand_k': True},
            'reason': 'C-index低于阈值，规则决策：扩大K值重新聚类',
        },
        'high_fallback_rate': {
            'action': 'rerun_step2',
            'target_agent': 'Agent2',
            'params': {'expand_k': True},
            'reason': 'Delaunay回退率高，规则决策：重新聚类以改善空间分布',
        },
        'gradient_anomaly': {
            'action': 'continue',
            'target_agent': '',
            'params': {},
            'reason': '梯度异常已由Agent4自主干预，继续执行',
        },
        'qa_halt': {
            'action': 'abort',
            'target_agent': '',
            'params': {},
            'reason': 'QA Agent检测到严重质量问题，终止流程',
        },
    }

    def __init__(
        self,
        reasoner: LLMReasoner | None = None,
        memory:   OrchestratorMemory | None = None,
    ):
        self.reasoner = reasoner
        self.memory   = memory

    def handle(self, alert_msg: dict, system_state: dict | None = None) -> dict:

        content = alert_msg.get('content', {})
        trigger = content.get('trigger', 'unknown')
        sender  = alert_msg.get('from', 'unknown')

        print(f"\n  [AlertHandler] 收到告警: {sender} → trigger={trigger}")

        # ── LLM 决策路径 ─────────────────────────────────────────
        if self.reasoner and self.reasoner.available:
            history_snippet = []
            if self.memory and self.memory.records:
                history_snippet = [
                    {k: r.get(k) for k in ('timestamp','metrics','tags')}
                    for r in self.memory.records[-4:]
                ]

            decision = self.reasoner.reason(
                prompt=f"""
你是编排器决策智能体（Agent0）。收到来自 {sender} 的告警：

告警类型 (trigger): {trigger}
告警内容: {json.dumps(content, ensure_ascii=False, indent=2)}
当前系统状态: {json.dumps(system_state or {}, ensure_ascii=False)}
近期实验历史: {json.dumps(history_snippet, ensure_ascii=False, indent=2)}

可选决策：
- continue            : 不干预，继续后续步骤
- rerun_step2         : 要求 Agent2 以新参数重新聚类（再跑 Step3 和 Step4）
- rerun_step3         : 要求 Agent3 以新 k_sem 重建超图（再跑 Step4）
- rerun_step2_and_step3: 同时重跑 Step2 和 Step3
- abort               : 终止流程，等待人工介入

请综合告警内容和历史经验做出最合理的决策。
""",
                output_schema={
                    'action':       'continue|rerun_step2|rerun_step3|rerun_step2_and_step3|abort',
                    'target_agent': '目标智能体名称（如Agent2）',
                    'params':       '重跑参数dict（如{"expand_k":true,"new_k_sem":7}）',
                    'reason':       '决策理由（中文）',
                },
                fallback=None,
                agent_name='Agent0-AlertHandler',
            )
            if decision and decision.get('action'):
                decision['is_llm'] = True
                print(f"  [AlertHandler] LLM决策: {decision['action']} — {decision.get('reason','')}")
                return decision

        # ── 规则降级路径 ─────────────────────────────────────────
        rule = self._RULE_DECISIONS.get(trigger, {
            'action': 'continue',
            'target_agent': '',
            'params': {},
            'reason': f'未知告警类型({trigger})，默认继续执行',
        })
        decision = dict(rule)
        decision['is_llm'] = False
        print(f"  [AlertHandler] 规则决策: {decision['action']} — {decision['reason']}")
        return decision
