import json
import pickle
import numpy as np
from pathlib import Path
from datetime import datetime
import sys as _sys_a6
_sys_a6.path.insert(0, str(Path(__file__).parent))
from agent_base import BaseAgent, FilePersistentBus
from agent_core import LLMReasoner, MSG_TYPE


class QAAgent(BaseAgent):

    GATES = {
        'feature_retention_min':   0.30,
        'nan_ratio_max':           0.01,
        'prototype_diversity_min': 0.15,
        'ot_convergence_error_max':0.01,
        'spa_fallback_rate_max':   0.10,
        'h_matrix_nan_max':        0.00,   # 不允许任何 NaN
        'h_zero_row_ratio_max':    0.05,   # 全零行比例上限
        'val_cindex_min':          0.52,
        'loss_nan_tolerance':      False,  # 不允许 NaN loss
    }

    AGENT_GOAL = '确保每个流水线步骤的输出质量达标，发现问题立即否决'
    AGENT_ROLE = '质量仲裁专家，独立于主流程对每步输出进行质检'

    def __init__(self, bus=None, output_dir: Path | None = None,
                 reasoner: LLMReasoner | None = None):

        _work_dir = Path(output_dir) if output_dir else Path('.')
        if reasoner is None:
            import os as _os
            reasoner = LLMReasoner(
                api_key   = _os.environ.get('OPENAI_API_KEY', ''),
                model     = _os.environ.get('LLM_MODEL', 'gpt-4o-mini'),
                rule_only = not bool(_os.environ.get('OPENAI_API_KEY', '')),
            )
        # 兼容旧版 bus（原 AgentMessageBus）和新版 FilePersistentBus
        super().__init__('Agent6', bus or FilePersistentBus(_work_dir / 'bus.json'),
                         reasoner, _work_dir)

        # ★ 保留原有属性（不修改）
        self.output_dir = Path(output_dir) if output_dir else Path('.')
        self._log: list = []

    # ------------------------------------------------------------------
    # 统一入口
    # ------------------------------------------------------------------
    def check_step(self, step_num: int, data_dir: Path) -> tuple[bool, list]:
        """
        检查指定步骤的输出质量。
        返回 (passed: bool, issues: list[str])
        """
        data_dir = Path(data_dir)
        checkers = {
            1: self._check_step1,
            2: self._check_step2,
            3: self._check_step3,
            4: self._check_step4,
            5: self._check_step5,
        }
        checker = checkers.get(step_num)
        if checker is None:
            return True, []

        passed, issues = checker(data_dir)
        self._record(step_num, passed, issues, data_dir)

        if not passed:
            self._send_alert(step_num, issues)

        return passed, issues

    # ------------------------------------------------------------------
    # Step 1：特征提取质量检查
    # ------------------------------------------------------------------
    def _check_step1(self, feature_dir: Path) -> tuple[bool, list]:
        issues = []

        report = feature_dir / 'feature_quality_report.json'
        if report.exists():
            with open(report) as f:
                r = json.load(f)
            if not r.get('overall_pass', True):
                low = r.get('retention', {}).get('low_count', 0)
                issues.append(f"feature_quality_report: 低保留率 WSI={low}")
        else:
            # 降级检查：采样几个 .pt 文件查 NaN
            pt_files = list(feature_dir.glob('*.pt'))[:10]
            for pt in pt_files:
                try:
                    import torch
                    feat = torch.load(pt, map_location='cpu')
                    if isinstance(feat, torch.Tensor):
                        nan_ratio = float(feat.isnan().float().mean())
                        if nan_ratio > self.GATES['nan_ratio_max']:
                            issues.append(f"{pt.name}: NaN比例={nan_ratio:.3f}")
                except Exception as e:
                    issues.append(f"{pt.name}: 读取失败 {e}")

        return len(issues) == 0, issues

    # ------------------------------------------------------------------
    # Step 2：原型聚类质量检查
    # ------------------------------------------------------------------
    def _check_step2(self, proto_dir: Path) -> tuple[bool, list]:
        issues = []

        report = proto_dir / 'search_report.json'
        if not report.exists():
            return False, ['search_report.json 不存在']

        with open(report) as f:
            r = json.load(f)
        best = r.get('best_config', {})

        # 多样性检查
        diversity = best.get('mean_diversity', 0)
        if diversity < self.GATES['prototype_diversity_min']:
            issues.append(f"原型多样性={diversity:.4f} 低于 {self.GATES['prototype_diversity_min']}")

        # OT 收敛检查
        conv_err = best.get('mean_conv_error', 1)
        if conv_err > self.GATES['ot_convergence_error_max']:
            issues.append(f"OT收敛误差={conv_err:.5f} 超标")

        # 抽查 pkl 文件中原型是否含 NaN
        config_dir = proto_dir / best.get('config_dir', '')
        if not config_dir.exists():
            config_dir = proto_dir
        sample_pkls = list(config_dir.glob('*.pkl'))[:5]
        for pkl in sample_pkls:
            try:
                with open(pkl, 'rb') as f:
                    d = pickle.load(f)
                protos = np.array(d.get('prototypes', []))
                if np.isnan(protos).any():
                    issues.append(f"{pkl.name}: 原型含 NaN")
            except Exception as e:
                issues.append(f"{pkl.name}: 读取失败 {e}")

        return len(issues) == 0, issues

    # ------------------------------------------------------------------
    # Step 3：超图构建质量检查（最关键）
    # ------------------------------------------------------------------
    def _check_step3(self, hg_dir: Path) -> tuple[bool, list]:
        issues = []

        summary = hg_dir / 'verify' / 'summary.json'
        if not summary.exists():
            return False, ['verify/summary.json 不存在']

        with open(summary) as f:
            r = json.load(f)

        # 回退率检查
        fallback_rate = r.get('fallback_rate', 1.0)
        if fallback_rate > self.GATES['spa_fallback_rate_max']:
            issues.append(f"Delaunay回退率={fallback_rate*100:.1f}% 超过10%阈值")

        # 抽查 H 矩阵是否含 NaN / 全零行
        sample_pkls = list(hg_dir.glob('*.pkl'))[:10]
        nan_count = 0
        zero_row_count = 0
        total_k = 0

        for pkl in sample_pkls:
            try:
                with open(pkl, 'rb') as f:
                    d = pickle.load(f)
                H_sem = np.array(d.get('H_sem', [[]]))
                H_spa = np.array(d.get('H_spa', [[]]))
                K = H_sem.shape[0]
                total_k += K

                if np.isnan(H_sem).any() or np.isnan(H_spa).any():
                    nan_count += 1

                zero_rows_sem = (H_sem.sum(axis=1) == 0).sum()
                zero_rows_spa = (H_spa.sum(axis=1) == 0).sum()
                zero_row_count += zero_rows_sem + zero_rows_spa
            except Exception as e:
                issues.append(f"{pkl.name}: 读取失败 {e}")

        if nan_count > 0:
            issues.append(f"发现 {nan_count} 个 H 矩阵含 NaN（严重）")

        if total_k > 0:
            zero_ratio = zero_row_count / (total_k * 2 * len(sample_pkls) + 1e-6)
            if zero_ratio > self.GATES['h_zero_row_ratio_max']:
                issues.append(f"H矩阵全零行比例={zero_ratio:.3f} 超标")

        return len(issues) == 0, issues

    # ------------------------------------------------------------------
    # Step 4：训练质量检查
    # ------------------------------------------------------------------
    def _check_step4(self, output_dir: Path) -> tuple[bool, list]:
        issues = []

        run_dirs = sorted(output_dir.glob('run_*'))
        if not run_dirs:
            return False, ['无 run_* 目录']

        latest = run_dirs[-1]
        summary = latest / 'summary.json'
        if not summary.exists():
            return False, [f'{latest.name}/summary.json 不存在']

        with open(summary) as f:
            r = json.load(f)

        c_mean = r.get('c_index', {}).get('mean', 0)
        if c_mean < self.GATES['val_cindex_min']:
            issues.append(f"C-index均值={c_mean:.4f} 低于随机基线0.52")

        # 检查是否有 NaN loss（从折子目录中检查）
        for fold_dir in sorted(latest.glob('fold_*')):
            health = fold_dir / 'health_log.json'
            if health.exists():
                with open(health) as f:
                    h = json.load(f)
                if h.get('nan_loss_detected', False):
                    issues.append(f"{fold_dir.name}: 检测到 NaN loss")

        return len(issues) == 0, issues

    # ------------------------------------------------------------------
    # Step 5：评估质量检查
    # ------------------------------------------------------------------
    def _check_step5(self, run_dir: Path) -> tuple[bool, list]:
        issues = []

        report = run_dir / 'eval_report.json'
        if not report.exists():
            return False, ['eval_report.json 不存在']

        with open(report) as f:
            r = json.load(f)

        # 检查三个指标是否都存在且合理
        for metric in ['c_index', 'ibs', 'time_auc']:
            val = r.get(metric)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                issues.append(f"{metric} 缺失或为NaN")

        return len(issues) == 0, issues

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _send_alert(self, step_num: int, issues: list):
        """质检失败时向 Agent0 发告警"""
        if self.bus is None:
            print(f"  [Agent6-QA] ⚠ Step{step_num} 质检失败: {issues}")
            print(f"  [Agent6-QA] 消息总线未绑定，无法发送告警")
            return

        severity = 'qa_halt' if step_num in (3, 4) else 'qa_warn'
        self.bus.send_alert(
            from_agent='Agent6-QA',
            content={
                'trigger': severity,
                'step':    step_num,
                'issues':  issues,
                'message': f'Step{step_num} 质检发现 {len(issues)} 个问题',
            },
            priority=2 if severity == 'qa_halt' else 1,
        )
        print(f"  [Agent6-QA] {'❌ 否决' if severity == 'qa_halt' else '⚠ 警告'} "
              f"Step{step_num}: {issues}")

    def _record(self, step_num: int, passed: bool, issues: list, data_dir: Path):
        entry = {
            'timestamp': datetime.now().isoformat(),
            'step':      step_num,
            'data_dir':  str(data_dir),
            'passed':    passed,
            'issues':    issues,
        }
        self._log.append(entry)

        log_path = self.output_dir / 'qa_log.json'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, 'w') as f:
            json.dump(self._log, f, indent=2, ensure_ascii=False)

    def print_summary(self):
        print(f"\n  [Agent6-QA] 质检报告（共 {len(self._log)} 次检查）")
        for entry in self._log:
            status = '✓' if entry['passed'] else '✗'
            print(f"    Step{entry['step']} {status}  "
                  f"{entry['timestamp'][:16]}  "
                  f"{'OK' if entry['passed'] else str(entry['issues'][:2])}")

    # =======================================================================
    # ★ BaseAgent 三个方法（追加，上方所有原有方法一行未改）
    # =======================================================================

    def perceive(self) -> dict:
        """
        感知：检查收件箱中来自各智能体的 qa_check 请求
        + 主动扫描已知输出目录判断是否有新内容需要质检
        """
        msgs = self.receive_messages()

        qa_requests = [
            m for m in msgs
            if m['type'] == MSG_TYPE.EVENT
            and m['content'].get('cmd') == 'qa_check'
        ]

        has_new = bool(qa_requests)
        return {
            'messages':    msgs,
            'qa_requests': qa_requests,
            'has_new':     has_new,
        }

    def decide(self, perception: dict) -> dict:
        """
        决策：用自己的 LLM 判断质检失败时应发 qa_warn 还是 qa_halt
        （当前阶段直接映射规则；LLM 可在模糊情况给出更细致判断）
        """
        if not perception['qa_requests']:
            return {'action': 'wait'}

        req     = perception['qa_requests'][-1]
        step    = req['content'].get('step', 0)
        data_dir= req['content'].get('data_dir', '')

        return self.llm_decide(
            context={
                'step':     step,
                'data_dir': data_dir,
                'gates':    self.GATES,
            },
            goal=self.AGENT_GOAL,
            options=['run_qa_check'],
            schema={
                'action':   'run_qa_check',
                'step':     '需要质检的步骤编号（int）',
                'data_dir': '数据目录路径',
                'reason':   '质检策略说明',
            },
            fallback_fn=lambda ctx: {
                'action':   'run_qa_check',
                'step':     step,
                'data_dir': data_dir,
                'reason':   '规则降级：直接执行质检',
            },
        )

    def act(self, decision: dict) -> None:
        """
        行动：调用原有 check_step() 执行质检，结果广播给 Agent0
        """
        if decision.get('action') != 'run_qa_check':
            return

        step     = decision.get('step', 0)
        data_dir = Path(decision.get('data_dir', '.'))

        # ★ 调用原有质检方法（完全不修改）
        passed, issues = self.check_step(step, data_dir)

        # 质检结果广播给 Agent0
        self.send_to('Agent0', {
            'stage_complete': f'qa_step{step}',
            'qa_passed':      passed,
            'qa_issues':      issues,
            'step':           step,
        }, msg_type=MSG_TYPE.EVENT)

        if not passed:
            # _send_alert 已在 check_step 内部调用，这里补充结构化广播
            severity = 'qa_halt' if step in (3, 4) else 'qa_warn'
            print(f"  [Agent6] {'❌ 否决' if severity == 'qa_halt' else '⚠ 警告'} "
                  f"Step{step}: {issues[:2]}")
