import json
import time
import sys
import threading
import os
from abc import ABC, abstractmethod
from pathlib import Path
from datetime import datetime
from typing import Any
import json
import time
import threading
import os
from pathlib import Path
from datetime import datetime
from typing import Any
# ── tqdm 安全输出（防止多线程 print 破坏进度条）─────────────────────
try:
    from tqdm import tqdm as _tqdm
    def _tprint(msg: str):
        _tqdm.write(msg)
except ImportError:
    _tprint = print

# ── 跨平台文件锁（兼容 Windows / Linux / macOS）──────────────────────
if sys.platform == 'win32':
    import msvcrt

    def _flock_shared(f):
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)

    def _flock_exclusive(f):
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)

    def _funlock(f):
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
else:
    import fcntl

    def _flock_shared(f):
        fcntl.flock(f, fcntl.LOCK_SH)

    def _flock_exclusive(f):
        fcntl.flock(f, fcntl.LOCK_EX)

    def _funlock(f):
        fcntl.flock(f, fcntl.LOCK_UN)

from agent_core import LLMReasoner, AgentMessageBus, MSG_TYPE

class FilePersistentBus:
    # 类级别的锁字典，同一进程内所有实例共享
    _locks: dict = {}
    _locks_meta = threading.Lock()

    def __init__(self, bus_path: Path):
        self.bus_path  = Path(bus_path)
        self.lock_path = self.bus_path.with_suffix('.lock')
        self.bus_path.parent.mkdir(parents=True, exist_ok=True)

        # 每个 bus 文件对应一把进程内线程锁
        with FilePersistentBus._locks_meta:
            key = str(self.bus_path.resolve())
            if key not in FilePersistentBus._locks:
                FilePersistentBus._locks[key] = threading.Lock()
        self._lock = FilePersistentBus._locks[str(self.bus_path.resolve())]

        if not self.bus_path.exists():
            self._write({'channels': {}, 'history': [], 'counter': 0})

    def _read(self) -> dict:
        with open(self.bus_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _write(self, data: dict):
        with open(self.bus_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _atomic_update(self, fn):
        """线程安全的原子读-改-写"""
        with self._lock:
            try:
                data = self._read()
            except (FileNotFoundError, json.JSONDecodeError):
                data = {'channels': {}, 'history': [], 'counter': 0}
            data = fn(data)
            self._write(data)
            return data

    # ── 核心接口（兼容原 AgentMessageBus）────────────────────────────
    def send(self, from_agent: str, to_agent: str, msg_type: str,
             content: dict, priority: int = 0, reply_to: str = '') -> str:
        timestamp = datetime.now().isoformat()

        def _update(data):
            data['counter'] += 1
            msg_id = f"msg_{datetime.now().strftime('%H%M%S')}_{data['counter']:04d}"
            msg = {
                'msg_id':    msg_id,
                'from':      from_agent,
                'to':        to_agent,
                'type':      msg_type,
                'content':   content,
                'priority':  priority,
                'reply_to':  reply_to,
                'timestamp': timestamp,
                'read':      False,
            }
            targets = list(data['channels'].keys()) if to_agent == 'broadcast' \
                      else [to_agent]
            for t in targets:
                data['channels'].setdefault(t, []).append(msg)
            data['history'].append(msg)
            data['_last_msg_id'] = msg_id
            return data

        result = self._atomic_update(_update)
        msg_id = result.get('_last_msg_id', '')
        pri_label = {0: '', 1: '[高优先级]', 2: '[紧急]'}.get(priority, '')
        _tprint(f"  [总线] {from_agent} → {to_agent} | "
                f"{msg_type}{pri_label} | {str(content)[:60]}...")
        return msg_id

    def send_alert(self, from_agent: str, content: dict,
                   priority: int = 1) -> str:
        content.setdefault('trigger', 'unknown')
        return self.send(from_agent, 'Agent0', MSG_TYPE.ALERT,
                         content, priority)

    def send_request(self, from_agent: str, to_agent: str,
                     content: dict) -> str:
        return self.send(from_agent, to_agent, MSG_TYPE.REQUEST,
                         content, priority=1)

    def send_response(self, from_agent: str, to_agent: str,
                      content: dict, reply_to: str) -> str:
        return self.send(from_agent, to_agent, MSG_TYPE.RESPONSE,
                         content, reply_to=reply_to)

    def receive(self, agent_id: str) -> list:
        msgs = []
        def _update(data):
            msgs.extend(data['channels'].pop(agent_id, []))
            for m in msgs:
                m['read'] = True
            return data
        self._atomic_update(_update)
        return msgs

    def peek(self, agent_id: str) -> list:
        return list(self._read()['channels'].get(agent_id, []))

    def get_alerts(self, unread_only: bool = False) -> list:
        history = self._read()['history']
        alerts  = [m for m in history if m['type'] == MSG_TYPE.ALERT]
        if unread_only:
            alerts = [m for m in alerts if not m['read']]
        return sorted(alerts, key=lambda m: -m.get('priority', 0))

    def mark_alert_read(self, alert_id: str) -> bool:
        """将 history 中指定 msg_id 的告警标记为已读，返回是否找到并修改。"""
        found = [False]

        def _update(data):
            for msg in data['history']:
                if msg.get('msg_id') == alert_id and msg['type'] == MSG_TYPE.ALERT:
                    msg['read'] = True
                    found[0] = True
                    break
            return data

        self._atomic_update(_update)
        return found[0]

    def get_history(self, from_agent=None, msg_type=None) -> list:
        h = self._read()['history']
        if from_agent: h = [m for m in h if m['from'] == from_agent]
        if msg_type:   h = [m for m in h if m['type'] == msg_type]
        return h




class BaseAgent(ABC):

    AGENT_GOAL: str = ''       # 子类定义本智能体的核心目标（用于 LLM prompt）
    AGENT_ROLE: str = ''       # 子类定义角色描述

    def __init__(
        self,
        name:          str,
        bus:           FilePersistentBus,
        reasoner:      LLMReasoner,
        work_dir:      Path,
        poll_interval: float = 2.0,   # 消息轮询间隔（秒）
    ):
        self.name          = name
        self.bus           = bus
        self.reasoner      = reasoner
        self.work_dir      = Path(work_dir)
        self.poll_interval = poll_interval
        self._running      = False
        self._state: dict  = {}          # 智能体内部状态（跨循环持久）
        self._decision_log: list = []    # 所有决策记录

        self.work_dir.mkdir(parents=True, exist_ok=True)
        _tprint(f"  [{self.name}] 初始化完成 | LLM={'可用' if reasoner.available else '规则模式'}")

    # ── 子类必须实现 ──────────────────────────────────────────────────

    @abstractmethod
    def perceive(self) -> dict:

    @abstractmethod
    def decide(self, perception: dict) -> dict:


    @abstractmethod
    def act(self, decision: dict) -> None:

    def llm_decide(
        self,
        context:    dict,
        goal:       str,
        options:    list[str],
        schema:     dict | None = None,
        fallback_fn = None,
    ) -> dict:

        if not schema:
            schema = {
                'action':     f'从以下选项中选一个: {options}',
                'reason':     '决策理由（中文）',
                'params':     '行动参数（dict）',
                'confidence': '置信度 0.0~1.0',
            }

        prompt = f"""
你是 {self.name}，{self.AGENT_ROLE}。

你的核心目标：{goal or self.AGENT_GOAL}

当前环境感知：
{json.dumps(context, ensure_ascii=False, indent=2)}

可选行动：{options}

请基于以上信息，选择最合理的行动并说明理由。
"""
        result = self.reasoner.reason(
            prompt        = prompt,
            output_schema = schema,
            fallback      = None,
            agent_name    = self.name,
        )

        if result and result.get('action'):
            result['is_llm'] = True
            self._log_decision(context, result)
            return result

        # LLM 不可用或推理失败 → 调用规则降级
        if fallback_fn:
            rule_result = fallback_fn(context)
            rule_result['is_llm'] = False
            self._log_decision(context, rule_result)
            return rule_result

        # 最后兜底：不行动
        return {'action': 'wait', 'reason': 'LLM不可用且无规则降级', 'is_llm': False}

    # ── 事件循环 ─────────────────────────────────────────────────────

    def run(self, max_cycles: int = 0):

        self._running = True
        cycle = 0
        _tprint(f"  [{self.name}] ▶ 事件循环启动")

        while self._running:
            try:
                perception = self.perceive()

                if perception.get('has_new', False):
                    decision = self.decide(perception)
                    if decision.get('action') == 'wait' and perception.get('has_new') and self.name in ('Agent1','Agent2','Agent3','Agent4'):
                        raise RuntimeError(f'{self.name} cannot advance: {decision}')
                    self.act(decision)

            except Exception as e:
                _tprint(f"  [{self.name}] ❌ 事件循环异常: {e}")
                if self.name == 'Agent0':
                    self.update_state(phase='failed', reason=str(e))
                    break
                self.bus.send_alert(
                    from_agent = self.name,
                    content    = {'trigger': 'agent_error', 'error': str(e)},
                    priority   = 1,
                )

            cycle += 1
            if max_cycles and cycle >= max_cycles:
                break
            time.sleep(self.poll_interval)

        _tprint(f"  [{self.name}] ■ 事件循环结束（共{cycle}轮）")

    def stop(self):
        self._running = False

    def run_in_thread(self) -> threading.Thread:
        """在独立线程中启动事件循环，返回线程对象"""
        t = threading.Thread(target=self.run, daemon=True, name=self.name)
        t.start()
        return t

    # ── 便捷方法 ─────────────────────────────────────────────────────

    def receive_messages(self) -> list:
        return self.bus.receive(self.name)

    def send_to(self, to: str, content: dict, msg_type: str = MSG_TYPE.EVENT,
                priority: int = 0):
        return self.bus.send(self.name, to, msg_type, content, priority)

    def alert(self, content: dict, priority: int = 1):
        return self.bus.send_alert(self.name, content, priority)

    def request(self, to: str, content: dict) -> str:
        return self.bus.send_request(self.name, to, content)

    def respond(self, to: str, content: dict, reply_to: str):
        return self.bus.send_response(self.name, to, content, reply_to)

    def _log_decision(self, context: dict, decision: dict):
        entry = {
            'timestamp': datetime.now().isoformat(),
            'context':   context,
            'decision':  decision,
        }
        self._decision_log.append(entry)
        log_path = self.work_dir / f'{self.name}_decisions.json'
        with open(log_path, 'w') as f:
            json.dump(self._decision_log[-50:], f, indent=2, ensure_ascii=False)

    def get_state(self) -> dict:
        return dict(self._state)

    def update_state(self, **kwargs):
        self._state.update(kwargs)




class AgentRunner:


    def __init__(self):
        self._agents:  list[BaseAgent]      = []
        self._threads: list[threading.Thread] = []

    def register(self, agent: BaseAgent):
        self._agents.append(agent)
        return self

    def start_all(self):
        _tprint(f"\n[AgentRunner] 启动 {len(self._agents)} 个智能体")
        for agent in self._agents:
            t = agent.run_in_thread()
            self._threads.append(t)

    def stop_all(self):
        for agent in self._agents:
            agent.stop()

    def wait_for(self, agent, timeout):
        thread = self._threads[self._agents.index(agent)]
        thread.join(timeout)
        if thread.is_alive():
            raise TimeoutError(f'{agent.name} timed out: {agent.get_state()}')

    def wait(self, timeout: float = None):
        for t in self._threads:
            t.join(timeout=timeout)

    def status(self) -> dict:
        return {
            a.name: {'running': a._running, 'state': a.get_state()}
            for a in self._agents
        }