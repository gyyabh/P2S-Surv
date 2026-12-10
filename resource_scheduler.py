import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import json


class SchedulerAgent:

    def __init__(
        self,
        n_gpu_slots: int = 1,       # 可并发的 GPU 任务数
        n_cpu_slots: int = 4,       # CPU 任务并发数（预留）
        log_dir:     Path | None = None,
        timeout:     float = 300.0, # 等待资源的最大秒数
    ):
        self.n_gpu_slots = n_gpu_slots
        self.n_cpu_slots = n_cpu_slots
        self.timeout     = timeout
        self._gpu_sem    = threading.Semaphore(n_gpu_slots)
        self._lock       = threading.Lock()
        self._queue: list = []   # 等待队列（(priority, task_name)）
        self._active: list= []   # 当前活跃任务
        self._log: list   = []
        self._log_path    = Path(log_dir) / 'scheduler_log.json' \
                            if log_dir else None

        print(f"  [Agent7-Scheduler] 初始化: GPU槽位={n_gpu_slots}, "
              f"CPU槽位={n_cpu_slots}")

    # ------------------------------------------------------------------
    # context manager：acquire GPU slot
    # ------------------------------------------------------------------
    @contextmanager
    def acquire(self, task_name: str, priority: int = 0):
        """
        申请 GPU 资源。priority 越低越优先（0=最高）。
        with scheduler.acquire('Agent2-K32', priority=1):
            ...  # 任务代码
        """
        start_time = time.time()
        self._enqueue(task_name, priority)

        acquired = self._gpu_sem.acquire(timeout=self.timeout)
        wait_sec = time.time() - start_time

        if not acquired:
            self._dequeue(task_name)
            raise TimeoutError(
                f"[Agent7] {task_name} 等待GPU超时({self.timeout:.0f}s)")

        self._dequeue(task_name)
        self._active.append(task_name)
        self._record('acquire', task_name, wait_sec)
        print(f"  [Agent7-Scheduler] ▶ 开始: {task_name}  "
              f"(等待{wait_sec:.1f}s, 活跃任务={len(self._active)})")

        try:
            yield
        finally:
            self._gpu_sem.release()
            self._active.remove(task_name)
            run_sec = time.time() - start_time - wait_sec
            self._record('release', task_name, run_sec)
            print(f"  [Agent7-Scheduler] ■ 完成: {task_name}  "
                  f"(运行{run_sec:.1f}s)")

    # ------------------------------------------------------------------
    # 并发 K 值搜索  ★ Agent2 专用
    # ------------------------------------------------------------------
    def parallel_k_search(
        self,
        fn,                       # callable: (k: int) -> dict
        k_values: list,           # [16, 32, 64]
        max_workers: int | None = None,
    ) -> dict:

        workers = max_workers or min(len(k_values), self.n_gpu_slots)
        print(f"  [Agent7-Scheduler] K值并发搜索: {k_values}  "
              f"workers={workers}")

        results = {}

        if workers == 1:
            # 串行（保持与原版完全兼容）
            for k in k_values:
                print(f"  [Agent7-Scheduler] 串行搜索 K={k}...")
                with self.acquire(f'K_search_K={k}', priority=k // 16):
                    results[k] = fn(k)
        else:
            # 并发
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_k = {
                    executor.submit(self._k_task, fn, k): k
                    for k in k_values
                }
                for future in as_completed(future_to_k):
                    k = future_to_k[future]
                    try:
                        results[k] = future.result()
                    except Exception as e:
                        print(f"  [Agent7-Scheduler] K={k} 搜索失败: {e}")
                        results[k] = None

        print(f"  [Agent7-Scheduler] K值搜索完成: "
              f"{[k for k in results if results[k] is not None]} 成功")
        return results

    def _k_task(self, fn, k: int):
        with self.acquire(f'K_search_K={k}', priority=k // 16):
            return fn(k)

    # ------------------------------------------------------------------
    # 多数据集并发  ★ orchestrator 专用
    # ------------------------------------------------------------------
    def parallel_datasets(
        self,
        dataset_fns: dict,        # {dataset_name: callable}
        max_workers: int | None = None,
    ) -> dict:

        workers = max_workers or min(len(dataset_fns), self.n_gpu_slots)
        print(f"  [Agent7-Scheduler] 多数据集并发: "
              f"{list(dataset_fns.keys())}  workers={workers}")

        results = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_name = {
                executor.submit(fn): name
                for name, fn in dataset_fns.items()
            }
            for future in as_completed(future_to_name):
                name = future_to_name[future]
                try:
                    results[name] = future.result()
                    print(f"  [Agent7-Scheduler] ✓ {name} 完成")
                except Exception as e:
                    results[name] = e
                    print(f"  [Agent7-Scheduler] ✗ {name} 失败: {e}")

        return results

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------
    def status(self) -> dict:
        return {
            'active_tasks':     list(self._active),
            'waiting_tasks':    [q[1] for q in self._queue],
            'gpu_slots_free':   self._gpu_sem._value,
            'gpu_slots_total':  self.n_gpu_slots,
        }

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _enqueue(self, task_name: str, priority: int):
        with self._lock:
            self._queue.append((priority, task_name))
            self._queue.sort(key=lambda x: x[0])

    def _dequeue(self, task_name: str):
        with self._lock:
            self._queue = [(p, n) for p, n in self._queue
                           if n != task_name]

    def _record(self, event: str, task_name: str, seconds: float):
        entry = {
            'timestamp': datetime.now().isoformat(),
            'event':     event,
            'task':      task_name,
            'seconds':   round(seconds, 2),
        }
        self._log.append(entry)
        if self._log_path:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._log_path, 'w') as f:
                json.dump(self._log, f, indent=2)
