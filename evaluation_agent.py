import json
from pathlib import Path

from agent_base import BaseAgent, FilePersistentBus
from agent_core import MSG_TYPE


class EvaluationAgent(BaseAgent):


    AGENT_GOAL = "汇总训练脚本产生的测试指标并通知协调器"
    AGENT_ROLE = "主实验结果汇总智能体"

    def __init__(self, bus: FilePersistentBus, reasoner, work_dir: Path,
                 output_dir: Path):
        super().__init__("Agent5", bus, reasoner, work_dir)
        self.output_dir = Path(output_dir)
        self.update_state(status="waiting", reported_runs=[])

    def perceive(self) -> dict:
        messages = self.receive_messages()
        requests = [
            message for message in messages
            if message.get("type") == MSG_TYPE.EVENT
            and message.get("content", {}).get("cmd") == "start_evaluation"
        ]
        return {"requests": requests, "has_new": bool(requests)}

    def decide(self, perception: dict) -> dict:
        if not perception["requests"]:
            return {"action": "wait"}
        request = perception["requests"][-1]["content"]
        run_dir = request.get("run_dir")
        if not run_dir:
            run_dirs = sorted(self.output_dir.glob("run_*"))
            run_dir = str(run_dirs[-1]) if run_dirs else ""
        return {
            "action": "report",
            "run_dir": run_dir,
            "fallback_c_index": request.get("c_index"),
        }

    def act(self, decision: dict) -> None:
        if decision.get("action") != "report":
            return

        run_dir = Path(decision["run_dir"]) if decision.get("run_dir") else None
        if run_dir is None or not (run_dir / "summary.json").is_file():
            self.alert({
                "trigger": "evaluation_summary_missing",
                "run_dir": str(run_dir) if run_dir else "",
            }, priority=1)
            return

        with open(run_dir / "summary.json", "r", encoding="utf-8") as stream:
            summary = json.load(stream)

        self.send_to("Agent0", {
            "stage_complete": "evaluation",
            "run_dir": str(run_dir),
            "c_index": decision.get("fallback_c_index"),
            "metrics": {
                "c_index": summary.get("c_index"),
                "ibs": summary.get("ibs"),
                "time_auc": summary.get("time_auc"),
            },
        }, msg_type=MSG_TYPE.EVENT)
        self.update_state(status="done", last_run_dir=str(run_dir))
