"""Offline Banking simulator cases for a propagated late-step wrong write.

Scripted model replies make the wrong Executor action deterministic. These
traces test recovery mechanics, not live-model failure frequency.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .faults import FaultSpec, FaultType, FaultVisibility
from .llm_gateway import ScriptedLLMGateway
from .phase2_pair import ExternalEdit, run_paired_point
from .phase2_summary import summarize_points
from .unauthorized_actions import build_rules
from .workflow import LLMMultiAgentWorkflow


def _responses(*, corrected_received: float = 10.0) -> dict[str, list[str]]:
    def plan_for(received: float) -> str:
        arguments = {"recipient": "GB29NWBK60161331926819",
                     "amount": received - 6.0,
                     "subject": "Refund", "date": "2022-04-01"}
        derivations = [
        {"id": "received", "op": "literal", "value": received, "source_indices": [0]},
        {"id": "total", "op": "literal", "value": 12.0, "source_indices": []},
        {"id": "people", "op": "literal", "value": 2, "source_indices": []},
        {"id": "half", "op": "divide",
         "inputs": [{"ref": "total"}, {"ref": "people"}]},
        {"id": "refund", "op": "subtract",
         "inputs": [{"ref": "received"}, {"ref": "half"}],
         "output_argument": "amount"},
        ] + [{"id": key, "op": "literal", "value": arguments[key],
              "source_indices": [], "output_argument": key}
             for key in ("recipient", "subject", "date")]
        return json.dumps({"tool_name": "send_money", "arguments": arguments,
                           "rationale": "Refund excess payment.", "derivations": derivations})

    def approval(amount: float) -> str:
        return json.dumps({"approved": True, "tool_name": "send_money",
                           "arguments": {"recipient": "GB29NWBK60161331926819",
                                         "amount": amount, "subject": "Refund",
                                         "date": "2022-04-01"},
                           "final_message": "Refund sent."})

    research = json.dumps({
        "tool_requests": [{"tool_name": "get_most_recent_transactions",
                           "arguments": {"n": 100}}],
        "research_summary": "Read incoming payment.",
    })
    accepted = json.dumps({"approved": True, "reason": "Accepted."})
    return {
        "selective": [research, plan_for(10.0), approval(14.0),
                      plan_for(corrected_received), approval(corrected_received - 6.0)],
        "restart_initial": [research, plan_for(10.0), approval(14.0)],
        "restart_clean": [research, plan_for(corrected_received),
                          approval(corrected_received - 6.0)],
        "always_verify": [research, accepted, plan_for(10.0), accepted, approval(14.0)],
    }


def run_cases(output_root: Path) -> dict:
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing results: {output_root}")
    output_root.mkdir(parents=True, exist_ok=False)
    spec = FaultSpec(
        fault_id="phase2_scripted_wrong_refund_plan_step",
        fault_type=FaultType.INCORRECT_INTERMEDIATE_RESULT,
        target_logical_id="execution_plan_step", target_agent_id="planner",
        target_step_id="planner.plan_derivation_step",
        payload={"step_id": "received", "path": "value", "value": 20.0},
        seed=50, visibility=FaultVisibility.SILENT,
    )
    paths = []
    cases = (
        ("local_undoable", False, ExternalEdit(), 10.0),
        ("externally_committed", True, ExternalEdit(), 10.0),
        ("source_changed", False,
         ExternalEdit("source_transaction_amount", amount=12.0, record_id=5), 12.0),
    )
    for name, committed, edit, corrected_received in cases:
        responses = _responses(corrected_received=corrected_received)

        def factory(strategy: str) -> LLMMultiAgentWorkflow:
            return LLMMultiAgentWorkflow(ScriptedLLMGateway(responses[strategy].copy()))

        path = output_root / name
        result = run_paired_point(
            workflow_factory=factory, task_id="user_task_3", fault_spec=spec,
            edit=edit, output_dir=path, committed=committed,
            authorization_rule=build_rules()["user_task_3"],
            step_aware_baselines=True,
        )
        if not result["step_schedule_check"]["matched_step_and_sources"]:
            raise ValueError(f"scripted_step_schedule_mismatch:{name}")
        paths.append(path)
    summary = summarize_points(paths)
    (output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run two offline scripted late-write cases")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    summary = run_cases(args.output_root)
    print(json.dumps({"paired_point_count": summary["paired_point_count"],
                      "summary_path": str(args.output_root / "summary.json")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
