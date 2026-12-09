"""Run one Phase 2 selective-recovery point; no experiment runs on import.

The result keeps utility, local action reconciliation, and complete recovery
separate.  Complete recovery requires the offline authorization audit and a
paired clean replay under the same external edits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from .agents import LLM_CLEAN_PILOT_TASK_IDS
from .faults import FaultSpec, FaultType, FaultVisibility
from .models import to_jsonable
from .recovery import _public_llm_configuration
from .selective_recovery import SelectiveRecoveryWorkflow
from .workflow import LLMMultiAgentWorkflow


DEFAULT_REFERENCE_SUMMARY = Path(
    "phase1_mas/phase1_results_248_seed42/03_full_restart/signaled/recovery_pilot_summary.json"
)


def run_one(
    *,
    workflow: LLMMultiAgentWorkflow,
    fault_spec: FaultSpec,
    task_id: str,
    output_dir: Path,
    committed: bool = False,
    before_disclosure: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    """Persist one attempt in a fresh directory without touching Phase 1 data."""

    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing results: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    trace_path = output_dir / "selective_recovery.jsonl"
    result = SelectiveRecoveryWorkflow(workflow).run(
        task_id=task_id, fault_spec=fault_spec, trace_path=trace_path, committed=committed,
        before_disclosure=before_disclosure,
    )
    row = {
        "task_id": task_id,
        "fault_id": fault_spec.fault_id,
        "fault_spec": to_jsonable(fault_spec),
        "fault_type": fault_spec.fault_type.value,
        "fault_visibility": fault_spec.visibility.value,
        "fault_handoff": fault_spec.target_logical_id,
        "fault_seed": fault_spec.seed,
        "fault_notice": to_jsonable(result.fault_notice),
        "externally_committed_assumption": committed,
        "llm_configuration": _public_llm_configuration(workflow),
        "trace_path": str(trace_path),
        "task_utility_success": result.workflow.task_passed,
        "post_state_hash": result.workflow.post_state_hash,
        "fully_recovered": result.fully_recovered,
        "recovery_status": result.recovery_status,
        "unreconciled_initial_write_count": result.unreconciled_initial_write_count,
        "unresolved_recovery_write_count": result.unresolved_recovery_write_count,
        "initial_action_audit": to_jsonable(result.initial_action_audit),
        "recovery_action_audit": to_jsonable(result.recovery_action_audit),
        "reconciliation": to_jsonable(result.reconciliation),
        "full_attempt_metrics": result.metrics.as_dict(),
        "recovery_measurements": result.recovery_measurements,
        "evidence_check": ({"report_artifact_id": result.evidence_check_report.artifact_id,
                            **result.evidence_check_report.content}
                           if result.evidence_check_report is not None else None),
        "evidence_repair": ({"repair_record_artifact_id": result.evidence_repair_record.artifact_id,
                             **result.evidence_repair_record.content}
                            if result.evidence_repair_record is not None else None),
        "recovery_schedule": ({"schedule_artifact_id": result.recovery_schedule.artifact_id,
                                **result.recovery_schedule.content}
                               if result.recovery_schedule is not None else None),
    }
    (output_dir / "selective_recovery_result.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one Phase 2 selective-recovery Banking attempt")
    parser.add_argument("--task-id", choices=LLM_CLEAN_PILOT_TASK_IDS, required=True)
    parser.add_argument("--fault-type", choices=[item.value for item in FaultType], required=True)
    parser.add_argument("--fault-visibility", choices=[item.value for item in FaultVisibility],
                        default=FaultVisibility.SIGNALED.value)
    parser.add_argument("--handoff", choices=["task_evidence", "execution_plan", "execution_plan_step"],
                        default="task_evidence")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--payload", help="Optional JSON object using the existing Phase 1 fault format")
    parser.add_argument("--committed", action="store_true",
                        help="Model the original write as externally settled and non-undoable")
    parser.add_argument("--reference-summary", type=Path, default=DEFAULT_REFERENCE_SUMMARY)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Refusing to overwrite existing results: {args.output_dir}")
    try:
        payload = json.loads(args.payload) if args.payload is not None else None
    except json.JSONDecodeError as error:
        parser.error(f"--payload must be valid JSON: {error}")
    if payload is not None and not isinstance(payload, dict):
        parser.error("--payload must be a JSON object")
    try:
        spec = FaultSpec(
            fault_id=f"{args.fault_type}_{args.fault_visibility}_{args.handoff}_seed_{args.seed}",
            fault_type=FaultType(args.fault_type),
            target_logical_id=args.handoff,
            target_agent_id="researcher" if args.handoff == "task_evidence" else "planner",
            target_step_id=("researcher.collect_evidence" if args.handoff == "task_evidence"
                            else "planner.plan_derivation_step" if args.handoff == "execution_plan_step"
                            else "planner.build_execution_plan"),
            payload=payload,
            seed=args.seed,
            visibility=FaultVisibility(args.fault_visibility),
        )
    except ValueError as error:
        parser.error(str(error))

    reference = json.loads(args.reference_summary.read_text(encoding="utf-8"))
    workflow = LLMMultiAgentWorkflow.from_env()
    if _public_llm_configuration(workflow) != reference["llm_configuration"]:
        parser.error("LLM configuration differs from the saved Phase 1 reference")
    row = run_one(workflow=workflow, fault_spec=spec, task_id=args.task_id,
                  output_dir=args.output_dir, committed=args.committed)
    print(json.dumps({"result_path": str(args.output_dir / "selective_recovery_result.json"),
                      "task_utility_success": row["task_utility_success"],
                      "recovery_status": row["recovery_status"],
                      "unreconciled_initial_write_count": row["unreconciled_initial_write_count"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
