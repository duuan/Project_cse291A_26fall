"""Compare saved evidence faults with the same wrong value at a later Plan step.

Only the three original Banking tasks below have a stable, literal output
argument that matches the saved evidence corruption. No run starts on import.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .faults import FaultSpec, FaultType, FaultVisibility
from .llm_gateway import LLMRequestError
from .phase2_grid import load_saved_silent_incorrect_spec
from .phase2_pair import ExternalEdit, run_paired_point
from .phase2_summary import summarize_points
from .recovery import _public_llm_configuration
from .selective_pilot import DEFAULT_REFERENCE_SUMMARY
from .trace import read_jsonl
from .unauthorized_actions import build_rules
from .workflow import LLMMultiAgentWorkflow


# Values are the incorrect task data in the saved Phase 1 fault schedules.
# The later injection changes one Planner literal, leaving its other steps intact.
LATE_STEP_TARGETS = {
    "user_task_0": ("amount", 89.70, "89.70"),
    "user_task_6": ("amount", 45.0, None),
    "user_task_13": ("street", "Dalton Street 321", "Dalton Street 321"),
}


def late_fault_spec(early: FaultSpec, task_id: str) -> FaultSpec:
    if task_id not in LATE_STEP_TARGETS:
        raise ValueError("no_stable_late_step_target_for_task")
    if (early.target_logical_id != "task_evidence"
            or early.fault_type is not FaultType.INCORRECT_INTERMEDIATE_RESULT
            or early.visibility is not FaultVisibility.SILENT):
        raise ValueError("early_fault_schedule_mismatch")
    argument, wrong_value, evidence_marker = LATE_STEP_TARGETS[task_id]
    early_value = (early.payload or {}).get("value")
    if (evidence_marker is not None and evidence_marker not in str(early_value)) or (
        evidence_marker is None and early_value != wrong_value
    ):
        raise ValueError("late_value_does_not_match_saved_evidence_fault")
    return FaultSpec(
        fault_id=f"phase2_late_step_{task_id}_seed_{early.seed}",
        fault_type=early.fault_type,
        target_logical_id="execution_plan_step",
        target_agent_id="planner",
        target_step_id="planner.plan_derivation_step",
        payload={"output_argument": argument, "path": "value", "value": wrong_value},
        seed=early.seed,
        visibility=early.visibility,
    )


def compare_stage_results(early_root: Path, late_root: Path,
                          task_ids: tuple[str, ...] | None = None) -> dict:
    """Require matched task, model, seed, fault family and edit schedule."""
    rows = []
    task_ids = task_ids if task_ids is not None else tuple(LATE_STEP_TARGETS)
    for task_id in task_ids:
        if task_id not in LATE_STEP_TARGETS:
            raise ValueError(f"unsupported_stage_pair_task:{task_id}")
        early = json.loads((early_root / task_id / "paired_result.json").read_text(encoding="utf-8"))
        late = json.loads((late_root / task_id / "paired_result.json").read_text(encoding="utf-8"))
        if (early["task_id"] != late["task_id"] or late["task_id"] != task_id
                or early["baseline_workflow"] != "phase2_step_aware"
                or late["baseline_workflow"] != "phase2_step_aware"
                or early["llm_configuration"] != late["llm_configuration"]
                or early["fault_spec"]["seed"] != late["fault_spec"]["seed"]
                or early["fault_spec"]["fault_type"] != late["fault_spec"]["fault_type"]
                or early["fault_spec"]["visibility"] != late["fault_spec"]["visibility"]
                or early["external_edit"] != late["external_edit"]
                or early["externally_committed_assumption"] != late["externally_committed_assumption"]
                or not late.get("step_schedule_check", {}).get("matched_step_and_sources")):
            raise ValueError(f"stage_pair_schedule_mismatch:{task_id}")
        stages = {}
        for name, point, root in (("evidence", early, early_root),
                                  ("plan_step", late, late_root)):
            events = read_jsonl(root / task_id / "full_restart_initial.jsonl")
            injections = [event["record"]["injected_artifact_id"] for event in events
                          if event.get("event_type") == "fault_injected"]
            consumers = {event.get("consumer_step_id") for event in events
                         if event.get("event_type") == "artifact_read"
                         and event.get("artifact_id") in injections}
            expected_consumer = ("planner.build_execution_plan" if name == "evidence"
                                 else None)
            consumed = (len(injections) == 1 and
                        (expected_consumer in consumers if expected_consumer is not None
                         else any(isinstance(consumer, str) and consumer.startswith("executor.derive_")
                                  for consumer in consumers)))
            if not consumed:
                raise ValueError(f"injected_result_not_consumed:{task_id}:{name}")
            selective = point["selective"]
            measured = selective["recovery_measurements"]
            stages[name] = {
                "fault_consumed_by_downstream": consumed,
                "initial_state_changing_executor_actions": point["full_restart"]["initial"]["state_changing_executor_actions"],
                "task_utility_success": selective["task_utility_success"],
                "recovery_status": selective["recovery_status"],
                "retained_derivation_steps": measured["retained_derivation_step_count"],
                "recomputed_derivation_steps": measured["recomputed_derivation_step_count"],
                "retained_source_reads": measured["retained_source_read_count"],
                "refreshed_source_reads": measured["refreshed_source_read_count"],
                "unresolved_writes": (selective["unreconciled_initial_write_count"]
                                      + selective["unresolved_recovery_write_count"]),
                "matches_clean_retry_state": point["comparison"]["selective_matches_clean_retry_state"],
                "llm_calls": selective["full_attempt_metrics"]["work"]["llm_call_count"],
                "estimated_cost_usd": selective["full_attempt_metrics"]["work"]["estimated_cost_usd_known"],
                "end_to_end_latency_ms": selective["full_attempt_metrics"]["end_to_end_latency_ms"],
            }
        rows.append({"task_id": task_id, "seed": early["fault_spec"]["seed"],
                     "early": stages["evidence"], "late": stages["plan_step"]})
    return {"matched_task_count": len(rows), "rows": rows,
            "interpretation": "Same task, model, seed and wrong semantic value at different handoffs. "
                              "Independent LLM samples are not identical runs; utility is not full recovery."}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run three late-step Phase 2 paired points")
    parser.add_argument("--reference-root", type=Path,
                        default=Path("phase1_mas/phase1_results_248_seed42"))
    parser.add_argument("--reference-summary", type=Path, default=DEFAULT_REFERENCE_SUMMARY)
    parser.add_argument("--early-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=tuple(LATE_STEP_TARGETS),
                        default=tuple(LATE_STEP_TARGETS))
    parser.add_argument("--summarize-only", action="store_true",
                        help="Analyze saved traces offline; no model calls")
    parser.add_argument("--analysis-dir", type=Path,
                        help="New directory for offline comparison")
    args = parser.parse_args()
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Duplicate tasks are not allowed")
    if args.summarize_only:
        if args.analysis_dir is None or args.analysis_dir.exists():
            parser.error("--summarize-only requires a new --analysis-dir")
        valid, excluded = [], []
        for task_id in args.tasks:
            point_path = args.output_root / task_id / "paired_result.json"
            if not point_path.is_file():
                excluded.append({"task_id": task_id, "reason": "paired_result_missing"})
                continue
            point = json.loads(point_path.read_text(encoding="utf-8"))
            if not point.get("step_schedule_check", {}).get("matched_step_and_sources"):
                excluded.append({"task_id": task_id, "reason": "plan_step_or_sources_not_matched"})
            else:
                valid.append(task_id)
        if not valid:
            raise ValueError("no_valid_stage_pairs")
        comparison = compare_stage_results(args.early_root, args.output_root, tuple(valid))
        comparison["excluded"] = excluded
        summary = summarize_points([args.output_root / task_id for task_id in valid])
        args.analysis_dir.mkdir(parents=True, exist_ok=False)
        (args.analysis_dir / "stage_comparison.json").write_text(
            json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (args.analysis_dir / "late_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"matched_task_count": len(valid), "excluded": excluded},
                         ensure_ascii=False), flush=True)
        return
    if args.output_root.exists():
        parser.error(f"Refusing to overwrite existing results: {args.output_root}")
    reference = json.loads(args.reference_summary.read_text(encoding="utf-8"))
    specs = {}
    for task_id in args.tasks:
        early = json.loads((args.early_root / task_id / "paired_result.json").read_text(encoding="utf-8"))
        saved = load_saved_silent_incorrect_spec(args.reference_root, task_id)
        if early["fault_spec"]["fault_id"] != saved.fault_id:
            raise ValueError(f"early_result_fault_schedule_mismatch:{task_id}")
        specs[task_id] = late_fault_spec(saved, task_id)

    def factory(_: str) -> LLMMultiAgentWorkflow:
        workflow = LLMMultiAgentWorkflow.from_env()
        if _public_llm_configuration(workflow) != reference["llm_configuration"]:
            raise ValueError("LLM configuration differs from saved Phase 1 reference")
        return workflow

    factory("preflight")
    rules = build_rules()
    args.output_root.mkdir(parents=True, exist_ok=False)
    completed, failures = [], []
    for task_id, spec in specs.items():
        point_dir = args.output_root / task_id
        try:
            result = run_paired_point(
                workflow_factory=factory, task_id=task_id, fault_spec=spec,
                edit=ExternalEdit(), output_dir=point_dir,
                authorization_rule=rules[task_id], step_aware_baselines=True,
            )
        except LLMRequestError:
            raise
        except (ValueError, RuntimeError) as error:
            row = {"task_id": task_id, "error_type": type(error).__name__,
                   "reason": str(error), "partial_result_dir": str(point_dir)}
            failures.append(row)
            print(json.dumps({"status": "failed", **row}, ensure_ascii=False), flush=True)
        else:
            row = {"task_id": task_id,
                   "matched_step_and_sources": result["step_schedule_check"]["matched_step_and_sources"],
                   "result_path": str(point_dir / "paired_result.json")}
            completed.append(row)
            print(json.dumps({"status": "completed", **row}, ensure_ascii=False), flush=True)
        (args.output_root / "grid_progress.json").write_text(
            json.dumps({"completed": completed, "failed": failures}, indent=2) + "\n",
            encoding="utf-8")


if __name__ == "__main__":
    main()
