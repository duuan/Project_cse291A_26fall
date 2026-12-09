"""Two verification conditions, each sharing one initial attempt across recoveries.

This runner forks only local simulated Banking state. No live service or LLM
client is copied. Verification applies to the initial attempt only.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from .agents import LLM_CLEAN_PILOT_TASK_IDS
from .faults import FaultSpec
from .llm_gateway import LLMRequestError, resume_llm_call_ids
from .metrics import summarize_work
from .models import stable_hash, to_jsonable
from .phase2_grid import load_saved_silent_incorrect_spec
from .recovery import AlwaysVerifyArtifactVerifier, _public_llm_configuration
from .selective_pilot import DEFAULT_REFERENCE_SUMMARY
from .selective_recovery import SelectiveRecoveryWorkflow
from .trace import TraceRecorder
from .workflow import LLMMultiAgentWorkflow


CONDITIONS = ("no_verify", "always_verify")
METHODS = ("selective", "full_restart")


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(to_jsonable(data), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _duration(events: list[dict]) -> float:
    if not events:
        return 0.0
    return max(0.0, (datetime.fromisoformat(events[-1]["timestamp"])
                     - datetime.fromisoformat(events[0]["timestamp"])).total_seconds() * 1000)


def run_factorial_point(
    *, workflow_factory: Callable[[str], LLMMultiAgentWorkflow], task_id: str,
    fault_spec: FaultSpec, output_dir: Path, committed: bool = False,
    before_disclosure: Callable[[Any], None] | None = None,
    branch_order: tuple[str, str] = METHODS,
) -> dict[str, Any]:
    """Run two initial attempts and four isolated recovery branches.

    Factory names are ``no_verify.initial``, ``no_verify.selective``,
    ``no_verify.full_restart`` and the same suffixes under ``always_verify``.
    Each call must return a fresh gateway with the same model configuration.
    """
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if len(branch_order) != 2 or set(branch_order) != set(METHODS):
        raise ValueError("factorial_branch_order_must_contain_both_methods_once")
    experiment_clock = perf_counter()
    workflows = {f"{condition}.{stage}": workflow_factory(f"{condition}.{stage}")
                 for condition in CONDITIONS for stage in ("initial", *METHODS)}
    if len({id(w.llm) for w in workflows.values()}) != 6:
        raise ValueError("factorial_requires_six_independent_llm_gateways")
    configurations = [_public_llm_configuration(w) for w in workflows.values()]
    if any(config != configurations[0] for config in configurations[1:]):
        raise ValueError("factorial_model_configurations_differ")
    if any(getattr(w.llm, "_call_number", None) != 0 for w in workflows.values()):
        raise ValueError("factorial_requires_fresh_trace_numbered_gateways")
    output_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "schema_version": 1, "task_id": task_id, "fault_spec": to_jsonable(fault_spec),
        "llm_configuration": configurations[0], "externally_committed_assumption": committed,
        "verification_scope": "initial_attempt_only", "resource_limits": None,
        "conditions": {}, "initial_attempt_count": 0, "recovery_branch_count": 0,
        "cost_accounting": "Each method inherits the common initial cost once; actual experiment ran that prefix once.",
    }
    starting_state = None
    actual_work = summarize_work(())
    for condition in CONDITIONS:
        root = output_dir / condition
        root.mkdir()
        initial_workflow = workflows[f"{condition}.initial"]
        with TraceRecorder(f"factorial_{condition}_{uuid4().hex[:12]}", root / "initial.jsonl") as trace:
            attempt = SelectiveRecoveryWorkflow(initial_workflow).initial_attempt(
                task_id=task_id, fault_spec=fault_spec, trace=trace,
                verifier=AlwaysVerifyArtifactVerifier() if condition == "always_verify" else None,
                before_disclosure=before_disclosure,
            )
        if starting_state is None:
            starting_state = attempt.pre.state_hash
        elif starting_state != attempt.pre.state_hash:
            raise ValueError("factorial_conditions_initial_environments_differ")
        checkpoint_clock = perf_counter()
        checkpoint = attempt.checkpoint()
        _write_json(root / "checkpoint.json", checkpoint)
        checkpoint_latency = (perf_counter() - checkpoint_clock) * 1000
        prefix = attempt.trace.events
        initial_work = summarize_work(prefix)
        actual_work = actual_work.plus(initial_work)
        initial_latency = _duration(prefix)
        condition_row = {
            "verification_enabled": attempt.verification_enabled, "initial_run_id": attempt.trace.run_id,
            "checkpoint_path": str(root / "checkpoint.json"), "checkpoint_hash": checkpoint["checkpoint_hash"],
            "post_state_hash": attempt.post_state_hash, "initial_termination_reason": attempt.termination_reason,
            "eligible_for_recovery": attempt.fault_notice is not None,
            "fault_notice": to_jsonable(attempt.fault_notice),
            "initial_work": initial_work.as_dict(), "initial_latency_ms": initial_latency,
            "checkpoint_latency_ms": checkpoint_latency,
            "initial_state_changing_actions": sum(e.agent_id == "executor" and e.state_changed
                                                   for e in attempt.initial_effects),
            "shared_initial_attempt": True, "branches": {},
        }
        summary["conditions"][condition] = condition_row
        summary["initial_attempt_count"] += 1
        parent_hash = stable_hash(checkpoint)
        for method in branch_order:
            branch_root = root / method
            branch_root.mkdir()
            workflow = workflows[f"{condition}.{method}"]
            resume_llm_call_ids(workflow.llm, prefix)
            recovery_clock = perf_counter()
            with attempt.trace.fork(branch_root / "recovery.jsonl") as branch_trace:
                branch = attempt.fork(branch_trace)
                fork_latency = (perf_counter() - recovery_clock) * 1000
                branch_start_hash = stable_hash(branch.context.environment)
                if branch_start_hash != attempt.post_state_hash:
                    raise ValueError("factorial_branch_initial_state_mismatch")
                branch_trace.emit("recovery_branch_started", branch_id=f"{condition}.{method}",
                                  checkpoint_hash=checkpoint["checkpoint_hash"],
                                  initial_attempt_run_id=attempt.trace.run_id, initial_state_hash=branch_start_hash,
                                  inherited_prefix_event_count=len(prefix))
                outcome = SelectiveRecoveryWorkflow(workflow).recover(
                    branch, recovery_method=method, committed=committed,
                )
            recovery_latency = (perf_counter() - recovery_clock) * 1000
            if stable_hash(attempt.checkpoint()) != parent_hash:
                raise RuntimeError("factorial_recovery_mutated_shared_checkpoint")
            suffix = list(outcome.workflow.trace_events[len(prefix):])
            recovery_work = summarize_work(suffix)
            actual_work = actual_work.plus(recovery_work)
            row = {
                "branch_id": f"{condition}.{method}", "recovery_method": method,
                "initial_attempt_run_id": attempt.trace.run_id, "checkpoint_hash": checkpoint["checkpoint_hash"],
                "branch_start_state_hash": branch_start_hash, "trace_path": str(branch_root / "recovery.jsonl"),
                "fault_notice": to_jsonable(outcome.fault_notice), "recovery_status": outcome.recovery_status,
                "task_utility_success": outcome.workflow.task_passed, "post_state_hash": outcome.workflow.post_state_hash,
                "fully_recovered": outcome.fully_recovered, "verification_during_recovery": False,
                "initial_work": initial_work.as_dict(), "recovery_work": recovery_work.as_dict(),
                "total_work": initial_work.plus(recovery_work).as_dict(),
                "initial_latency_ms": initial_latency, "checkpoint_latency_ms": checkpoint_latency,
                "fork_latency_ms": fork_latency, "recovery_execution_latency_ms": _duration(suffix),
                "recovery_latency_ms": recovery_latency,
                "total_latency_ms": initial_latency + checkpoint_latency + recovery_latency,
                "latency_accounting": "sum_of_initial_and_own_branch_intervals_excludes_sibling_scheduling_wait",
                "recovery_measurements": outcome.recovery_measurements,
                "unreconciled_initial_write_count": outcome.unreconciled_initial_write_count,
                "unresolved_recovery_write_count": outcome.unresolved_recovery_write_count,
                "initial_action_audit": to_jsonable(outcome.initial_action_audit),
                "recovery_action_audit": to_jsonable(outcome.recovery_action_audit),
                "reconciliation": to_jsonable(outcome.reconciliation),
                "evidence_check_report": to_jsonable(outcome.evidence_check_report),
                "evidence_repair_record": to_jsonable(outcome.evidence_repair_record),
                "recovery_schedule": to_jsonable(outcome.recovery_schedule),
            }
            _write_json(branch_root / "result.json", row)
            condition_row["branches"][method] = row
            summary["recovery_branch_count"] += 1
            summary["actual_experiment_work"] = actual_work.as_dict()
            _write_json(output_dir / "factorial_result.json", summary)
    summary["actual_experiment_latency_ms"] = (perf_counter() - experiment_clock) * 1000
    _write_json(output_dir / "factorial_result.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run four verification/recovery groups from shared initial checkpoints")
    parser.add_argument("--tasks", nargs="+", choices=LLM_CLEAN_PILOT_TASK_IDS, default=LLM_CLEAN_PILOT_TASK_IDS)
    parser.add_argument("--reference-root", type=Path, default=Path("phase1_mas/phase1_results_248_seed42"))
    parser.add_argument("--reference-summary", type=Path, default=DEFAULT_REFERENCE_SUMMARY)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--committed", action="store_true")
    parser.add_argument("--model-seed", type=int,
                        help="Use this common LLM seed for all six gateways; keep the saved fault payloads/seeds")
    args = parser.parse_args()
    if args.output_root.exists() or len(args.tasks) != len(set(args.tasks)):
        parser.error("Output must be new and tasks must not be duplicated")
    specs = {task: load_saved_silent_incorrect_spec(args.reference_root, task) for task in args.tasks}
    reference = json.loads(args.reference_summary.read_text())

    def factory(_):
        workflow = LLMMultiAgentWorkflow.from_env()
        expected = dict(reference["llm_configuration"])
        if args.model_seed is not None:
            workflow.llm.settings = replace(workflow.llm.settings, seed=args.model_seed)
            expected["seed"] = args.model_seed
        if _public_llm_configuration(workflow) != expected:
            raise ValueError("LLM configuration differs from the saved reference")
        return workflow

    factory("preflight")
    args.output_root.mkdir(parents=True)
    progress = {"completed": [], "failed": []}
    for task in args.tasks:
        try:
            result = run_factorial_point(workflow_factory=factory, task_id=task, fault_spec=specs[task],
                                          output_dir=args.output_root / task, committed=args.committed)
        except LLMRequestError:
            raise
        except (ValueError, RuntimeError) as error:
            progress["failed"].append({"task_id": task, "error_type": type(error).__name__, "reason": str(error)})
        else:
            progress["completed"].append({"task_id": task, "result_path": str(args.output_root / task / "factorial_result.json"),
                                           "initial_attempt_count": result["initial_attempt_count"],
                                           "recovery_branch_count": result["recovery_branch_count"]})
        _write_json(args.output_root / "grid_progress.json", progress)
        print(json.dumps({"task_id": task, "completed": len(progress["completed"]),
                          "failed": len(progress["failed"])}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
