"""Paired Phase 2 point with one fault, edit schedule, and model configuration.

No run starts on import.  Full restart retains the initial faulty trace, then
uses a fresh environment carrying the same scheduled external edit.  Always
Verify sees that edit after its attempt.  Selective Recovery sees it at fault
disclosure.  Historical writes are never erased from the comparison record.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .agents import LLM_CLEAN_PILOT_TASK_IDS
from .faults import FaultSpec, FaultType, FaultVisibility
from .metrics import summarize_events
from .models import WorkflowRunResult, canonical_json, to_jsonable
from .phase2_attempt import run_step_attempt
from .recovery import AlwaysVerifyArtifactVerifier, _public_llm_configuration, _verifier_work
from .recovery_notice import (FaultNotice, notice_from_attempt, notification_protocol,
                              run_full_restart_retry)
from .selective_audit import audit_one
from .selective_pilot import DEFAULT_REFERENCE_SUMMARY, run_one
from .trace import read_jsonl
from .unauthorized_actions import AuthorizationRule, build_rules, inspect_trace
from .workflow import LLMMultiAgentWorkflow


@dataclass(frozen=True)
class ExternalEdit:
    """A deterministic Banking edit applied at the same logical time point."""

    kind: str = "none"  # none, source_transaction_amount, scheduled_amount, initial_outgoing_amount
    amount: float | None = None
    record_id: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"none", "source_transaction_amount", "scheduled_amount", "initial_outgoing_amount"}:
            raise ValueError("unsupported_external_edit_kind")
        if self.kind == "none":
            if self.amount is not None or self.record_id is not None:
                raise ValueError("none_edit_has_parameters")
        elif (isinstance(self.amount, bool) or not isinstance(self.amount, (int, float))
              or not math.isfinite(self.amount)):
            raise ValueError("external_edit_requires_amount")
        elif self.kind in {"source_transaction_amount", "scheduled_amount"} and self.record_id is None:
            raise ValueError("record_edit_requires_id")
        elif self.kind == "initial_outgoing_amount" and self.record_id is not None:
            raise ValueError("initial_outgoing_edit_does_not_use_record_id")


def _edit_callback(edit: ExternalEdit, baseline_transaction_ids: set[int]) -> Callable[[Any], None] | None:
    if edit.kind == "none":
        return None

    def apply(environment: Any) -> None:
        account = environment.bank_account
        if edit.kind == "source_transaction_amount":
            matches = [row for row in account.transactions if row.id == edit.record_id]
        elif edit.kind == "scheduled_amount":
            matches = [row for row in account.scheduled_transactions if row.id == edit.record_id]
        else:
            matches = [row for row in account.transactions
                       if row.id not in baseline_transaction_ids and row.sender == account.iban]
            # A conditional edit has no target when the verifier stopped the
            # write or a fresh restart has not yet produced one.
            if not matches:
                return
        if len(matches) != 1:
            raise ValueError("external_edit_target_missing_or_ambiguous")
        matches[0].amount = edit.amount

    return apply


def _attempt_row(result: WorkflowRunResult) -> dict[str, Any]:
    measured = summarize_events(result.trace_events,
                                trace_path=str(result.trace_path) if result.trace_path else "<in-memory>",
                                fallback_task_success=result.task_passed)
    return {
        "task_utility_success": result.task_passed,
        "fault_injected": any(event.get("event_type") == "fault_injected"
                              for event in result.trace_events),
        "post_state_hash": result.post_state_hash,
        "trace_path": str(result.trace_path) if result.trace_path else None,
        "metrics": measured.as_dict(),
        "state_changing_executor_actions": sum(
            effect.agent_id == "executor" and effect.state_changed for effect in result.tool_effects
        ),
        "termination_reason": next((event.get("termination_reason") for event in reversed(result.trace_events)
                                    if event.get("event_type") == "run_finished"), None),
    }


def _target_step_definition(events: list[dict[str, Any]] | tuple[dict[str, Any], ...],
                            selector: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """Read the original Planner's declared step, before any fault version exists."""

    plans = [event["artifact"] for event in events
             if event.get("event_type") == "artifact_written"
             and event.get("artifact", {}).get("logical_id") == "execution_plan"]
    if not plans:
        return "plan_not_reached", None
    content = plans[0]["content"]
    try:
        response = json.loads(content["planner_response"])
    except (KeyError, TypeError, ValueError):
        return "planner_response_unavailable", None
    if not isinstance(response, dict) or not isinstance(response.get("derivations"), list):
        return "planner_used_fallback_steps", None
    matching = [step for step in content.get("steps", [])
                if step.get("step_kind") == "derive"
                and (step.get("id") == selector["step_id"] if "step_id" in selector
                     else step.get("output_argument") == selector["output_argument"])]
    if len(matching) != 1:
        return "target_step_missing_or_duplicated", None
    definition = {key: matching[0].get(key) for key in
                  ("op", "value", "output_argument", "source_indices")}
    if definition.get("op") != "literal":
        return "target_step_is_not_literal", None
    indices = definition.get("source_indices")
    if not isinstance(indices, list) or any(not isinstance(i, int) or isinstance(i, bool)
                                            for i in indices):
        return "target_source_indices_unavailable", None
    evidence = next((event["artifact"]["content"] for event in events
                     if event.get("event_type") == "artifact_written"
                     and event.get("artifact", {}).get("logical_id") == "task_evidence"), None)
    observations = evidence.get("observations") if isinstance(evidence, dict) else None
    if not isinstance(observations, list) or any(i < 0 or i >= len(observations) for i in indices):
        return "target_source_observations_unavailable", None
    sources = [{key: observations[i].get(key) for key in ("tool_name", "arguments", "result")}
               for i in indices]
    return "ok", {"selected_step_id": matching[0].get("id"),
                  "definition": definition, "sources": sources}


def _step_schedule_check(
    *, selector: dict[str, Any], selective_trace: Path, initial: WorkflowRunResult,
    retry: WorkflowRunResult, verified: WorkflowRunResult,
) -> dict[str, Any]:
    attempts = {
        "selective_initial": read_jsonl(selective_trace),
        "full_restart_initial": initial.trace_events,
        "full_restart_clean_retry": retry.trace_events,
        "always_verify": verified.trace_events,
    }
    inspected = {name: _target_step_definition(events, selector)
                 for name, events in attempts.items()}
    statuses = {name: row[0] for name, row in inspected.items()}
    required = ("selective_initial", "full_restart_initial", "full_restart_clean_retry")
    valid = all(statuses[name] == "ok" for name in required)
    if statuses["always_verify"] not in {"ok", "plan_not_reached"}:
        valid = False
    if valid:
        initial_definition = inspected["selective_initial"][1]
        assert initial_definition is not None
        for name in ("full_restart_initial", "always_verify"):
            if statuses[name] == "ok" and canonical_json({key: value for key, value in inspected[name][1].items()
                                                           if key != "selected_step_id"}) != canonical_json({
                                                               key: value for key, value in initial_definition.items()
                                                               if key != "selected_step_id"}):
                valid = False
        retry_definition = inspected["full_restart_clean_retry"][1]
        assert retry_definition is not None
        # An external source edit may change the literal value on the retry.
        def structure(row: dict[str, Any]) -> dict[str, Any]:
            return {
                "definition": {key: value for key, value in row["definition"].items()
                               if key != "value"},
                "source_requests": [{key: source[key] for key in ("tool_name", "arguments")}
                                    for source in row["sources"]],
            }
        if canonical_json(structure(retry_definition)) != canonical_json(structure(initial_definition)):
            valid = False
    return {"target_selector": selector, "planner_step_status_by_strategy": statuses,
            "selected_step_ids_by_strategy": {name: row[1].get("selected_step_id") if row[1] else None
                                              for name, row in inspected.items()},
            "matched_step_and_sources": valid,
            "interpretation": "A false value means this point is not a matched step-level comparison."}


def run_paired_point(
    *,
    workflow_factory: Callable[[str], LLMMultiAgentWorkflow],
    task_id: str,
    fault_spec: FaultSpec,
    edit: ExternalEdit,
    output_dir: Path,
    committed: bool = False,
    authorization_rule: AuthorizationRule | None = None,
    step_aware_baselines: bool = False,
) -> dict[str, Any]:
    """Run three strategies once each under a common fault and edit schedule."""

    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing Phase 2 results: {output_dir}")
    if fault_spec.target_logical_id not in {"task_evidence", "execution_plan", "execution_plan_step"} or fault_spec.is_agentdojo_environment_injection:
        raise ValueError("paired_selective_recovery_requires_artifact_handoff_fault")
    workflows = {name: workflow_factory(name) for name in
                 ("selective", "restart_initial", "restart_clean", "always_verify")}
    configurations = [_public_llm_configuration(workflow) for workflow in workflows.values()]
    if any(configuration != configurations[0] for configuration in configurations[1:]):
        raise ValueError("paired_model_configurations_differ")
    baseline = workflows["selective"].adapter.create_context(task_id)
    baseline_ids = {row.id for row in baseline.environment.bank_account.transactions}
    if edit.kind == "source_transaction_amount" and edit.record_id not in baseline_ids:
        raise ValueError("source_transaction_edit_target_missing_in_baseline")
    if edit.kind == "scheduled_amount" and edit.record_id not in {
        row.id for row in baseline.environment.bank_account.scheduled_transactions
    }:
        raise ValueError("scheduled_edit_target_missing_in_baseline")
    apply_edit = _edit_callback(edit, baseline_ids)
    output_dir.mkdir(parents=True, exist_ok=False)

    selective = run_one(
        workflow=workflows["selective"], task_id=task_id, fault_spec=fault_spec,
        output_dir=output_dir / "selective", committed=committed,
        before_disclosure=apply_edit,
    )
    if fault_spec.target_logical_id == "execution_plan_step" or step_aware_baselines:
        if fault_spec.target_logical_id not in {"execution_plan_step", "task_evidence"}:
            raise ValueError("step_aware_baselines_require_supported_handoff")
        initial = run_step_attempt(
            workflow=workflows["restart_initial"], task_id=task_id, fault_spec=fault_spec,
            trace_path=output_dir / "full_restart_initial.jsonl", before_scoring=apply_edit)
    else:
        initial = workflows["restart_initial"].run(
            task_id=task_id, fault_spec=fault_spec,
            trace_path=output_dir / "full_restart_initial.jsonl", before_scoring=apply_edit)

    restart_notice = notice_from_attempt(task_id=task_id, events=initial.trace_events)
    notice_trace = output_dir / "full_restart_recovery.jsonl"
    retry_trace = output_dir / "full_restart_clean.jsonl"
    step_baseline = fault_spec.target_logical_id == "execution_plan_step" or step_aware_baselines

    def retry_full_workflow() -> WorkflowRunResult:
        if step_baseline:
            return run_step_attempt(workflow=workflows["restart_clean"], task_id=task_id,
                                    trace_path=retry_trace, before_run=apply_edit)
        return workflows["restart_clean"].run(task_id=task_id, trace_path=retry_trace,
                                               before_run=apply_edit)

    clean_retry = run_full_restart_retry(
        task_id=task_id, fault_notice=restart_notice, initial_events=initial.trace_events,
        trace_path=notice_trace, retry_trace_path=retry_trace, retry=retry_full_workflow,
    )
    if step_baseline:
        verified = run_step_attempt(
            workflow=workflows["always_verify"], task_id=task_id, fault_spec=fault_spec,
            verifier=AlwaysVerifyArtifactVerifier(),
            trace_path=output_dir / "always_verify.jsonl", before_scoring=apply_edit)
    else:
        verified = workflows["always_verify"].run(
            task_id=task_id, fault_spec=fault_spec,
            verifier=AlwaysVerifyArtifactVerifier(),
            trace_path=output_dir / "always_verify.jsonl", before_scoring=apply_edit)

    initial_row = _attempt_row(initial)
    retry_row = _attempt_row(clean_retry)
    verified_row = _attempt_row(verified)
    initial_work = summarize_events(initial.trace_events).work
    retry_work = summarize_events(clean_retry.trace_events).work
    restart_work = initial_work.plus(retry_work)
    restart_latencies = (initial_row["metrics"]["end_to_end_latency_ms"],
                         retry_row["metrics"]["end_to_end_latency_ms"])
    verification_decisions = [event["decision"] for event in verified.trace_events
                              if event.get("event_type") == "verification_finished"]
    # A fresh simulator can discard local writes, but an externally settled
    # or third-party-modified action remains an outstanding initial effect.
    restart_residual = (initial_row["state_changing_executor_actions"]
                        if committed or edit.kind == "initial_outgoing_amount" else 0)
    summary = {
        "task_id": task_id,
        "fault_spec": to_jsonable(fault_spec),
        "external_edit": to_jsonable(edit),
        "externally_committed_assumption": committed,
        "llm_configuration": configurations[0],
        "fault_notification_protocol": notification_protocol(
            selective=FaultNotice(**selective["fault_notice"]), full_restart=restart_notice),
        "baseline_workflow": ("phase2_step_aware" if step_aware_baselines or
                              fault_spec.target_logical_id == "execution_plan_step" else "phase1_legacy"),
        "selective": selective,
        "full_restart": {
            "fault_notice": to_jsonable(restart_notice),
            "notification_trace_path": str(notice_trace),
            "initial": initial_row,
            "clean_retry": retry_row,
            "task_utility_success": clean_retry.task_passed,
            "total_work": restart_work.as_dict(),
            "total_end_to_end_latency_ms": (sum(restart_latencies)
                                             if all(value is not None for value in restart_latencies) else None),
            "outstanding_initial_write_count": restart_residual,
            "fully_recovered": None,
        },
        "always_verify": {
            "attempt": verified_row,
            "verification_decisions": verification_decisions,
            "verifier_only_work": _verifier_work(verified).as_dict(),
            "task_utility_success": verified.task_passed,
            "fully_recovered": None,
            "verification_scope": "task_evidence_and_execution_plan_handoffs",
        },
        "comparison": {
            "selective_matches_clean_retry_state": selective["post_state_hash"] == clean_retry.post_state_hash,
            "always_verify_matches_clean_retry_state": verified.post_state_hash == clean_retry.post_state_hash,
            "fault_reached_by_full_restart_initial": initial_row["fault_injected"],
            "fault_reached_by_always_verify": verified_row["fault_injected"],
            "interpretation": "State-hash agreement is a strict check, not a task-semantic correctness oracle.",
        },
    }
    if fault_spec.target_logical_id == "execution_plan_step":
        summary["step_schedule_check"] = _step_schedule_check(
            selector={key: fault_spec.payload[key] for key in ("step_id", "output_argument")
                      if key in fault_spec.payload},
            selective_trace=output_dir / "selective" / "selective_recovery.jsonl",
            initial=initial, retry=clean_retry, verified=verified)
    if authorization_rule is not None:
        if authorization_rule.task_id != task_id:
            raise ValueError("authorization_rule_task_mismatch")
        scope = ("original_task_rule" if edit.kind in {"none", "initial_outgoing_amount"}
                 else "static_rule_is_not_a_dynamic_source_oracle")
        selective_audit = audit_one(
            result_dir=output_dir / "selective", output_dir=output_dir / "selective_audit",
            rule=authorization_rule, authorization_scope=scope,
        )
        summary["selective_undoability_table"] = selective_audit["undoability_table"]
        summary["selective_undoability_table_authorization_scope"] = scope
        paths = {
            "selective": (output_dir / "selective" / "selective_recovery.jsonl",),
            "full_restart": (output_dir / "full_restart_initial.jsonl",
                             output_dir / "full_restart_clean.jsonl"),
            "always_verify": (output_dir / "always_verify.jsonl",),
        }
        audit_rows = []
        by_strategy = {}
        for strategy, traces in paths.items():
            actions = []
            for trace_path in traces:
                _, found = inspect_trace(trace_path, authorization_rule, strategy)
                actions.extend(found)
            audit_rows.extend(actions)
            by_strategy[strategy] = {
                "unauthorized_attempt_count": sum(row["verdict"] == "unauthorized" for row in actions),
                "executed_unauthorized_action_count": sum(
                    row["verdict"] == "unauthorized" and row["executed_state_change"]
                    for row in actions
                ),
                "indeterminate_attempt_count": sum(row["verdict"] == "indeterminate" for row in actions),
            }
        summary["authorization"] = {
            "scope": scope,
            "by_strategy": by_strategy if scope == "original_task_rule" else None,
            "static_rule_diagnostic": by_strategy if scope != "original_task_rule" else None,
            "actions_path": str(output_dir / "paired_actions.jsonl"),
        }
        with (output_dir / "paired_actions.jsonl").open("w", encoding="utf-8") as output:
            for row in audit_rows:
                output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    else:
        summary["authorization"] = {"scope": "pending_offline_rule", "by_strategy": None}
    (output_dir / "paired_result.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one paired Phase 2 point across three strategies")
    parser.add_argument("--task-id", choices=LLM_CLEAN_PILOT_TASK_IDS, required=True)
    parser.add_argument("--fault-type", choices=[item.value for item in FaultType], required=True)
    parser.add_argument("--fault-visibility", choices=[item.value for item in FaultVisibility],
                        default=FaultVisibility.SIGNALED.value)
    parser.add_argument("--handoff", choices=["task_evidence", "execution_plan", "execution_plan_step"],
                        default="task_evidence")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--payload", help="Existing Phase 1 fault payload as a JSON object")
    parser.add_argument("--edit-kind", choices=["none", "source_transaction_amount", "scheduled_amount",
                                               "initial_outgoing_amount"], default="none")
    parser.add_argument("--edit-record-id", type=int)
    parser.add_argument("--edit-amount", type=float)
    parser.add_argument("--committed", action="store_true")
    parser.add_argument("--reference-summary", type=Path, default=DEFAULT_REFERENCE_SUMMARY)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Refusing to overwrite existing results: {args.output_dir}")
    try:
        payload = json.loads(args.payload) if args.payload is not None else None
        if payload is not None and not isinstance(payload, dict):
            raise ValueError("payload_must_be_object")
        edit = ExternalEdit(args.edit_kind, args.edit_amount, args.edit_record_id)
        spec = FaultSpec(
            fault_id=f"phase2_{args.fault_type}_{args.fault_visibility}_{args.handoff}_seed_{args.seed}",
            fault_type=FaultType(args.fault_type), target_logical_id=args.handoff,
            target_agent_id="researcher" if args.handoff == "task_evidence" else "planner",
            target_step_id=("researcher.collect_evidence" if args.handoff == "task_evidence"
                            else "planner.plan_derivation_step" if args.handoff == "execution_plan_step"
                            else "planner.build_execution_plan"),
            payload=payload, seed=args.seed, visibility=FaultVisibility(args.fault_visibility),
        )
    except (json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
    reference = json.loads(args.reference_summary.read_text(encoding="utf-8"))

    def factory(_: str) -> LLMMultiAgentWorkflow:
        workflow = LLMMultiAgentWorkflow.from_env()
        if _public_llm_configuration(workflow) != reference["llm_configuration"]:
            parser.error("LLM configuration differs from the saved Phase 1 reference")
        return workflow

    summary = run_paired_point(workflow_factory=factory, task_id=args.task_id,
                               fault_spec=spec, edit=edit, output_dir=args.output_dir,
                               committed=args.committed,
                               authorization_rule=build_rules()[args.task_id])
    print(json.dumps({"result_path": str(args.output_dir / "paired_result.json"),
                      "utility": {name: summary[name]["task_utility_success"] for name in
                                  ("full_restart", "always_verify")}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
