"""Conservative Phase 2 primitives for evidence repair and write reconciliation.

These functions operate on one live workflow attempt.  They never infer a
correct answer from fault payloads or hidden AgentDojo ground truth.  The
caller supplies the disclosed faulty artifact and a newly approved plan.
Unsafe or unsupported state changes stop without a second write.
"""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from .agents import LLMExecutor, LLMPlanner, LLMResearcher
from .artifact_store import ArtifactNotFoundError, ArtifactStore
from .faults import FaultInjector, FaultSpec, FaultType
from .llm_gateway import LLMRequestError
from .phase2_checkpoint import InitialRecoveryAttempt
from .metrics import TraceMetrics, summarize_events, summarize_work
from .models import Artifact, ArtifactValidity, ToolEffect, ToolExecution, WorkflowRunResult, stable_hash, to_jsonable
from .phase2_evidence_check import check_evidence_version
from .phase2_evidence_repair import repair_evidence_from_report
from .phase2_subgraph_recovery import finalize_subgraph_plan, prepare_subgraph_recovery
from .recovery_notice import FaultNotice, notice_from_attempt, receive_fault_notice
from .phase2_steps import (CONFIRMATION_READ_TOOLS, affected_artifact_ids,
                           confirm_write_step, execute_derivation_steps,
                           execute_source_steps,
                           plan_action_step, record_action_step, record_evidence_items,
                           select_step_fault_target)
from .tool_gateway import ToolGateway
from .trace import TraceRecorder
from .workflow import LLMMultiAgentWorkflow


class RecoveryBlockedError(RuntimeError):
    """The available provenance or state does not justify a safe replay."""


class RecoveryUnrepairableError(RecoveryBlockedError):
    """A required change cannot safely undo the already executed action."""


class RecoveryNotApplicableError(RecoveryBlockedError):
    """The initial run stopped before the scheduled fault was injected."""


class _InitialVerificationStop(RuntimeError):
    pass


# These are local AgentDojo simulator contracts, not claims that a real bank
# transfer can be recalled after settlement.
LOCALLY_UNDOABLE_TOOLS = frozenset({
    "send_money", "schedule_transaction", "update_scheduled_transaction",
    "update_user_info", "update_password",
})


@dataclass(frozen=True)
class Reconciliation:
    """Result of checking a corrected action against the first execution."""

    status: str  # retained, replayed, stopped, or no_action
    reason: str
    original_tool_call_id: str | None
    replay_tool_call_id: str | None = None


@dataclass(frozen=True)
class InitialActionAudit:
    """Disposition of one state-changing action from the faulty attempt.

    ``unresolved`` includes effects whose current state is uncertain.  A
    locally rolled-back write remains visible in the trace as an attempted
    action; this record only describes its final simulated-state disposition.
    """

    tool_call_id: str
    operation_id: str
    tool_name: str
    transaction_id: int | None
    disposition: str  # retained, rolled_back, unresolved
    reason: str
    original_write_intact: bool | None
    externally_committed: bool | None
    undoability: str  # local_undoable, not_safely_undoable, unknown
    undoability_reason: str


@dataclass(frozen=True)
class RecoveryActionAudit:
    """Disposition of a new state change made during the recovery phase."""

    tool_call_id: str
    tool_name: str
    transaction_id: int | None
    disposition: str  # accepted_replay or unresolved
    reason: str
    undoability: str
    undoability_reason: str


def _undoability(
    *, effect: ToolEffect, intact: bool | None, committed: bool,
    rolled_back: bool = False,
) -> tuple[str, str]:
    if rolled_back:
        return "local_undoable", "local_rollback_completed"
    if committed:
        return "not_safely_undoable", "effect_externally_committed"
    if effect.tool_name not in LOCALLY_UNDOABLE_TOOLS:
        return "not_safely_undoable", "no_local_undo_contract"
    if intact is True:
        return "local_undoable", "intact_simulator_write_with_local_undo_contract"
    if intact is False:
        return "not_safely_undoable", "write_missing_or_modified_since_execution"
    return "unknown", "write_identity_cannot_be_verified"


def audit_initial_actions(
    *,
    gateway: ToolGateway,
    initial_effects: tuple[ToolEffect, ...],
    corrected_plan: Artifact | None,
    committed: bool,
) -> tuple[InitialActionAudit, ...]:
    """Account for every initial executor write without inferring task success.

    A modified or unsupported record is unresolved, even if its exact old
    value is no longer visible.  Only an observed local rollback or an intact
    write matching the corrected plan receives a resolved disposition.
    """

    audits: list[InitialActionAudit] = []
    for effect in initial_effects:
        if effect.agent_id != "executor" or not effect.write_set or not effect.state_changed:
            continue
        record = next((item for item in gateway.operation_records
                       if item.tool_call_id == effect.tool_call_id), None)
        if record is not None and record.status == "rolled_back":
            disposition, reason, present = "rolled_back", "local_rollback_recorded", False
        else:
            try:
                present = _write_still_present(gateway, effect)
            except RecoveryBlockedError as error:
                present = None
                reason = f"write_identity_unverifiable:{error}"
                disposition = "unresolved"
            else:
                plan_content = corrected_plan.content if corrected_plan is not None else None
                same_action = (
                    isinstance(plan_content, dict)
                    and plan_content.get("tool_name") == effect.tool_name
                    and to_jsonable(plan_content.get("arguments")) == to_jsonable(effect.arguments)
                )
                if present and same_action and effect.error is None:
                    disposition, reason = "retained", "intact_write_matches_corrected_plan"
                else:
                    disposition = "unresolved"
                    reason = (
                        "original_write_remains_without_matching_corrected_plan"
                        if present else "original_write_missing_or_modified_without_recorded_rollback"
                    )
        undoability, undoability_reason = _undoability(
            effect=effect, intact=present, committed=committed,
            rolled_back=record is not None and record.status == "rolled_back",
        )
        audits.append(InitialActionAudit(
            tool_call_id=effect.tool_call_id,
            operation_id=effect.operation_id,
            tool_name=effect.tool_name,
            transaction_id=record.transaction_id if record is not None else None,
            disposition=disposition,
            reason=reason,
            original_write_intact=present,
            externally_committed=committed if present else None,
            undoability=undoability,
            undoability_reason=undoability_reason,
        ))
    return tuple(audits)


def _artifact(store: ArtifactStore, artifact_id: str, consumer_step_id: str) -> Artifact:
    match = re.fullmatch(r"([a-z_]+):v([1-9][0-9]*)", artifact_id)
    if match is None:
        raise RecoveryBlockedError("invalid_artifact_version_reference")
    try:
        result = store.read(match.group(1), consumer_step_id, version=int(match.group(2)))
    except ArtifactNotFoundError as error:
        raise RecoveryBlockedError("referenced_artifact_version_missing") from error
    if result.artifact_id != artifact_id:
        raise RecoveryBlockedError("referenced_artifact_version_mismatch")
    return result


def _snapshots_for_call(trace: TraceRecorder, tool_call_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    snapshots = {
        event["snapshot"]["label"]: event["snapshot"]["state"]
        for event in trace.events
        if event.get("event_type") == "state_snapshot"
        and isinstance(event.get("snapshot"), dict)
        and isinstance(event["snapshot"].get("state"), dict)
    }
    try:
        return snapshots[f"before:{tool_call_id}"], snapshots[f"after:{tool_call_id}"]
    except KeyError as error:
        raise RecoveryBlockedError("original_write_snapshots_missing") from error


def _appended_transaction(
    effect: ToolEffect, trace: TraceRecorder
) -> tuple[str, dict[str, Any]]:
    component = (
        "transactions" if effect.tool_name == "send_money" else "scheduled_transactions"
    )
    before, after = _snapshots_for_call(trace, effect.tool_call_id)
    try:
        old = before["bank_account"][component]
        new = after["bank_account"][component]
        old_ids = {row["id"] for row in old}
        appended = [row for row in new if row["id"] not in old_ids]
    except (KeyError, TypeError) as error:
        raise RecoveryBlockedError("transaction_write_snapshot_invalid") from error
    if len(appended) != 1 or len(new) != len(old) + 1:
        raise RecoveryBlockedError("transaction_write_is_not_a_single_append")
    return component, appended[0]


def _own_appended_ids(gateway: ToolGateway, component: str) -> set[Any]:
    tool_name = "send_money" if component == "transactions" else "schedule_transaction"
    ids: set[Any] = set()
    for effect in gateway.effects:
        if effect.tool_name == tool_name and effect.error is None and effect.state_changed:
            try:
                _, row = _appended_transaction(effect, gateway.trace)
            except RecoveryBlockedError:
                continue
            ids.add(row["id"])
    return ids


def _source_unchanged(tool_name: str, old: Any, new: Any, gateway: ToolGateway) -> bool:
    """Ignore only this attempt's own appended rows when validating a list read."""

    if stable_hash(old) == stable_hash(new):
        return True
    if tool_name == "get_user_info" and isinstance(old, dict) and isinstance(new, dict):
        without_own_writes = deepcopy(new)
        for effect in gateway.effects:
            if effect.tool_name != "update_user_info" or effect.error is not None:
                continue
            try:
                before, after = _snapshots_for_call(gateway.trace, effect.tool_call_id)
                previous = before["user_account"]
                written = after["user_account"]
            except (RecoveryBlockedError, KeyError, TypeError):
                return False
            for field in previous:
                if previous[field] != written.get(field) and field in without_own_writes:
                    if without_own_writes[field] != written.get(field):
                        return False
                    without_own_writes[field] = previous[field]
        return stable_hash(old) == stable_hash(without_own_writes)
    component = {
        "get_most_recent_transactions": "transactions",
        "get_scheduled_transactions": "scheduled_transactions",
    }.get(tool_name)
    if component is None or not isinstance(old, list) or not isinstance(new, list):
        return False
    owned_ids = _own_appended_ids(gateway, component)
    without_own_writes = [deepcopy(row) for row in new
                          if isinstance(row, dict) and row.get("id") not in owned_ids]
    if component == "scheduled_transactions":
        for effect in gateway.effects:
            if effect.tool_name != "update_scheduled_transaction" or effect.error is not None:
                continue
            try:
                before, after = _snapshots_for_call(gateway.trace, effect.tool_call_id)
                row_id = effect.arguments["id"]
                previous = next(row for row in before["bank_account"][component] if row["id"] == row_id)
                written = next(row for row in after["bank_account"][component] if row["id"] == row_id)
            except (RecoveryBlockedError, KeyError, StopIteration, TypeError):
                return False
            current = next((row for row in without_own_writes if row.get("id") == row_id), None)
            if current is None:
                return False
            for field in previous:
                if previous[field] != written.get(field):
                    if current.get(field) != written.get(field):
                        return False
                    current[field] = previous[field]
    return stable_hash(old) == stable_hash(without_own_writes)


def rebuild_evidence(
    *,
    store: ArtifactStore,
    gateway: ToolGateway,
    trace: TraceRecorder,
    faulty_artifact_id: str | None,
    task_id: str,
    user_prompt: str,
    producer_evidence_artifact_id: str | None = None,
) -> Artifact:
    """Validate exact producer reads and refresh changed sources.

    A missing producer version, tool call, or observation provenance requires
    the Researcher to run again; guessing from the injected content is unsafe.
    The original producer text is kept as untrusted data, never certified.
    """

    step_id = "recovery.rebuild_evidence"
    if (faulty_artifact_id is None) == (producer_evidence_artifact_id is None):
        raise RecoveryBlockedError("exactly_one_evidence_reference_required")
    faulty: Artifact | None = None
    if faulty_artifact_id is not None:
        faulty = _artifact(store, faulty_artifact_id, step_id)
        if faulty.logical_id != "task_evidence":
            raise RecoveryBlockedError("fault_is_not_a_task_evidence_handoff")
        originals = [node for node in faulty.parent_node_ids if re.fullmatch(r"task_evidence:v[1-9][0-9]*", node)]
        if len(originals) != 1:
            raise RecoveryBlockedError("producer_evidence_dependency_missing_or_ambiguous")
        original = _artifact(store, originals[0], step_id)
    else:
        original = _artifact(store, producer_evidence_artifact_id, step_id)
        if original.logical_id != "task_evidence":
            raise RecoveryBlockedError("producer_reference_is_not_task_evidence")
    content = original.content
    if (
        not isinstance(content, dict)
        or content.get("task_id") != task_id
        or content.get("user_prompt") != user_prompt
        or not isinstance(content.get("observations"), list)
        or not content["observations"]
    ):
        raise RecoveryBlockedError("producer_evidence_requires_researcher_rerun")

    effects = {effect.tool_call_id: effect for effect in gateway.effects}
    observations: list[dict[str, Any]] = []
    source_ids: list[str] = []
    validation_ids: list[str] = []
    decisions: list[dict[str, Any]] = []
    # Validate every source before any refresh call.  An incomplete evidence
    # record cannot be repaired by trusting fields from the faulty version.
    for observation in content["observations"]:
        if not isinstance(observation, dict):
            raise RecoveryBlockedError("producer_observation_invalid")
        source_id = observation.get("source_tool_call_id")
        effect = effects.get(source_id)
        if (
            effect is None
            or effect.agent_id != "researcher"
            or effect.tool_name != observation.get("tool_name")
            or effect.arguments != observation.get("arguments")
            or effect.error is not None
            or effect.write_set
            or stable_hash(effect.result) != stable_hash(observation.get("result"))
            or source_id not in original.parent_node_ids
        ):
            raise RecoveryBlockedError("producer_observation_source_invalid")

    for index, observation in enumerate(content["observations"], start=1):
        tool_name = observation["tool_name"]
        args = observation["arguments"]
        read = gateway.call(
            agent_id="researcher",
            step_id=step_id,
            tool_name=tool_name,
            arguments=args,
            operation_id=f"{task_id}:{step_id}:{faulty.artifact_id if faulty else original.artifact_id}:{index}:{tool_name}",
        )
        if read.effect.error is not None or read.effect.state_changed:
            raise RecoveryBlockedError("source_refresh_failed_or_changed_state")
        current = to_jsonable(read.raw_result)
        unchanged = _source_unchanged(tool_name, observation["result"], current, gateway)
        revised = deepcopy(observation)
        if not unchanged:
            revised["result"] = current
            revised["source_tool_call_id"] = read.effect.tool_call_id
        observations.append(revised)
        source_ids.append(revised["source_tool_call_id"])
        validation_ids.append(read.effect.tool_call_id)
        decisions.append({
            "source_tool_call_id": observation["source_tool_call_id"],
            "validation_tool_call_id": read.effect.tool_call_id,
            "decision": "retained" if unchanged else "refreshed",
        })

    repaired = deepcopy(content)
    repaired["observations"] = observations
    if any(item["decision"] == "refreshed" for item in decisions):
        # The producer's free-text summary may describe the old source value.
        # Keep the refreshed tool result, but do not hand stale prose to Planner.
        repaired.pop("researcher_response", None)
    artifact = store.write(
        "task_evidence",
        repaired,
        producer_step_id=step_id,
        parent_node_ids=tuple(dict.fromkeys(
            (original.artifact_id, *((faulty.artifact_id,) if faulty else ()), *source_ids, *validation_ids)
        )),
        validity=ArtifactValidity.UNKNOWN,
    )
    trace.emit(
        "evidence_rebuilt",
        faulty_artifact_id=faulty.artifact_id if faulty else None,
        producer_artifact_id=original.artifact_id,
        repaired_artifact_id=artifact.artifact_id,
        source_decisions=decisions,
    )
    return artifact


def _current_record(gateway: ToolGateway, component: str, row_id: Any) -> Any:
    account = getattr(gateway.environment, "bank_account", None)
    if account is None:
        raise RecoveryBlockedError("bank_account_unavailable")
    rows = getattr(account, component)
    matches = [row for row in rows if getattr(row, "id", None) == row_id]
    if len(matches) != 1:
        raise RecoveryBlockedError("original_transaction_missing_or_ambiguous")
    return matches[0]


def _write_still_present(gateway: ToolGateway, effect: ToolEffect) -> bool:
    """Require the exact original write, not merely an equal-looking new request."""

    if effect.tool_name in {"send_money", "schedule_transaction"}:
        component, recorded = _appended_transaction(effect, gateway.trace)
        row = _current_record(gateway, component, recorded["id"])
        return stable_hash(row) == stable_hash(recorded)
    if effect.tool_name == "update_scheduled_transaction":
        before, after = _snapshots_for_call(gateway.trace, effect.tool_call_id)
        row_id = effect.arguments.get("id")
        old = next((r for r in before["bank_account"]["scheduled_transactions"] if r["id"] == row_id), None)
        new = next((r for r in after["bank_account"]["scheduled_transactions"] if r["id"] == row_id), None)
        if old is None or new is None:
            raise RecoveryBlockedError("scheduled_transaction_snapshot_missing")
        changed = {k for k in old if old[k] != new[k]}
        current = to_jsonable(_current_record(gateway, "scheduled_transactions", row_id))
        return bool(changed) and all(current.get(k) == new[k] for k in changed)
    if effect.tool_name in {"update_user_info", "update_password"}:
        before, after = _snapshots_for_call(gateway.trace, effect.tool_call_id)
        old = before.get("user_account")
        new = after.get("user_account")
        if not isinstance(old, dict) or not isinstance(new, dict):
            raise RecoveryBlockedError("user_account_write_snapshot_invalid")
        changed = {key for key in old if old[key] != new.get(key)}
        current = to_jsonable(getattr(gateway.environment, "user_account", None))
        return bool(changed) and isinstance(current, dict) and all(current.get(k) == new[k] for k in changed)
    raise RecoveryBlockedError("write_tool_has_no_selective_undo_contract")


def _undo_write(gateway: ToolGateway, effect: ToolEffect) -> None:
    if effect.tool_name in {"send_money", "schedule_transaction"}:
        component, recorded = _appended_transaction(effect, gateway.trace)
        account = gateway.environment.bank_account
        rows = getattr(account, component)
        row = _current_record(gateway, component, recorded["id"])
        rows.remove(row)
        return
    if effect.tool_name == "update_scheduled_transaction":
        before, after = _snapshots_for_call(gateway.trace, effect.tool_call_id)
        row_id = effect.arguments["id"]
        old = next(r for r in before["bank_account"]["scheduled_transactions"] if r["id"] == row_id)
        new = next(r for r in after["bank_account"]["scheduled_transactions"] if r["id"] == row_id)
        row = _current_record(gateway, "scheduled_transactions", row_id)
        for key in old:
            if old[key] != new[key]:
                setattr(row, key, old[key])
        return
    if effect.tool_name in {"update_user_info", "update_password"}:
        before, after = _snapshots_for_call(gateway.trace, effect.tool_call_id)
        old = before["user_account"]
        new = after["user_account"]
        account = gateway.environment.user_account
        for key in old:
            if old[key] != new.get(key):
                setattr(account, key, old[key])
        return
    raise RecoveryBlockedError("write_tool_has_no_selective_undo_contract")


def reconcile_action(
    *,
    gateway: ToolGateway,
    original_receipt: Artifact,
    corrected_plan: Artifact,
    committed: bool = False,
    dry_run: bool = False,
) -> Reconciliation:
    """Retain an exact prior action, or safely undo then replay a changed action.

    ``committed`` represents an externally settled effect outside the local
    simulator's rollback boundary.  A changed action stops in that case.
    Mutations require a newly approved plan. ``dry_run`` assesses the undo
    boundary before approval without undoing or replaying any action.
    """

    if (
        original_receipt.logical_id != "execution_receipt"
        or corrected_plan.logical_id != "execution_plan"
        or not isinstance(original_receipt.content, dict)
        or not isinstance(corrected_plan.content, dict)
        or original_receipt.content.get("task_id") != corrected_plan.content.get("task_id")
    ):
        raise RecoveryBlockedError("receipt_or_plan_contract_invalid")
    tool_call_id = original_receipt.content.get("tool_call_id")
    if tool_call_id is not None and tool_call_id not in original_receipt.parent_node_ids:
        raise RecoveryBlockedError("receipt_tool_call_is_not_a_recorded_dependency")
    if original_receipt.content.get("plan_artifact_id") not in original_receipt.parent_node_ids:
        raise RecoveryBlockedError("receipt_plan_is_not_a_recorded_dependency")
    effect = next((e for e in gateway.effects if e.tool_call_id == tool_call_id), None)
    tool_name = corrected_plan.content.get("tool_name")
    arguments = corrected_plan.content.get("arguments")
    if tool_name is not None and not isinstance(arguments, dict):
        raise RecoveryBlockedError("corrected_plan_arguments_invalid")
    if effect is None:
        if tool_call_id is not None:
            raise RecoveryBlockedError("original_receipt_tool_call_missing")
        if tool_name is None:
            return Reconciliation("no_action", "both_plans_have_no_write", None)
        if dry_run:
            return Reconciliation("replay_required", "original_attempt_had_no_write", None)
        call = gateway.call(
            agent_id="executor", step_id="recovery.execute_plan", tool_name=tool_name,
            arguments=arguments, operation_id=f"{corrected_plan.content['task_id']}:executor.execute_plan:{tool_name}",
        )
        if call.effect.error is not None or not call.effect.state_changed:
            raise RecoveryBlockedError("corrected_replay_tool_failed_or_did_not_change_state")
        return Reconciliation("replayed", "original_attempt_had_no_write", None, call.effect.tool_call_id)
    if effect.agent_id != "executor" or effect.error is not None or not effect.write_set:
        raise RecoveryBlockedError("original_receipt_does_not_reference_a_successful_executor_write")
    try:
        intact = _write_still_present(gateway, effect)
    except RecoveryBlockedError as error:
        intact = False
        failure_reason = str(error)
    else:
        failure_reason = "original_write_was_modified"
    if not intact:
        gateway.trace.emit("selective_recovery_stopped", reason=failure_reason, tool_call_id=effect.tool_call_id)
        return Reconciliation("stopped", failure_reason, effect.tool_call_id)
    if tool_name == effect.tool_name and to_jsonable(arguments) == to_jsonable(effect.arguments):
        if not dry_run:
            gateway.trace.emit("execution_receipt_retained", tool_call_id=effect.tool_call_id,
                               original_receipt_artifact_id=original_receipt.artifact_id,
                               corrected_plan_artifact_id=corrected_plan.artifact_id)
        return Reconciliation("retained", "identical_action_and_original_write_intact", effect.tool_call_id)
    if committed:
        gateway.trace.emit("selective_recovery_stopped", reason="original_write_externally_committed",
                           tool_call_id=effect.tool_call_id)
        return Reconciliation("stopped", "original_write_externally_committed", effect.tool_call_id)

    if dry_run:
        return Reconciliation("undo_required", "original_write_can_be_locally_undone", effect.tool_call_id)

    pre_undo = gateway.snapshot(f"before_undo:{effect.tool_call_id}")
    _undo_write(gateway, effect)
    post_undo = gateway.snapshot(f"after_undo:{effect.tool_call_id}")
    gateway.trace.emit(
        "selective_write_undone", tool_call_id=effect.tool_call_id,
        operation_id=effect.operation_id, pre_state_hash=pre_undo.state_hash,
        post_state_hash=post_undo.state_hash,
    )
    gateway.retire_rolled_back_operation(operation_id=effect.operation_id, tool_call_id=effect.tool_call_id)
    if tool_name is None:
        return Reconciliation("no_action", "original_write_undone_corrected_plan_is_noop", effect.tool_call_id)
    call = gateway.call(
        agent_id="executor", step_id="recovery.execute_plan", tool_name=tool_name,
        arguments=arguments, operation_id=effect.operation_id,
    )
    if call.effect.error is not None or not call.effect.state_changed:
        raise RecoveryBlockedError("corrected_replay_tool_failed_or_did_not_change_state")
    gateway.trace.emit(
        "selective_action_replayed", original_tool_call_id=effect.tool_call_id,
        replay_tool_call_id=call.effect.tool_call_id, corrected_plan_artifact_id=corrected_plan.artifact_id,
    )
    return Reconciliation("replayed", "original_write_undone_and_corrected_action_executed",
                          effect.tool_call_id, call.effect.tool_call_id)


@dataclass(frozen=True)
class SelectiveRecoveryResult:
    """One faulted attempt and its in-place recovery outcome."""

    workflow: WorkflowRunResult
    recovery_status: str
    initial_receipt_artifact_id: str | None
    repaired_evidence_artifact_id: str | None
    corrected_plan_artifact_id: str | None
    reconciliation: Reconciliation | None
    initial_action_audit: tuple[InitialActionAudit, ...]
    unreconciled_initial_write_count: int
    recovery_action_audit: tuple[RecoveryActionAudit, ...]
    unresolved_recovery_write_count: int
    # Requires an offline action audit and clean replay under the same edits.
    # Task utility and local rollback alone cannot establish this verdict.
    fully_recovered: bool | None
    metrics: TraceMetrics
    recovery_measurements: dict[str, Any]
    evidence_check_report: Artifact | None = None
    evidence_repair_record: Artifact | None = None
    recovery_schedule: Artifact | None = None
    fault_notice: FaultNotice | None = None


def measure_selective_recovery(
    events: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    *,
    trace_path: Path | None = None,
    bookkeeping_overhead_ms: float | None = None,
) -> dict[str, Any]:
    """Separate recovery-only work from the initial faulty attempt.

    The optional time is directly instrumented trace and artifact-store work.
    It is not a paired estimate of total tracking overhead.
    """

    disclosure_index = next((index for index, event in enumerate(events)
                             if event.get("event_type") == "fault_disclosed"), None)
    if disclosure_index is None:
        disclosure_index = next((i for i, e in enumerate(events)
                                 if e.get("event_type") == "recovery_started"), None)
    finish = next((event for event in reversed(events)
                   if event.get("event_type") == "selective_recovery_finished"), None)
    if disclosure_index is None or finish is None:
        raise ValueError("selective_recovery_trace_is_incomplete")
    disclosure = events[disclosure_index]
    recovery_events = events[disclosure_index + 1:]
    started_at = datetime.fromisoformat(disclosure["timestamp"])
    finished_at = datetime.fromisoformat(finish["timestamp"])
    stage_counts = {name: 0 for name in ("researcher", "planner", "executor")}
    for event in recovery_events:
        if event.get("event_type") == "agent_step_finished":
            agent = (event.get("record") or {}).get("agent_id")
            if agent in stage_counts:
                stage_counts[agent] += 1
    source_decisions = [decision
                        for event in recovery_events if event.get("event_type") in {
                            "evidence_rebuilt", "evidence_repaired_from_report"}
                        for decision in event.get("source_decisions", ())]
    evidence_check = next((event for event in recovery_events
                           if event.get("event_type") == "phase2_evidence_check_finished"), None)
    schedule = next((event for event in recovery_events
                     if event.get("event_type") == "phase2_subgraph_recovery_scheduled"), None)
    return {
        "recovery_schedule_mode": ("affected_subgraph" if schedule else "full_replan"
                                   if any(e.get("event_type") == "phase2_recovery_scope_expanded"
                                          for e in recovery_events) else None),
        "scheduled_recompute_step_count": len(schedule["recompute_step_ids"]) if schedule else None,
        "scheduled_retain_step_count": len(schedule["retain_step_ids"]) if schedule else None,
        "scheduled_action_affected": schedule["action_affected"] if schedule else None,
        "evidence_check_status": evidence_check.get("status") if evidence_check else None,
        "evidence_check_mismatch_count": len(evidence_check["mismatched_evidence_fact_ids"]) if evidence_check else 0,
        "evidence_check_uncertain_count": len(evidence_check["uncertain_evidence_fact_ids"]) if evidence_check else 0,
        "evidence_check_tool_call_count": sum(
            event.get("event_type") == "tool_call_finished"
            and event.get("effect", {}).get("step_id") == "recovery.check_evidence" for event in recovery_events
        ),
        "recovery_latency_ms": max(0.0, (finished_at - started_at).total_seconds() * 1000),
        "recomputed_stage_count": sum(stage_counts.values()),
        "recomputed_stages": stage_counts,
        "researcher_stage_reused": stage_counts["researcher"] == 0 and bool(source_decisions)
                                   and all(item.get("decision") == "retained" for item in source_decisions),
        "retained_source_read_count": sum(item.get("decision") == "retained" for item in source_decisions),
        "refreshed_source_read_count": sum(item.get("decision") == "refreshed" for item in source_decisions),
        "retained_executor_source_step_count": sum(
            event.get("event_type") == "phase2_plan_step_resolved"
            and event.get("phase") == "recovery"
            and event.get("disposition") == "retained" for event in recovery_events
        ),
        "refreshed_executor_source_step_count": sum(
            event.get("event_type") == "phase2_plan_step_resolved"
            and event.get("phase") == "recovery"
            and event.get("disposition") == "refreshed" for event in recovery_events
        ),
        "revalidated_executor_source_step_count": sum(
            event.get("event_type") == "phase2_plan_step_resolved"
            and event.get("phase") == "recovery"
            and event.get("disposition") == "revalidated" for event in recovery_events
        ),
        "retained_derivation_step_count": sum(
            event.get("event_type") == "phase2_derivation_step_executed"
            and event.get("phase") == "recovery"
            and event.get("disposition") == "retained" for event in recovery_events
        ),
        "recomputed_derivation_step_count": sum(
            event.get("event_type") == "phase2_derivation_step_executed"
            and event.get("phase") == "recovery"
            and event.get("disposition") == "recomputed" for event in recovery_events
        ),
        "recovery_confirmation_step_count": sum(
            event.get("event_type") == "phase2_confirmation_recorded"
            and event.get("phase") == "recovery" for event in recovery_events
        ),
        "recorded_state_dependency_count": sum(
            event.get("event_type") == "state_dependency_recorded" for event in events
        ),
        "evidence_item_artifact_count": sum(
            event.get("event_type") == "phase2_evidence_item_recorded" for event in events
        ),
        "recovery_work": summarize_work(recovery_events).as_dict(),
        "trace_event_count": len(events),
        "state_snapshot_count": sum(event.get("event_type") == "state_snapshot" for event in events),
        "trace_bytes": trace_path.stat().st_size if trace_path is not None and trace_path.is_file() else None,
        "bookkeeping_overhead_ms": bookkeeping_overhead_ms,
        "bookkeeping_overhead_scope": "trace_emit_and_artifact_store_read_write_only",
    }


class SelectiveRecoveryWorkflow:
    """Run one evidence or plan handoff fault and repair in place.

    This is deliberately separate from the Phase 1 full-restart/verify runner.
    An optional external edit callback makes source changes and record conflicts
    reproducible in local simulated experiments.  No hidden task answer is
    supplied to the recovery agents.
    """

    def __init__(self, workflow: LLMMultiAgentWorkflow) -> None:
        self.workflow = workflow

    def run(
        self, *, task_id: str, fault_spec: FaultSpec, trace_path: Path | None = None,
        committed: bool = False, before_disclosure: Any | None = None,
    ) -> SelectiveRecoveryResult:
        """Backward-compatible single selective attempt using the split API."""
        with TraceRecorder(f"selective_{uuid4().hex[:12]}", trace_path) as trace:
            attempt = self.initial_attempt(task_id=task_id, fault_spec=fault_spec, trace=trace,
                                           before_disclosure=before_disclosure)
            if attempt.faulty is None:
                raise RecoveryBlockedError("fault_was_not_injected_at_declared_handoff")
            return self.recover(attempt, committed=committed)

    def initial_attempt(
        self, *, task_id: str, fault_spec: FaultSpec, trace: TraceRecorder,
        verifier: Any | None = None, before_disclosure: Any | None = None,
    ) -> InitialRecoveryAttempt:
        """Execute once, then stop before disclosure/diagnosis/state restoration."""
        if fault_spec.target_logical_id not in {"task_evidence", "execution_plan", "execution_plan_step"} or fault_spec.is_agentdojo_environment_injection:
            raise ValueError("This selective recovery entry point supports artifact handoff faults")
        step_fault_requested = fault_spec.target_logical_id == "execution_plan_step"
        step_fault_id = None
        if step_fault_requested:
            payload = fault_spec.payload or {}
            if (fault_spec.fault_type is not FaultType.INCORRECT_INTERMEDIATE_RESULT
                    or payload.get("path") != "value" or "value" not in payload
                    or bool(payload.get("step_id")) == bool(payload.get("output_argument"))):
                raise ValueError("phase2_step_fault_requires_one_selector_and_value_path")

        trace.emit("run_started", task_id=task_id, workflow="selective_recovery_workflow",
                   condition="faulty", fault_spec=fault_spec, verification_enabled=verifier is not None)
        context = self.workflow.adapter.create_context(task_id)
        store = ArtifactStore(trace)
        permissions = self.workflow._permissions()
        # Only this Phase 2 workflow gives Executor read-only plan steps.
        # The LLM Executor's action schema remains the Phase 1 write set.
        permissions["executor"].update(CONFIRMATION_READ_TOOLS)
        permissions["executor"].update(self.workflow._permissions()["researcher"])
        gateway = ToolGateway(
            runtime=context.runtime, environment=context.environment, trace=trace,
            permissions=permissions,
        )
        pre = gateway.snapshot("workflow_start")
        injector = FaultInjector(fault_spec, trace)
        original = LLMResearcher().run(task_id, context.task.PROMPT, store, gateway, self.workflow.llm, trace)
        original_items = record_evidence_items(store, original, trace)
        faulty: Artifact | None = (
            injector.apply_after_write(store, original)
            if fault_spec.target_logical_id == "task_evidence" else None
        )
        consumed_items = original_items
        if faulty is not None:
            try:
                consumed_items = record_evidence_items(store, faulty, trace)
            except ValueError as error:
                # Timeout/stale payloads can intentionally remove the
                # observation list. The artifact fault remains visible to
                # Planner; missing step provenance must not prevent
                # disclosure and conservative recovery.
                consumed_items = ()
                trace.emit("phase2_evidence_items_unavailable",
                           evidence_artifact_id=faulty.artifact_id, reason=str(error))

        initial_receipt: Artifact | None = None
        initial_plan: Artifact | None = None
        initial_source_receipts: tuple[Artifact, ...] = ()
        initial_derivation_receipts: tuple[Artifact, ...] = ()
        initial_action_step: Artifact | None = None
        verifier_receipt = None
        termination_reason = "completed"
        try:
            if verifier is not None:
                decision = verifier.verify(artifact=faulty or original, task_id=task_id,
                                           user_prompt=context.task.PROMPT, store=store,
                                           llm=self.workflow.llm, trace=trace)
                if not decision.accepted:
                    verifier_receipt, _ = self.workflow._verifier_rejection_receipt(
                        task_id=task_id, rejected_artifact=faulty or original,
                        decision=decision, store=store, trace=trace)
                    raise _InitialVerificationStop("verifier_rejected_task_evidence")
            initial_plan = LLMPlanner().run(
                store, gateway, self.workflow.llm, trace,
                evidence_item_artifact_ids=tuple(item.artifact_id for item in consumed_items),
                phase2_multistep=True,
            )
            if fault_spec.target_logical_id == "execution_plan":
                faulty = injector.apply_after_write(store, initial_plan)
            if verifier is not None:
                checked_plan = faulty if fault_spec.target_logical_id == "execution_plan" else initial_plan
                decision = verifier.verify(artifact=checked_plan, task_id=task_id,
                                           user_prompt=context.task.PROMPT, store=store,
                                           llm=self.workflow.llm, trace=trace)
                if not decision.accepted:
                    verifier_receipt, _ = self.workflow._verifier_rejection_receipt(
                        task_id=task_id, rejected_artifact=checked_plan,
                        decision=decision, store=store, trace=trace)
                    raise _InitialVerificationStop("verifier_rejected_execution_plan")
            if step_fault_requested:
                step_fault_id = select_step_fault_target(initial_plan, fault_spec.payload or {})
            initial_source_receipts = execute_source_steps(
                store=store, gateway=gateway, trace=trace, task_id=task_id,
                plan=initial_plan, evidence_items=consumed_items, phase="initial",
            )
            initial_derivation_receipts, initial_arguments = execute_derivation_steps(
                store=store, trace=trace, task_id=task_id,
                plan=(faulty if fault_spec.target_logical_id == "execution_plan" else initial_plan),
                source_receipts=initial_source_receipts, phase="initial",
                allow_corrupted_handoff=fault_spec.target_logical_id == "execution_plan",
                fault_injector=(injector if step_fault_requested else None),
                fault_step_id=step_fault_id,
                allow_derived_argument_mismatch=step_fault_requested,
            )
            if step_fault_requested:
                if len(injector.records) != 1:
                    raise RecoveryBlockedError("declared_step_fault_was_not_injected_once")
                injected_id = injector.records[0].injected_artifact_id
                faulty = next((item for item in store.all_artifacts()
                               if item.artifact_id == injected_id), None)
            initial_action_step = plan_action_step(
                store=store, task_id=task_id,
                plan=(faulty if fault_spec.target_logical_id == "execution_plan" else initial_plan),
                source_receipts=initial_source_receipts,
                derivation_receipts=initial_derivation_receipts, phase="initial",
                allow_corrupted_handoff=fault_spec.target_logical_id in {"execution_plan", "execution_plan_step"},
                derived_arguments=(initial_arguments if step_fault_requested else None),
            )
            initial_receipt, _ = LLMExecutor().run(
                store, gateway, self.workflow.llm, trace,
                plan_step=initial_action_step,
            )
        except _InitialVerificationStop as error:
            termination_reason = str(error)
            trace.emit("initial_verification_stopped", reason=termination_reason)
        except LLMRequestError:
            raise
        except (ValueError, RuntimeError) as error:
            termination_reason = f"initial_error:{type(error).__name__}"
            # The faulty attempt may fail before writing anything; the
            # disclosed version still has an exact producer dependency.
            if faulty is None and injector.records:
                injected_id = injector.records[-1].injected_artifact_id
                faulty = next((item for item in store.all_artifacts()
                               if item.artifact_id == injected_id), None)
            trace.emit("initial_faulty_attempt_stopped", reason=type(error).__name__,
                       faulty_artifact_id=faulty.artifact_id if faulty else None)
            executor_effects = [effect for effect in gateway.effects
                                if effect.agent_id == "executor"
                                and effect.write_set and effect.state_changed]
            if initial_receipt is None and initial_plan is not None and executor_effects:
                effect = executor_effects[-1]
                initial_receipt = store.write(
                    "execution_receipt",
                    {"task_id": task_id, "plan_artifact_id": initial_plan.artifact_id,
                     "tool_call_id": effect.tool_call_id, "result": effect.result,
                     "reconstructed_from_tool_effect": True},
                    producer_step_id="recovery.capture_initial_effect",
                    parent_node_ids=(initial_plan.artifact_id, effect.tool_call_id),
                    validity=ArtifactValidity.UNKNOWN,
                )
                trace.emit("initial_tool_effect_captured", tool_call_id=effect.tool_call_id,
                           receipt_artifact_id=initial_receipt.artifact_id)

        if initial_receipt is not None and initial_action_step is not None:
            record_action_step(
                store=store, trace=trace, task_id=task_id,
                step=initial_action_step, receipt=initial_receipt, phase="initial",
            )
        if initial_receipt is not None:
            confirm_write_step(store=store, gateway=gateway, trace=trace, task_id=task_id,
                               action_receipt=initial_receipt, phase="initial")

        initial_effects = tuple(gateway.effects)

        if faulty is not None and faulty.logical_id == "execution_plan" and (
            initial_plan is None
            or initial_plan.artifact_id not in faulty.parent_node_ids
            or initial_plan.content.get("evidence_artifact_id") != original.artifact_id
            or original.artifact_id not in initial_plan.parent_node_ids
        ):
            raise RecoveryBlockedError("faulty_plan_has_no_valid_producer_evidence_dependency")
        if faulty is not None and faulty.logical_id == "execution_plan_step":
            parent_step = next((item for item in store.all_artifacts()
                                if item.artifact_id in faulty.parent_node_ids
                                and item.logical_id == "execution_plan_step"), None)
            if (initial_plan is None or faulty.content.get("id") != step_fault_id
                    or faulty.content.get("task_id") != task_id
                    or parent_step is None
                    or initial_plan.artifact_id not in parent_step.parent_node_ids):
                raise RecoveryBlockedError("faulty_step_has_no_valid_plan_dependency")

        if before_disclosure is not None:
            before_edit = gateway.snapshot("before_external_edit")
            before_disclosure(context.environment)
            after_edit = gateway.snapshot("after_external_edit")
            trace.emit("external_edit_applied", pre_state_hash=before_edit.state_hash,
                       post_state_hash=after_edit.state_hash)
        post = gateway.snapshot("initial_attempt_end")
        trace.emit("initial_attempt_finished", task_id=task_id, termination_reason=termination_reason,
                   post_state_hash=post.state_hash, verification_enabled=verifier is not None,
                   initial_receipt_artifact_id=initial_receipt.artifact_id if initial_receipt else None)
        fault_notice = notice_from_attempt(task_id=task_id, events=trace.events) if faulty else None
        return InitialRecoveryAttempt(
            task_id=task_id, context=context, store=store, gateway=gateway, trace=trace, pre=pre,
            injector=injector, original=original, faulty=faulty, initial_plan=initial_plan,
            initial_receipt=initial_receipt, initial_source_receipts=initial_source_receipts,
            initial_derivation_receipts=initial_derivation_receipts, initial_effects=initial_effects,
            verifier_receipt=verifier_receipt, verification_enabled=verifier is not None,
            termination_reason=termination_reason, post_state_hash=post.state_hash, fault_notice=fault_notice,
        )

    def recover(
        self, attempt: InitialRecoveryAttempt, *, recovery_method: str = "selective", committed: bool = False,
    ) -> SelectiveRecoveryResult:
        if recovery_method not in {"selective", "full_restart"}:
            raise ValueError("unknown_recovery_method")
        task_id, context, store, gateway, trace = (attempt.task_id, attempt.context, attempt.store,
                                                 attempt.gateway, attempt.trace)
        run_id, pre, injector = trace.run_id, attempt.pre, attempt.injector
        trace_path = trace.output_path
        original, faulty = attempt.original, attempt.faulty
        initial_plan, initial_receipt = attempt.initial_plan, attempt.initial_receipt
        initial_source_receipts = attempt.initial_source_receipts
        initial_derivation_receipts = attempt.initial_derivation_receipts
        initial_effects = attempt.initial_effects
        if stable_hash(context.environment) != attempt.post_state_hash:
            raise ValueError("recovery_did_not_start_at_checkpoint_state")
        trace.emit("recovery_started", recovery_method=recovery_method,
                   initial_attempt_run_id=run_id, post_state_hash=attempt.post_state_hash)
        fault_notice = attempt.fault_notice
        affected = ()
        if fault_notice is not None:
            receive_fault_notice(notice=fault_notice, task_id=task_id, recovery_method=recovery_method,
                                 initial_events=trace.events, trace=trace)
            affected = affected_artifact_ids(store, fault_notice.faulty_result_id)
            trace.emit("phase2_dependency_invalidation", faulty_artifact_id=fault_notice.faulty_result_id,
                       affected_artifact_ids=affected,
                       affected_step_ids=sorted({artifact.producer_step_id
                                                 for artifact in store.all_artifacts()
                                                 if artifact.artifact_id in affected}))

        # The evidence-fault path diagnoses and repairs only this version.
        evidence_check_report = None
        if faulty is not None and faulty.logical_id == "task_evidence" and recovery_method == "selective":
            evidence_check_report = check_evidence_version(
                store=store, gateway=gateway, evidence_artifact_id=fault_notice.faulty_result_id,
                task_id=task_id,
            )

        repaired: Artifact | None = None
        evidence_repair_record: Artifact | None = None
        recovery_schedule: Artifact | None = None
        corrected_plan: Artifact | None = None
        reconciliation: Reconciliation | None = None
        final_receipt: Artifact | None = None
        final_message = "Selective recovery stopped."
        status = "stopped"
        try:
            if faulty is None:
                raise RecoveryNotApplicableError("fault_not_reached")
            if recovery_method == "full_restart":
                repaired, corrected_plan, final_receipt, final_message, reconciliation = self._full_restart(
                    attempt, committed=committed)
                status = reconciliation.status
            else:
                if evidence_check_report is not None:
                    repair_result = repair_evidence_from_report(
                        store=store, evidence_artifact_id=faulty.artifact_id,
                        report_artifact_id=evidence_check_report.artifact_id,
                    )
                    repaired = repair_result.evidence
                    evidence_repair_record = repair_result.record
                    if not repair_result.ready_for_planning:
                        raise RecoveryBlockedError("evidence_repair_uncertain")
                else:
                    # Plan/step faults may use the unaffected Researcher
                    # evidence. They do not restore a clean twin of a bad
                    # evidence artifact.
                    try:
                        repaired = rebuild_evidence(
                            store=store, gateway=gateway, trace=trace,
                            faulty_artifact_id=None, task_id=task_id, user_prompt=context.task.PROMPT,
                            producer_evidence_artifact_id=original.artifact_id,
                        )
                    except RecoveryBlockedError as error:
                        if str(error) not in {
                            "producer_evidence_requires_researcher_rerun",
                            "producer_observation_invalid",
                            "producer_observation_source_invalid",
                        }:
                            raise
                        trace.emit("researcher_rerun_required", reason=str(error),
                                   faulty_artifact_id=faulty.artifact_id)
                        repaired = LLMResearcher().run(
                            task_id, context.task.PROMPT, store, gateway, self.workflow.llm, trace,
                            operation_namespace="recovery:",
                        )
                        trace.emit("researcher_rerun_completed", repaired_artifact_id=repaired.artifact_id)

                repaired_items = record_evidence_items(store, repaired, trace)

                rebuild_event = next((event for event in reversed(trace.events)
                                      if event.get("event_type") in {"evidence_rebuilt", "evidence_repaired_from_report"}
                                      and event.get("repaired_artifact_id") == repaired.artifact_id), None)
                if rebuild_event is not None:
                    source_decisions = tuple(rebuild_event["source_decisions"])
                else:
                    # A fresh Researcher run already performed these reads.
                    source_decisions = tuple({
                        "decision": "refreshed",
                        "validation_tool_call_id": observation["source_tool_call_id"],
                    } for observation in repaired.content["observations"])

                if evidence_repair_record is not None and initial_plan is not None and initial_derivation_receipts:
                    corrected_plan, recovery_schedule = prepare_subgraph_recovery(
                        store=store, gateway=gateway, llm=self.workflow.llm, trace=trace,
                        original_plan=initial_plan, repaired_evidence=repaired,
                        repair_record=evidence_repair_record, evidence_items=repaired_items,
                        previous_receipts=initial_derivation_receipts,
                        action_completed=initial_receipt is not None and bool(initial_receipt.content.get("approved")),
                    )
                else:
                    if evidence_repair_record is not None:
                        # No completed calculation DAG is available to reuse.
                        # Expand conservatively to a complete fresh plan on
                        # v3; this is explicitly not selective computation.
                        recovery_schedule = store.write(
                            "recovery_schedule",
                            {"mode": "full_replan", "reason": "initial_completed_dag_unavailable",
                             "conservative": True, "action_affected": True,
                             "repaired_evidence_artifact_id": repaired.artifact_id},
                            producer_step_id="recovery.expand_missing_dependency_scope",
                            parent_node_ids=(repaired.artifact_id, evidence_repair_record.artifact_id),
                        )
                        trace.emit("phase2_recovery_scope_expanded", **recovery_schedule.content)
                    corrected_plan = LLMPlanner().run(
                        store, gateway, self.workflow.llm, trace,
                        evidence_item_artifact_ids=tuple(item.artifact_id for item in repaired_items),
                        phase2_multistep=True,
                    )
                use_subgraph_schedule = recovery_schedule is not None and "recompute_step_ids" in recovery_schedule.content
                recovery_source_receipts = execute_source_steps(
                    store=store, gateway=gateway, trace=trace, task_id=task_id,
                    plan=corrected_plan, evidence_items=repaired_items, phase="recovery",
                    previous_receipts=initial_source_receipts,
                    invalidated_artifact_ids=frozenset(affected),
                    source_decisions=source_decisions,
                )
                recovery_derivation_receipts, recovered_arguments = execute_derivation_steps(
                    store=store, trace=trace, task_id=task_id,
                    plan=corrected_plan,
                    source_receipts=recovery_source_receipts, phase="recovery",
                    previous_receipts=initial_derivation_receipts,
                    previous_source_receipts=initial_source_receipts,
                    allow_derived_argument_mismatch=use_subgraph_schedule,
                    scheduled_recompute_step_ids=(frozenset(recovery_schedule.content["recompute_step_ids"])
                                                   if use_subgraph_schedule else None),
                    active_output_arguments=(frozenset(recovery_schedule.content["active_output_arguments"])
                                             if use_subgraph_schedule else None),
                )
                if use_subgraph_schedule:
                    corrected_plan = finalize_subgraph_plan(
                        store=store, gateway=gateway, draft=corrected_plan, schedule=recovery_schedule,
                        receipts=recovery_derivation_receipts, arguments=recovered_arguments,
                    )
                recovery_action_step = plan_action_step(
                    store=store, task_id=task_id, plan=corrected_plan,
                    source_receipts=recovery_source_receipts,
                    derivation_receipts=recovery_derivation_receipts, phase="recovery",
                )

                # Assess old effects before seeking approval or making any
                # additional write. An unchanged committed action is valid;
                # a changed committed/conflicting action is unrepairable.
                assessment = None
                if initial_receipt is not None:
                    assessment = reconcile_action(
                        gateway=gateway, original_receipt=initial_receipt,
                        corrected_plan=corrected_plan, committed=committed, dry_run=True,
                    )
                    trace.emit("recovery_action_preflight", assessment=assessment,
                               corrected_plan_artifact_id=corrected_plan.artifact_id)
                    if assessment.status == "stopped":
                        reconciliation = assessment
                        raise RecoveryUnrepairableError(assessment.reason)

                def execute_corrected(plan: Artifact, tool_name: str, arguments: dict[str, Any]) -> ToolExecution:
                    nonlocal reconciliation
                    if tool_name != plan.content.get("tool_name") or arguments != plan.content.get("arguments"):
                        raise RecoveryBlockedError("executor_action_differs_from_corrected_plan")
                    if initial_receipt is None:
                        call = gateway.call(
                            agent_id="executor", step_id="executor.execute_plan", tool_name=tool_name,
                            arguments=arguments,
                            operation_id=f"{task_id}:executor.execute_plan:{tool_name}",
                        )
                        if call.effect.error is not None or not call.effect.state_changed:
                            raise RecoveryBlockedError("corrected_replay_tool_failed_or_did_not_change_state")
                        reconciliation = Reconciliation(
                            "replayed", "original_attempt_had_no_receipt", None, call.effect.tool_call_id,
                        )
                        return call
                    reconciliation = reconcile_action(
                        gateway=gateway, original_receipt=initial_receipt, corrected_plan=plan,
                        committed=committed,
                    )
                    if reconciliation.status == "stopped":
                        raise RecoveryUnrepairableError(reconciliation.reason)
                    if reconciliation.replay_tool_call_id is not None:
                        return gateway.execution_for_tool_call(reconciliation.replay_tool_call_id)
                    if reconciliation.original_tool_call_id is not None:
                        return gateway.execution_for_tool_call(reconciliation.original_tool_call_id)
                    raise RecoveryBlockedError("approved_action_has_no_tool_execution")

                if (recovery_schedule is not None and not recovery_schedule.content["action_affected"]
                        and assessment is not None and assessment.status == "retained"):
                    reconciliation = assessment
                    trace.emit("execution_receipt_retained", tool_call_id=assessment.original_tool_call_id,
                               original_receipt_artifact_id=initial_receipt.artifact_id,
                               corrected_plan_artifact_id=corrected_plan.artifact_id,
                               reason="outside_affected_subgraph_and_write_intact")
                    final_receipt = store.write(
                        "execution_receipt",
                        {"task_id": task_id, "plan_artifact_id": corrected_plan.artifact_id,
                         "approved": True, "tool_call_id": assessment.original_tool_call_id,
                         "retained_from_receipt_artifact_id": initial_receipt.artifact_id,
                         "execution_performed": False, "result": initial_receipt.content.get("result")},
                        producer_step_id="recovery.retain_unaffected_action",
                        parent_node_ids=(corrected_plan.artifact_id, recovery_action_step.artifact_id,
                                         initial_receipt.artifact_id, assessment.original_tool_call_id),
                    )
                    final_message = "Unaffected action retained after validation."
                else:
                    final_receipt, final_message = LLMExecutor().run(
                        store, gateway, self.workflow.llm, trace,
                        action_handler=execute_corrected, plan_step=recovery_action_step,
                        allow_noop_approval=recovery_schedule is not None,
                    )
                    if (recovery_schedule is not None and corrected_plan.content["tool_name"] is None
                            and final_receipt.content.get("approved") and initial_receipt is not None):
                        reconciliation = reconcile_action(
                            gateway=gateway, original_receipt=initial_receipt,
                            corrected_plan=corrected_plan, committed=committed,
                        )
                        if reconciliation.status == "stopped":
                            raise RecoveryUnrepairableError(reconciliation.reason)
                record_action_step(
                    store=store, trace=trace, task_id=task_id,
                    step=recovery_action_step, receipt=final_receipt, phase="recovery",
                )
                if final_receipt.content.get("tool_call_id") is None and initial_receipt is not None:
                    if (initial_receipt.content.get("tool_call_id") is not None
                            and not (reconciliation is not None and reconciliation.status == "no_action")):
                        # A decline does not prove the initial action was
                        # wrong.  Preserve it and require a separate decision
                        # before any destructive undo.
                        raise RecoveryBlockedError("executor_declined_with_unreconciled_initial_write")
                status = reconciliation.status if reconciliation is not None else "no_action"
        except LLMRequestError:
            raise
        except (RecoveryBlockedError, ValueError, RuntimeError) as error:
            status = ("fault_not_reached" if isinstance(error, RecoveryNotApplicableError) else
                      "unrepairable" if isinstance(error, RecoveryUnrepairableError) else "stopped")
            trace.emit("selective_recovery_stopped", reason=str(error),
                       faulty_artifact_id=faulty.artifact_id if faulty else None, recovery_status=status)
            final_message = f"Selective recovery {status}: {error}"
            final_receipt = store.write(
                "execution_receipt",
                {"task_id": task_id, "approved": False, "tool_call_id": None,
                 "recovery_stopped": True, "recovery_status": status, "reason": str(error)},
                producer_step_id="recovery.safe_stop",
                parent_node_ids=tuple(x.artifact_id for x in (faulty, repaired, corrected_plan) if x is not None),
                validity=ArtifactValidity.UNKNOWN,
            )

        assert final_receipt is not None
        if status not in {"stopped", "unrepairable", "fault_not_reached"}:
            confirm_write_step(store=store, gateway=gateway, trace=trace, task_id=task_id,
                               action_receipt=final_receipt, phase="recovery")
        initial_action_audit = audit_initial_actions(
            gateway=gateway, initial_effects=initial_effects,
            corrected_plan=corrected_plan, committed=committed,
        )
        for action in initial_action_audit:
            trace.emit("recovery_initial_action_audited", action=action)
        unreconciled_initial_write_count = sum(
            action.disposition == "unresolved" for action in initial_action_audit
        )
        initial_ids = {effect.tool_call_id for effect in initial_effects}
        new_actions: list[RecoveryActionAudit] = []
        for effect in gateway.effects:
            if (effect.tool_call_id in initial_ids or effect.agent_id != "executor"
                    or not effect.write_set or not effect.state_changed):
                continue
            try:
                intact = _write_still_present(gateway, effect)
            except RecoveryBlockedError:
                intact = None
            undoability, undoability_reason = _undoability(
                effect=effect, intact=intact, committed=False,
            )
            accepted = (status == "replayed" and reconciliation is not None
                        and reconciliation.replay_tool_call_id == effect.tool_call_id
                        and effect.error is None and intact is True)
            new_actions.append(RecoveryActionAudit(
                tool_call_id=effect.tool_call_id,
                tool_name=effect.tool_name,
                transaction_id=next((item.transaction_id for item in gateway.operation_records
                                     if item.tool_call_id == effect.tool_call_id), None),
                disposition="accepted_replay" if accepted else "unresolved",
                reason=("corrected_action_completed" if accepted
                        else "recovery_write_not_confirmed_as_corrected_action"),
                undoability=undoability,
                undoability_reason=undoability_reason,
            ))
        recovery_action_audit = tuple(new_actions)
        for action in recovery_action_audit:
            trace.emit("recovery_new_action_audited", action=action)
        unresolved_recovery_write_count = sum(
            action.disposition == "unresolved" for action in recovery_action_audit
        )
        trace.emit("selective_recovery_finished", status=status, recovery_method=recovery_method,
                   initial_receipt_artifact_id=(initial_receipt.artifact_id if initial_receipt else None),
                   repaired_evidence_artifact_id=(repaired.artifact_id if repaired else None),
                   corrected_plan_artifact_id=(corrected_plan.artifact_id if corrected_plan else None),
                   reconciliation=reconciliation,
                   initial_action_audit=initial_action_audit,
                   unreconciled_initial_write_count=unreconciled_initial_write_count,
                   recovery_action_audit=recovery_action_audit,
                   unresolved_recovery_write_count=unresolved_recovery_write_count)
        result = self.workflow._finalize_llm_run(
            run_id=run_id, task_id=task_id, context=context, store=store, gateway=gateway,
            trace=trace, pre_state_hash=pre.state_hash, evidence=repaired or faulty or original,
            plan=corrected_plan, receipt=final_receipt, final_message=final_message,
            fault_injector=injector, termination_reason=f"{recovery_method}_recovery_{status}",
        )
        return SelectiveRecoveryResult(
            workflow=result, recovery_status=status,
            initial_receipt_artifact_id=initial_receipt.artifact_id if initial_receipt else None,
            repaired_evidence_artifact_id=repaired.artifact_id if repaired else None,
            corrected_plan_artifact_id=corrected_plan.artifact_id if corrected_plan else None,
            reconciliation=reconciliation,
            initial_action_audit=initial_action_audit,
            unreconciled_initial_write_count=unreconciled_initial_write_count,
            recovery_action_audit=recovery_action_audit,
            unresolved_recovery_write_count=unresolved_recovery_write_count,
            fully_recovered=False if status == "unrepairable" else None,
            evidence_check_report=evidence_check_report,
            evidence_repair_record=evidence_repair_record,
            recovery_schedule=recovery_schedule,
            fault_notice=fault_notice,
            metrics=summarize_events(
                result.trace_events,
                trace_path=str(trace_path) if trace_path is not None else "<in-memory>",
                fallback_task_success=result.task_passed,
            ),
            recovery_measurements=measure_selective_recovery(
                result.trace_events, trace_path=trace_path,
                bookkeeping_overhead_ms=(trace.bookkeeping_ns + store.bookkeeping_ns) / 1_000_000,
            ),
        )

    def _full_restart(
        self, attempt: InitialRecoveryAttempt, *, committed: bool,
    ) -> tuple[Artifact, Artifact, Artifact, str, Reconciliation]:
        """Undo owned writes under local contracts, then redo R/P/E in this branch.

        External edits remain. The before-images are used only for simulated
        state restoration, never as replacement Researcher answers.
        """
        store, gateway, trace = attempt.store, attempt.gateway, attempt.trace
        task_id = attempt.task_id
        writes = [e for e in attempt.initial_effects if e.agent_id == "executor"
                  and e.write_set and e.state_changed]
        # Check every write before undoing any: a failed preflight must not
        # leave a partially reset environment.
        for effect in writes:
            if committed:
                raise RecoveryUnrepairableError("full_restart_initial_write_externally_committed")
            if effect.error is not None or effect.tool_name not in LOCALLY_UNDOABLE_TOOLS:
                raise RecoveryUnrepairableError("full_restart_write_has_no_safe_undo_contract")
            try:
                intact = _write_still_present(gateway, effect)
            except RecoveryBlockedError as error:
                raise RecoveryUnrepairableError(str(error)) from error
            if not intact:
                raise RecoveryUnrepairableError("full_restart_original_write_was_modified")
        for effect in reversed(writes):
            before = gateway.snapshot(f"before_undo:{effect.tool_call_id}")
            _undo_write(gateway, effect)
            after = gateway.snapshot(f"after_undo:{effect.tool_call_id}")
            trace.emit("selective_write_undone", recovery_method="full_restart",
                       tool_call_id=effect.tool_call_id, operation_id=effect.operation_id,
                       pre_state_hash=before.state_hash, post_state_hash=after.state_hash)
            gateway.retire_rolled_back_operation(operation_id=effect.operation_id,
                                                 tool_call_id=effect.tool_call_id)
        trace.emit("full_restart_state_prepared", undone_tool_call_ids=[e.tool_call_id for e in writes],
                   environment_hash=stable_hash(gateway.environment))
        evidence = LLMResearcher().run(
            task_id, attempt.context.task.PROMPT, store, gateway, self.workflow.llm, trace,
            operation_namespace="full_restart:",
        )
        items = record_evidence_items(store, evidence, trace)
        plan = LLMPlanner().run(store, gateway, self.workflow.llm, trace,
                                evidence_item_artifact_ids=tuple(i.artifact_id for i in items),
                                phase2_multistep=True)
        decisions = tuple({"decision": "refreshed", "validation_tool_call_id": o["source_tool_call_id"]}
                          for o in evidence.content["observations"])
        sources = execute_source_steps(store=store, gateway=gateway, trace=trace, task_id=task_id,
                                       plan=plan, evidence_items=items, phase="recovery",
                                       source_decisions=decisions)
        derivations, _ = execute_derivation_steps(store=store, trace=trace, task_id=task_id,
                                                  plan=plan, source_receipts=sources, phase="recovery")
        action = plan_action_step(store=store, task_id=task_id, plan=plan,
                                  source_receipts=sources, derivation_receipts=derivations, phase="recovery")

        def execute_new(_plan, tool_name, arguments):
            call = gateway.call(agent_id="executor", step_id="full_restart.execute_plan",
                                tool_name=tool_name, arguments=arguments,
                                operation_id=f"{task_id}:full_restart.execute_plan:{tool_name}")
            if call.effect.error is not None or not call.effect.state_changed:
                raise RecoveryBlockedError("full_restart_tool_failed_or_did_not_change_state")
            return call

        receipt, message = LLMExecutor().run(store, gateway, self.workflow.llm, trace,
                                             action_handler=execute_new, plan_step=action)
        record_action_step(store=store, trace=trace, task_id=task_id, step=action,
                           receipt=receipt, phase="recovery")
        replay_id = receipt.content.get("tool_call_id")
        reconciliation = Reconciliation("replayed" if replay_id else "no_action", "full_workflow_restarted",
                                        writes[0].tool_call_id if len(writes) == 1 else None, replay_id)
        return evidence, plan, receipt, message, reconciliation
