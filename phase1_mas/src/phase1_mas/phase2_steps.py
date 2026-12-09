"""Step-level provenance for the eight original Banking tasks in Phase 2.

The task oracle is never used to construct these steps. Read items come from
the Researcher's actual tool calls; confirmation plans come from the actual
Executor write. A read-back is a measurement, not permission for a new write.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

from .artifact_store import ArtifactStore
from .faults import FaultInjector
from .models import Artifact, ToolEffect, canonical_json, stable_hash, to_jsonable
from .phase2_dependencies import (bind_evidence_value, plan_facts,
                                 record_step_dependencies, step_evidence_reads)
from .tool_gateway import ToolGateway
from .trace import TraceRecorder


CONFIRMATION_READ_TOOLS = frozenset({
    "get_most_recent_transactions", "get_scheduled_transactions", "get_user_info",
})
READ_BACK_BY_WRITE = {
    "send_money": "get_most_recent_transactions",
    "schedule_transaction": "get_scheduled_transactions",
    "update_scheduled_transaction": "get_scheduled_transactions",
    "update_user_info": "get_user_info",
}


def select_step_fault_target(plan: Artifact, payload: dict[str, Any]) -> str:
    """Resolve one literal/evidence read by output role or an explicit step ID."""

    step_id = payload.get("step_id")
    output_argument = payload.get("output_argument")
    if (payload.get("path") != "value" or "value" not in payload
            or (isinstance(step_id, str) and bool(step_id))
            == (isinstance(output_argument, str) and bool(output_argument))):
        raise ValueError("phase2_step_fault_requires_one_selector_and_value_path")
    steps = plan.content.get("steps") if isinstance(plan.content, dict) else None
    if not isinstance(steps, list):
        raise ValueError("phase2_step_fault_plan_steps_missing")
    matches = [step for step in steps if isinstance(step, dict)
               and step.get("step_kind") == "derive"
               and ((step.get("id") == step_id) if step_id else
                    (step.get("output_argument") == output_argument))]
    if len(matches) != 1 or matches[0].get("op") not in {"literal", "evidence"}:
        raise ValueError("phase2_step_fault_target_missing_ambiguous_or_not_literal")
    selected = matches[0].get("id")
    if not isinstance(selected, str) or not selected:
        raise ValueError("phase2_step_fault_target_id_invalid")
    return selected


def _derivation_signature(
    definition: dict[str, Any], source_ids: tuple[str | None, ...],
    input_signatures: dict[str, str],
) -> str | None:
    """Identify a calculation by its operation, inputs and exact source lineage."""

    operation = definition.get("op")
    if operation in {"literal", "evidence"}:
        indices = definition.get("source_indices")
        if indices is None:
            indices = list(range(len(source_ids)))
        if (not isinstance(indices, list)
                or any(not isinstance(i, int) or isinstance(i, bool)
                       or i < 0 or i >= len(source_ids) or source_ids[i] is None for i in indices)
                or "value" not in definition):
            return None
        return canonical_json({"op": operation, "value": definition["value"],
                               "output_argument": definition.get("output_argument"),
                               "evidence_logical_id": definition.get("evidence_logical_id"),
                               "sources": [source_ids[i] for i in indices]})
    if operation not in {"copy", "add", "subtract", "multiply", "divide"}:
        return None
    inputs = definition.get("inputs")
    if (not isinstance(inputs, list)
            or any(not isinstance(row, dict) or set(row) != {"ref"}
                   or row["ref"] not in input_signatures for row in inputs)):
        return None
    return canonical_json({"op": operation,
                           "output_argument": definition.get("output_argument"),
                           "inputs": [input_signatures[row["ref"]] for row in inputs]})


def execute_derivation_steps(
    *, store: ArtifactStore, trace: TraceRecorder, task_id: str,
    plan: Artifact, source_receipts: tuple[Artifact, ...], phase: str,
    allow_corrupted_handoff: bool = False,
    previous_receipts: tuple[Artifact, ...] = (),
    previous_source_receipts: tuple[Artifact, ...] = (),
    fault_injector: FaultInjector | None = None,
    fault_step_id: str | None = None,
    allow_derived_argument_mismatch: bool = False,
    scheduled_recompute_step_ids: frozenset[str] | None = None,
    active_output_arguments: frozenset[str] | None = None,
) -> tuple[tuple[Artifact, ...], dict[str, Any]]:
    """Resolve value and arithmetic steps, retaining validated prior results."""

    steps = plan.content.get("steps")
    start = len(source_receipts)
    if not isinstance(steps, list) or not steps or steps[-1].get("step_kind") != "action":
        raise ValueError("phase2_derivation_plan_missing")
    definitions = steps[start:-1]
    if allow_corrupted_handoff:
        # The handoff fault changed the final action without changing its
        # derivation. Preserve the faulty attempt as an observable action;
        # recovery will reconstruct and check a fresh, consistent plan.
        definitions = [
            {"step_index": start + index, "step_kind": "derive",
             "id": f"faulted_arg_{key}", "op": "literal", "value": value,
             "output_argument": key}
            for index, (key, value) in enumerate(plan.content["arguments"].items())
        ]
    values: dict[str, Any] = {}
    receipts: list[Artifact] = []
    arguments: dict[str, Any] = {}
    artifact_by_id = {artifact.artifact_id: artifact for artifact in store.all_artifacts()}
    previous_by_id = {row.content.get("step_id"): row for row in previous_receipts}
    previous_source_ids = tuple(receipt.artifact_id for receipt in previous_source_receipts)
    current_source_ids = tuple(
        receipt.content.get("retained_from_receipt_artifact_id")
        for receipt in source_receipts
    )
    previous_signatures: dict[str, str] = {}
    previous_by_signature: dict[str, list[Artifact]] = {}
    for prior in previous_receipts:
        prior_step = artifact_by_id.get(prior.content.get("plan_step_artifact_id"))
        if prior_step is None or not isinstance(prior_step.content, dict):
            continue
        signature = _derivation_signature(prior_step.content, previous_source_ids,
                                          previous_signatures)
        prior_id = prior.content.get("step_id")
        if signature is not None and isinstance(prior_id, str):
            previous_signatures[prior_id] = signature
            previous_by_signature.setdefault(signature, []).append(prior)
    current_signatures: dict[str, str] = {}
    used_previous_ids: set[str] = set()
    retained_step_ids: set[str] = set()
    for index, definition in enumerate(definitions, start=start):
        if (not isinstance(definition, dict)
                or definition.get("step_kind") != "derive"
                or definition.get("step_index") != index):
            raise ValueError("phase2_derivation_step_invalid")
        definition = bind_evidence_value(store, plan, definition)
        step_id = definition.get("id")
        operation = definition.get("op")
        if not isinstance(step_id, str) or not step_id or step_id in values:
            raise ValueError("phase2_derivation_step_id_invalid")
        if operation not in {"literal", "evidence", "copy", "add", "subtract", "multiply", "divide"}:
            raise ValueError("phase2_derivation_operation_invalid")
        inputs = definition.get("inputs", [])
        if not isinstance(inputs, list):
            raise ValueError("phase2_derivation_inputs_invalid")
        dependencies = []
        resolved = []
        input_step_ids = []
        for input_row in inputs:
            if not isinstance(input_row, dict) or set(input_row) != {"ref"}:
                raise ValueError("phase2_derivation_input_reference_invalid")
            reference = input_row["ref"]
            if reference not in values:
                raise ValueError("phase2_derivation_forward_or_missing_reference")
            resolved.append(values[reference])
            input_step_ids.append(reference)
            dependencies.append(next(receipt.artifact_id for receipt in receipts
                                     if receipt.content["step_id"] == reference))
        source_indices = definition.get("source_indices")
        if operation in {"literal", "evidence"}:
            if source_indices is None:
                source_indices = list(range(len(source_receipts)))
            if (not isinstance(source_indices, list)
                    or any(not isinstance(i, int) or isinstance(i, bool)
                           or i < 0 or i >= len(source_receipts) for i in source_indices)
                    or len(set(source_indices)) != len(source_indices)):
                raise ValueError("phase2_literal_source_indices_invalid")
        elif source_indices not in (None, []):
            raise ValueError("phase2_nonliteral_cannot_claim_direct_source")

        evidence_ids, control_ids, precision = step_evidence_reads(
            store, plan, definition, f"executor.derive_{phase}_{index}")

        signature = _derivation_signature(definition, current_source_ids,
                                          current_signatures)
        if signature is not None:
            current_signatures[step_id] = signature
        candidates = [prior for prior in previous_by_signature.get(signature, ())
                      if prior.artifact_id not in used_previous_ids] if signature is not None else []
        exact = [prior for prior in candidates if prior.content.get("step_id") == step_id]
        previous = (exact[0] if len(exact) == 1 else
                    candidates[0] if len(candidates) == 1 else None)
        if operation in {"literal", "evidence"}:
            # A source-free constant can be retained after a handoff repair,
            # but a changed source forces a conservative recomputation in
            # case the Planner omitted a real source relationship.
            source_valid = (all(source_receipts[i].content.get("disposition") == "retained"
                                for i in source_indices) if source_indices
                            else all(receipt.content.get("disposition") != "refreshed"
                                     for receipt in source_receipts))
        else:
            source_valid = all(ref in retained_step_ids for ref in input_step_ids)
        retain = phase == "recovery" and previous is not None and source_valid
        if scheduled_recompute_step_ids is not None:
            if phase != "recovery":
                raise ValueError("phase2_subgraph_schedule_requires_recovery")
            previous = previous_by_id.get(step_id)
            retain = step_id not in scheduled_recompute_step_ids
            if retain:
                prior_step = artifact_by_id.get(previous.content.get("plan_step_artifact_id")) if previous else None
                if prior_step is None or any(ref not in retained_step_ids for ref in input_step_ids):
                    raise ValueError("phase2_subgraph_boundary_not_validated")
                # Bindings change version, but an unaffected node must keep
                # its operation, value and graph structure. The scheduler has
                # independently checked all its evidence/control reads.
                keys = ("id", "op", "inputs", "output_argument", "source_indices", "value")
                if any(prior_step.content.get(key) != definition.get(key) for key in keys):
                    raise ValueError("phase2_subgraph_unaffected_definition_changed")
        if retain:
            used_previous_ids.add(previous.artifact_id)
            consumed_previous = store.read(
                "execution_step_receipt",
                consumer_step_id=f"executor.derive_{phase}_{index}",
                version=previous.version,
            )
            if consumed_previous.artifact_id != previous.artifact_id:
                raise ValueError("phase2_retained_derivation_version_mismatch")
        if operation in {"literal", "evidence"}:
            if inputs or "value" not in definition:
                raise ValueError("phase2_literal_step_invalid")
            value = previous.content["value"] if retain else definition["value"]
        elif operation == "copy":
            if len(resolved) != 1:
                raise ValueError("phase2_copy_requires_one_input")
            value = previous.content["value"] if retain else resolved[0]
        else:
            if len(resolved) != 2:
                raise ValueError("phase2_arithmetic_requires_two_inputs")
            if retain:
                value = previous.content["value"]
            else:
                try:
                    left, right = (Decimal(str(item)) for item in resolved)
                except InvalidOperation as error:
                    raise ValueError("phase2_arithmetic_input_not_numeric") from error
                if operation == "add":
                    number = left + right
                elif operation == "subtract":
                    number = left - right
                elif operation == "multiply":
                    number = left * right
                else:
                    if right == 0:
                        raise ValueError("phase2_division_by_zero")
                    number = left / right
                value = int(number) if number == number.to_integral_value() else float(number)
        output_argument = definition.get("output_argument")
        if output_argument is not None:
            if not isinstance(output_argument, str) or output_argument in arguments:
                raise ValueError("phase2_output_argument_duplicate_or_invalid")
            if active_output_arguments is None or output_argument in active_output_arguments:
                arguments[output_argument] = value
        literal_source_parents = (tuple(source_receipts[i].artifact_id for i in source_indices)
                                  if operation in {"literal", "evidence"} else ())
        step = store.write(
            "execution_plan_step",
            {"task_id": task_id, "phase": phase, **definition},
            producer_step_id="planner.plan_derivation_step",
            parent_node_ids=(plan.artifact_id, *dependencies, *literal_source_parents),
        )
        if fault_injector is not None and step_id == fault_step_id:
            if operation not in {"literal", "evidence"} or phase != "initial":
                raise ValueError("phase2_step_fault_requires_initial_literal")
            step = fault_injector.apply_after_write(store, step)
        consumed = store.read("execution_plan_step", consumer_step_id=f"executor.derive_{phase}_{index}",
                              version=step.version)
        if consumed.artifact_id != step.artifact_id:
            raise ValueError("phase2_derivation_version_mismatch")
        if fault_injector is not None and step_id == fault_step_id:
            value = consumed.content["value"]
            if output_argument is not None:
                arguments[output_argument] = value
        receipt = store.write(
            "execution_step_receipt",
            {"task_id": task_id, "phase": phase, "step_kind": "derive",
             "plan_step_artifact_id": step.artifact_id, "step_id": step_id,
             "value": value, "disposition": "retained" if retain else "recomputed",
             "execution_performed": not retain,
             "retained_from_receipt_artifact_id": (previous.artifact_id if retain else None)},
            producer_step_id=f"executor.derive_{phase}_{index}",
            parent_node_ids=(step.artifact_id, *dependencies,
                             *((previous.artifact_id,) if retain else ())),
        )
        trace.emit("phase2_derivation_step_executed", task_id=task_id, phase=phase,
                   step_id=step_id, plan_step_artifact_id=step.artifact_id,
                   receipt_artifact_id=receipt.artifact_id,
                   disposition="retained" if retain else "recomputed")
        record_step_dependencies(
            store=store, plan=plan, step=step, receipt=receipt, phase=phase,
            evidence_ids=evidence_ids, control_ids=control_ids,
            input_ids=tuple(dependencies) + ((previous.artifact_id,) if retain else ()),
            precision=precision,
        )
        values[step_id] = value
        receipts.append(receipt)
        if retain:
            retained_step_ids.add(step_id)
    if not allow_derived_argument_mismatch and arguments != plan.content.get("arguments"):
        raise ValueError("phase2_derived_arguments_do_not_match_plan")
    return tuple(receipts), arguments


def execute_source_steps(
    *, store: ArtifactStore, gateway: ToolGateway, trace: TraceRecorder,
    task_id: str, plan: Artifact, evidence_items: tuple[Artifact, ...], phase: str,
    previous_receipts: tuple[Artifact, ...] = (),
    invalidated_artifact_ids: frozenset[str] = frozenset(),
    source_decisions: tuple[dict[str, Any], ...] = (),
) -> tuple[Artifact, ...]:
    """Resolve one read-only plan step per recorded Researcher observation.

    These are explicit Phase 2 steps, not an inferred task oracle. The request
    comes from the original source call, so a corrupt evidence value cannot
    silently change which source is read. Initial steps perform Executor tool
    reads; recovery steps retain validated results or use the refresh read
    already made while rebuilding evidence. A mismatch is recorded for
    analysis; this function does not add a runtime verification policy.
    """

    if plan.logical_id != "execution_plan":
        raise ValueError("phase2_source_steps_require_execution_plan")
    declared_steps = plan.content.get("steps")
    if (not isinstance(declared_steps, list)
            or len(declared_steps) < len(evidence_items) + 1):
        raise ValueError("phase2_plan_step_count_invalid")
    if phase == "recovery" and len(source_decisions) != len(evidence_items):
        raise ValueError("phase2_recovery_source_decisions_missing")
    receipts: list[Artifact] = []
    for index, item in enumerate(evidence_items):
        if declared_steps[index] != {
            "step_index": index, "step_kind": "source_read",
            "evidence_item_artifact_id": item.artifact_id,
        }:
            raise ValueError("phase2_source_step_reference_invalid")
        if item.artifact_id not in plan.parent_node_ids:
            raise ValueError("phase2_plan_missing_evidence_item_dependency")
        source_id = item.content.get("source_tool_call_id")
        source = next((effect for effect in gateway.effects
                       if effect.tool_call_id == source_id and effect.agent_id == "researcher"), None)
        if source is None or source.error is not None or source.write_set:
            raise ValueError("phase2_source_call_invalid")
        step = store.write(
            "execution_plan_step",
            {"task_id": task_id, "phase": phase, "step_index": index,
             "step_kind": "source_read", "tool_name": source.tool_name,
             "arguments": source.arguments, "source_tool_call_id": source_id,
             "plan_artifact_id": plan.artifact_id},
            producer_step_id="planner.plan_source_step",
            # The source read is determined by its exact evidence item and
            # producer call. A change only to the action portion of the plan
            # must not invalidate this independent source step.
            parent_node_ids=(item.artifact_id, source_id),
        )
        consumed_step = store.read(
            "execution_plan_step", consumer_step_id=f"executor.source_{phase}_{index}",
            version=step.version,
        )
        retained_from: Artifact | None = None
        if phase == "initial":
            execution = gateway.call(
                agent_id="executor", step_id=f"executor.source_{phase}_{index}",
                tool_name=consumed_step.content["tool_name"],
                arguments=consumed_step.content["arguments"],
                operation_id=f"{task_id}:executor.source:{phase}:{index}:{step.artifact_id}",
            )
            effect = execution.effect
            disposition = "executed"
        else:
            decision = source_decisions[index]
            validation_id = decision.get("validation_tool_call_id")
            effect = next((row for row in gateway.effects
                           if row.tool_call_id == validation_id and row.agent_id == "researcher"), None)
            if (effect is None or effect.error is not None or effect.write_set
                    or effect.tool_name != source.tool_name
                    or effect.arguments != source.arguments):
                raise ValueError("phase2_recovery_validation_call_invalid")
            previous = previous_receipts[index] if index < len(previous_receipts) else None
            if (decision.get("decision") == "retained" and previous is not None
                    and previous.artifact_id not in invalidated_artifact_ids
                    and previous.content.get("result_hash") == stable_hash(item.content.get("result"))):
                retained_from = previous
                disposition = "retained"
            else:
                disposition = ("refreshed" if decision.get("decision") == "refreshed"
                               else "revalidated")
            if decision.get("decision") not in {"retained", "refreshed"}:
                raise ValueError("phase2_recovery_source_decision_invalid")
        result_hash = (retained_from.content["result_hash"] if retained_from is not None
                       else stable_hash(effect.result))
        parents = (step.artifact_id, effect.tool_call_id)
        if retained_from is not None:
            parents += (retained_from.artifact_id,)
        receipt = store.write(
            "execution_step_receipt",
            {"task_id": task_id, "phase": phase, "step_kind": "source_read",
             "plan_step_artifact_id": step.artifact_id,
             "tool_call_id": effect.tool_call_id,
             "result_hash": result_hash,
             "matches_evidence": result_hash == stable_hash(item.content.get("result")),
             "disposition": disposition,
             "retained_from_receipt_artifact_id": (retained_from.artifact_id
                                                   if retained_from is not None else None)},
            producer_step_id=f"executor.source_{phase}_{index}",
            parent_node_ids=parents,
        )
        trace.emit("phase2_plan_step_resolved", task_id=task_id, phase=phase,
                   step_kind="source_read", plan_step_artifact_id=step.artifact_id,
                   receipt_artifact_id=receipt.artifact_id, disposition=disposition)
        record_step_dependencies(
            store=store, plan=plan, step=step, receipt=receipt, phase=phase,
            input_ids=(item.artifact_id,) + ((retained_from.artifact_id,) if retained_from else ()),
            output_ids=(effect.tool_call_id,), precision="observation_request",
        )
        receipts.append(receipt)
    return tuple(receipts)


def plan_action_step(
    *, store: ArtifactStore, task_id: str, plan: Artifact,
    source_receipts: tuple[Artifact, ...], phase: str,
    derivation_receipts: tuple[Artifact, ...] = (),
    allow_corrupted_handoff: bool = False,
    derived_arguments: dict[str, Any] | None = None,
) -> Artifact:
    """Commit the action step before Executor decides whether to run it."""

    declared = plan.content.get("steps")
    expected = {"step_index": len(source_receipts) + len(derivation_receipts), "step_kind": "action",
                "tool_name": plan.content.get("tool_name"),
                "arguments": plan.content.get("arguments")}
    if (not allow_corrupted_handoff
            and (not isinstance(declared, list) or declared[-1] != expected)):
        raise ValueError("phase2_action_step_reference_invalid")

    action_arguments = (derived_arguments if derived_arguments is not None
                        else plan.content.get("arguments"))
    # Keep historical provenance edges intact. The impact graph below uses
    # only argument-producing results plus declared/conservative control reads.
    artifacts = {a.artifact_id: a for a in store.all_artifacts()}
    argument_receipts = tuple(
        item.artifact_id for item in derivation_receipts
        if item.content.get("plan_step_artifact_id") in artifacts
        and artifacts[item.content["plan_step_artifact_id"]].content.get("output_argument") in action_arguments
    )
    facts = plan_facts(store, plan)
    controls = plan.content.get("control_evidence_refs", list(facts))
    _, control_ids, _ = step_evidence_reads(
        store, plan, {"evidence_refs": [], "control_evidence_refs": controls},
        "executor.execute_plan")
    return store.write(
        "execution_plan_step",
        {"task_id": task_id, "phase": phase,
         "step_index": len(source_receipts) + len(derivation_receipts),
         "step_kind": "action", "tool_name": plan.content.get("tool_name"),
         "arguments": action_arguments, "plan_artifact_id": plan.artifact_id,
         "dependency_input_ids": list(argument_receipts or (item.artifact_id for item in source_receipts)),
         "control_evidence_refs": list(control_ids),
         "dependency_precision": ("model_declared_control" if "control_evidence_refs" in plan.content
                                  else "conservative_control")},
        producer_step_id="planner.plan_action_step",
        parent_node_ids=(plan.artifact_id,
                         *(item.artifact_id for item in source_receipts),
                         *(item.artifact_id for item in derivation_receipts)),
    )


def record_action_step(
    *, store: ArtifactStore, trace: TraceRecorder, task_id: str,
    step: Artifact, receipt: Artifact, phase: str,
) -> Artifact:
    """Pair one planned action step with the Executor's actual decision."""

    tool_call_id = receipt.content.get("tool_call_id")
    parents = (step.artifact_id, receipt.artifact_id)
    if tool_call_id is not None:
        parents += (tool_call_id,)
    step_receipt = store.write(
        "execution_step_receipt",
        {"task_id": task_id, "phase": phase, "step_kind": "action",
         "plan_step_artifact_id": step.artifact_id,
         "execution_receipt_artifact_id": receipt.artifact_id,
         "tool_call_id": tool_call_id},
        producer_step_id="executor.execute_action_step", parent_node_ids=parents,
    )
    trace.emit("phase2_plan_step_executed", task_id=task_id, phase=phase,
               step_kind="action", plan_step_artifact_id=step.artifact_id,
               receipt_artifact_id=step_receipt.artifact_id)
    plan = next((a for a in store.all_artifacts()
                 if a.logical_id == "execution_plan" and a.artifact_id in step.parent_node_ids), None)
    if plan is not None:
        record_step_dependencies(
            store=store, plan=plan, step=step, receipt=step_receipt, phase=phase,
            control_ids=tuple(step.content.get("control_evidence_refs", ())),
            input_ids=tuple(step.content.get("dependency_input_ids", ())),
            output_ids=(receipt.artifact_id,) + ((tool_call_id,) if tool_call_id else ()),
            precision=step.content.get("dependency_precision", "conservative_control"),
            executor_step_id=receipt.producer_step_id,
        )
    return step_receipt


def affected_artifact_ids(store: ArtifactStore, faulty_artifact_id: str) -> tuple[str, ...]:
    """Follow exact recorded parent edges, without assuming chronological order."""

    children: dict[str, set[str]] = {}
    for edge in store.dependency_edges():
        children.setdefault(edge["from"], set()).add(edge["to"])
    seen: set[str] = set()
    pending = [faulty_artifact_id]
    while pending:
        for child in children.get(pending.pop(), ()):
            if child not in seen:
                seen.add(child)
                pending.append(child)
    return tuple(sorted(seen))


def record_evidence_items(store: ArtifactStore, evidence: Artifact, trace: TraceRecorder) -> tuple[Artifact, ...]:
    """Materialize each recorded Researcher observation as its own versioned node."""

    content = evidence.content
    if evidence.logical_id != "task_evidence" or not isinstance(content, dict):
        raise ValueError("phase2_evidence_item_requires_task_evidence")
    observations = content.get("observations")
    if not isinstance(observations, list):
        raise ValueError("phase2_evidence_observations_missing")
    items: list[Artifact] = []
    repair = (content.get("_evidence_repair")
              if evidence.producer_step_id == "recovery.repair_evidence_from_report" else None)
    producer = None
    if repair is None:
        producer = next((artifact for artifact in store.all_artifacts()
                         if artifact.artifact_id in evidence.parent_node_ids
                         and artifact.logical_id == "task_evidence"
                         and artifact.producer_step_id == "researcher.collect_evidence"), None)
        if producer is None:
            producer = next((artifact for artifact in store.all_artifacts()
                             if artifact.logical_id == "task_evidence"
                             and artifact.producer_step_id == "researcher.collect_evidence"
                             and artifact.content.get("task_id") == content.get("task_id")), None)
    for index, observation in enumerate(observations):
        if not isinstance(observation, dict):
            raise ValueError("phase2_evidence_observation_invalid")
        source = observation.get("source_tool_call_id")
        if not isinstance(source, str):
            raise ValueError("phase2_evidence_source_reference_missing")
        direct_source_dependency = source in evidence.parent_node_ids
        same_as_producer = (
            producer is not None
            and index < len(producer.content.get("observations", []))
            and observation == producer.content["observations"][index]
            and source in producer.parent_node_ids
        )
        if repair is not None:
            # This is a field-repaired view, not a historical producer copy
            # or necessarily the entire fresh collection returned by a tool.
            direct_source_dependency = False
            parents = (evidence.artifact_id,)
        elif same_as_producer:
            parents = (producer.artifact_id, source)
            direct_source_dependency = True
        elif direct_source_dependency:
            # A refreshed source call supports the item directly. Its value
            # does not inherit a prior handoff fault through the repaired
            # aggregate evidence artifact.
            parents = (source,)
        else:
            parents = (evidence.artifact_id,)
        item = store.write(
            "task_evidence_item",
            {"task_id": content.get("task_id"), "index": index,
             "tool_name": observation.get("tool_name"),
             "arguments": observation.get("arguments"),
             "result": observation.get("result"),
             "source_tool_call_id": source,
             "direct_source_dependency": direct_source_dependency},
            producer_step_id="phase2.record_evidence_item",
            # A handoff-corrupted version depends on the faulty artifact, but
            # its changed value must not claim direct support from the old
            # source tool result merely because it copied that call ID.
            parent_node_ids=parents,
        )
        items.append(item)
        trace.emit("phase2_evidence_item_recorded", evidence_artifact_id=evidence.artifact_id,
                   item_artifact_id=item.artifact_id, source_tool_call_id=source,
                   direct_source_dependency=direct_source_dependency)
    return tuple(items)


def _write_effect(gateway: ToolGateway, receipt: Artifact) -> ToolEffect | None:
    if receipt.logical_id != "execution_receipt" or not isinstance(receipt.content, dict):
        raise ValueError("phase2_confirmation_requires_execution_receipt")
    tool_call_id = receipt.content.get("tool_call_id")
    if tool_call_id is None:
        return None
    if tool_call_id not in receipt.parent_node_ids:
        raise ValueError("phase2_receipt_tool_dependency_missing")
    effect = next((row for row in gateway.effects if row.tool_call_id == tool_call_id), None)
    if effect is None or effect.agent_id != "executor":
        raise ValueError("phase2_receipt_executor_effect_missing")
    return effect


def _observed_write(effect: ToolEffect, result: Any, gateway: ToolGateway) -> tuple[bool | None, str, int | None]:
    """Check only the fields written by this call; do not use hidden task truth."""

    actual = to_jsonable(result)
    if effect.tool_name == "update_user_info":
        if not isinstance(actual, dict):
            return False, "user_info_readback_invalid", None
        fields = {key: value for key, value in effect.arguments.items() if value is not None}
        return all(actual.get(key) == value for key, value in fields.items()), "updated_fields_read_back", None

    record = next((row for row in gateway.operation_records
                   if row.tool_call_id == effect.tool_call_id), None)
    row_id = record.transaction_id if record is not None else None
    if row_id is None or not isinstance(actual, list):
        return None, "transaction_identity_or_readback_missing", row_id
    matched = [row for row in actual if isinstance(row, dict) and row.get("id") == row_id]
    if len(matched) != 1:
        return False, "written_transaction_not_in_readback", row_id
    fields = {key: value for key, value in effect.arguments.items() if key != "id" and value is not None}
    return all(matched[0].get(key) == value for key, value in fields.items()), "written_fields_read_back", row_id


def confirm_write_step(
    *, store: ArtifactStore, gateway: ToolGateway, trace: TraceRecorder,
    task_id: str, action_receipt: Artifact, phase: str,
) -> Artifact | None:
    """Create a separate read-only Executor step after an actual Banking write.

    Password changes have no permitted password read-back tool. We record that
    limit explicitly rather than reading a private field or declaring success.
    """

    effect = _write_effect(gateway, action_receipt)
    if effect is None or effect.error is not None or not effect.write_set or not effect.state_changed:
        return None
    read_tool = READ_BACK_BY_WRITE.get(effect.tool_name)
    if read_tool is None:
        trace.emit("phase2_confirmation_unavailable", task_id=task_id, phase=phase,
                   action_receipt_artifact_id=action_receipt.artifact_id,
                   writer_tool_call_id=effect.tool_call_id,
                   reason="no_permitted_readback_for_write_tool")
        return None
    arguments = {"n": 100} if read_tool == "get_most_recent_transactions" else {}
    plan = store.write(
        "execution_plan_step",
        {"task_id": task_id, "step_kind": "post_write_confirmation", "phase": phase,
         "tool_name": read_tool, "arguments": arguments,
         "action_receipt_artifact_id": action_receipt.artifact_id},
        producer_step_id="phase2.plan_confirmation",
        parent_node_ids=(action_receipt.artifact_id, effect.tool_call_id),
    )
    call = gateway.call(
        agent_id="executor", step_id=f"executor.confirm_{phase}",
        tool_name=read_tool, arguments=arguments,
        operation_id=f"{task_id}:executor.confirm:{phase}:{action_receipt.artifact_id}",
    )
    if call.effect.error is not None or call.effect.state_changed:
        observed, reason, row_id = False, "readback_failed_or_changed_state", None
    else:
        observed, reason, row_id = _observed_write(effect, call.raw_result, gateway)
    state_keys = sorted(set(effect.write_set).intersection(call.effect.read_set))
    if observed is True and state_keys:
        trace.emit("state_dependency_recorded", writer_tool_call_id=effect.tool_call_id,
                   reader_tool_call_id=call.effect.tool_call_id,
                   state_keys=state_keys, record_id=row_id,
                   plan_step_artifact_id=plan.artifact_id)
    receipt = store.write(
        "execution_step_receipt",
        {"task_id": task_id, "step_kind": "post_write_confirmation", "phase": phase,
         "plan_step_artifact_id": plan.artifact_id,
         "writer_tool_call_id": effect.tool_call_id,
         "reader_tool_call_id": call.effect.tool_call_id,
         "observed_write": observed, "reason": reason,
         "result_hash": stable_hash(call.effect.result)},
        producer_step_id=f"executor.confirm_{phase}",
        parent_node_ids=(plan.artifact_id, action_receipt.artifact_id,
                         effect.tool_call_id, call.effect.tool_call_id),
    )
    trace.emit("phase2_confirmation_recorded", task_id=task_id, phase=phase,
               confirmation_receipt_artifact_id=receipt.artifact_id,
               observed_write=observed, reason=reason)
    container = next((a for a in store.all_artifacts()
                      if a.artifact_id == action_receipt.content.get("plan_artifact_id")), plan)
    record_step_dependencies(
        store=store, plan=container, step=plan, receipt=receipt, phase=phase,
        input_ids=(action_receipt.artifact_id, effect.tool_call_id),
        output_ids=(call.effect.tool_call_id,), precision="state_read_after_write",
    )
    return receipt
