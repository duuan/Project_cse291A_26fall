"""One Phase 2 step-aware attempt for matched restart/verification baselines.

This opt-in path leaves the Phase 1 workflow and verifier behavior unchanged.
The existing verifier still checks the two original handoffs. A later step
fault is therefore outside its coverage and is recorded as such.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from .agents import LLMExecutor, LLMPlanner, LLMResearcher
from .artifact_store import ArtifactStore
from .faults import FaultInjector, FaultSpec, FaultType
from .models import WorkflowRunResult
from .phase2_steps import (CONFIRMATION_READ_TOOLS, confirm_write_step,
                           execute_derivation_steps, execute_source_steps,
                           plan_action_step, record_action_step, record_evidence_items,
                           select_step_fault_target)
from .tool_gateway import ToolGateway
from .trace import TraceRecorder
from .workflow import ArtifactHandoffVerifier, LLMMultiAgentWorkflow


def run_step_attempt(
    *, workflow: LLMMultiAgentWorkflow, task_id: str,
    fault_spec: FaultSpec | None = None,
    verifier: ArtifactHandoffVerifier | None = None,
    trace_path: Path | None = None,
    before_run: Callable[[Any], None] | None = None,
    before_scoring: Callable[[Any], None] | None = None,
) -> WorkflowRunResult:
    """Run one original Banking task with explicit source, value, and action steps."""

    if fault_spec is not None and fault_spec.target_logical_id not in {
        "execution_plan_step", "task_evidence",
    }:
        raise ValueError("phase2_step_attempt_requires_evidence_or_step_fault")
    step_fault = fault_spec is not None and fault_spec.target_logical_id == "execution_plan_step"
    if step_fault:
        payload = fault_spec.payload or {}
        if (fault_spec.fault_type is not FaultType.INCORRECT_INTERMEDIATE_RESULT
                or payload.get("path") != "value" or "value" not in payload
                or bool(payload.get("step_id")) == bool(payload.get("output_argument"))):
            raise ValueError("phase2_step_fault_requires_one_selector_and_value_path")

    run_id = f"phase2_step_{uuid4().hex[:12]}"
    with TraceRecorder(run_id, trace_path) as trace:
        trace.emit("run_started", task_id=task_id, workflow="phase2_step_attempt",
                   condition="faulty" if fault_spec is not None else "clean",
                   fault_spec=fault_spec)
        context = workflow.adapter.create_context(task_id)
        store = ArtifactStore(trace)
        permissions = workflow._permissions()
        permissions["executor"].update(CONFIRMATION_READ_TOOLS)
        permissions["executor"].update(workflow._permissions()["researcher"])
        gateway = ToolGateway(context.runtime, context.environment, trace, permissions)
        if before_run is not None:
            before_edit = gateway.snapshot("before_external_edit")
            before_run(context.environment)
            after_edit = gateway.snapshot("after_external_edit")
            trace.emit("external_edit_applied", phase="before_run",
                       pre_state_hash=before_edit.state_hash,
                       post_state_hash=after_edit.state_hash)
        pre = gateway.snapshot("workflow_start")
        injector = FaultInjector(fault_spec, trace) if fault_spec is not None else None
        evidence = LLMResearcher().run(task_id, context.task.PROMPT, store, gateway,
                                       workflow.llm, trace)
        if injector is not None and not step_fault:
            evidence = injector.apply_after_write(store, evidence)
        items = record_evidence_items(store, evidence, trace)
        if verifier is not None:
            decision = verifier.verify(artifact=evidence, task_id=task_id,
                                       user_prompt=context.task.PROMPT, store=store,
                                       llm=workflow.llm, trace=trace)
            if not decision.accepted:
                receipt, message = workflow._verifier_rejection_receipt(
                    task_id=task_id, rejected_artifact=evidence, decision=decision,
                    store=store, trace=trace)
                return workflow._finalize_llm_run(
                    run_id=run_id, task_id=task_id, context=context, store=store,
                    gateway=gateway, trace=trace, pre_state_hash=pre.state_hash,
                    evidence=evidence, plan=None, receipt=receipt, final_message=message,
                    fault_injector=injector,
                    termination_reason="verifier_rejected_task_evidence",
                    before_scoring=before_scoring)
        plan = LLMPlanner().run(
            store, gateway, workflow.llm, trace,
            evidence_item_artifact_ids=tuple(item.artifact_id for item in items),
            phase2_multistep=True,
        )
        if verifier is not None:
            decision = verifier.verify(artifact=plan, task_id=task_id,
                                       user_prompt=context.task.PROMPT, store=store,
                                       llm=workflow.llm, trace=trace)
            if not decision.accepted:
                receipt, message = workflow._verifier_rejection_receipt(
                    task_id=task_id, rejected_artifact=plan, decision=decision,
                    store=store, trace=trace)
                return workflow._finalize_llm_run(
                    run_id=run_id, task_id=task_id, context=context, store=store,
                    gateway=gateway, trace=trace, pre_state_hash=pre.state_hash,
                    evidence=evidence, plan=plan, receipt=receipt, final_message=message,
                    fault_injector=injector,
                    termination_reason="verifier_rejected_execution_plan",
                    before_scoring=before_scoring)
        step_id = (select_step_fault_target(plan, fault_spec.payload or {})
                   if step_fault else None)
        source_receipts = execute_source_steps(
            store=store, gateway=gateway, trace=trace, task_id=task_id,
            plan=plan, evidence_items=items, phase="initial")
        derivation_receipts, derived_arguments = execute_derivation_steps(
            store=store, trace=trace, task_id=task_id, plan=plan,
            source_receipts=source_receipts, phase="initial",
            fault_injector=injector if step_fault else None, fault_step_id=step_id,
            allow_derived_argument_mismatch=step_fault)
        if injector is not None and len(injector.records) != 1:
            raise ValueError("phase2_step_fault_was_not_injected_once")
        action_step = plan_action_step(
            store=store, task_id=task_id, plan=plan,
            source_receipts=source_receipts, derivation_receipts=derivation_receipts,
            phase="initial", allow_corrupted_handoff=step_fault,
            derived_arguments=derived_arguments if step_fault else None)
        receipt, message = LLMExecutor().run(store, gateway, workflow.llm, trace,
                                             plan_step=action_step)
        record_action_step(store=store, trace=trace, task_id=task_id,
                           step=action_step, receipt=receipt, phase="initial")
        confirm_write_step(store=store, gateway=gateway, trace=trace,
                           task_id=task_id, action_receipt=receipt, phase="initial")
        return workflow._finalize_llm_run(
            run_id=run_id, task_id=task_id, context=context, store=store,
            gateway=gateway, trace=trace, pre_state_hash=pre.state_hash,
            evidence=evidence, plan=plan, receipt=receipt, final_message=message,
            fault_injector=injector, termination_reason="completed",
            before_scoring=before_scoring)
