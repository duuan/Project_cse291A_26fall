"""Controller checkpoint of a completed initial Banking attempt, before recovery."""

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

from .artifact_store import ArtifactStore
from .faults import FaultInjector
from .models import Artifact, StateSnapshot, ToolEffect, stable_hash, to_jsonable
from .recovery_notice import FaultNotice
from .tool_gateway import ToolGateway
from .trace import TraceRecorder


@dataclass
class InitialRecoveryAttempt:
    task_id: str
    context: Any
    store: ArtifactStore
    gateway: ToolGateway
    trace: TraceRecorder
    pre: StateSnapshot
    injector: FaultInjector
    original: Artifact
    faulty: Artifact | None
    initial_plan: Artifact | None
    initial_receipt: Artifact | None
    initial_source_receipts: tuple[Artifact, ...]
    initial_derivation_receipts: tuple[Artifact, ...]
    initial_effects: tuple[ToolEffect, ...]
    verifier_receipt: Artifact | None
    verification_enabled: bool
    termination_reason: str
    post_state_hash: str
    fault_notice: FaultNotice | None

    def checkpoint(self) -> dict[str, Any]:
        data = {
            "schema_version": 1, "task_id": self.task_id, "run_id": self.trace.run_id,
            "verification_enabled": self.verification_enabled, "termination_reason": self.termination_reason,
            "pre_state_hash": self.pre.state_hash, "post_state_hash": self.post_state_hash,
            "environment": to_jsonable(self.context.environment),
            "artifacts": to_jsonable(self.store.all_artifacts()), "dependency_edges": self.store.dependency_edges(),
            "tool_gateway": to_jsonable(self.gateway.checkpoint_state()),
            "fault_notice": to_jsonable(self.fault_notice),
            "initial_plan_artifact_id": self.initial_plan.artifact_id if self.initial_plan else None,
            "initial_receipt_artifact_id": self.initial_receipt.artifact_id if self.initial_receipt else None,
            "verifier_receipt_artifact_id": self.verifier_receipt.artifact_id if self.verifier_receipt else None,
            "trace_prefix_hash": stable_hash(self.trace.events), "trace_path": str(self.trace.output_path),
        }
        return {**data, "checkpoint_hash": stable_hash(data)}

    def fork(self, trace: TraceRecorder) -> "InitialRecoveryAttempt":
        if stable_hash(trace.events) != stable_hash(self.trace.events) or trace.run_id != self.trace.run_id:
            raise ValueError("recovery_branch_trace_is_not_the_initial_prefix")
        context = deepcopy(self.context)
        store = self.store.fork(trace)
        gateway = self.gateway.fork(runtime=context.runtime, environment=context.environment, trace=trace)
        injector = FaultInjector(deepcopy(self.injector.spec), trace)
        injector.records = deepcopy(self.injector.records)
        by_id = {a.artifact_id: a for a in store.all_artifacts()}

        def artifact(value):
            return by_id[value.artifact_id] if value is not None else None

        return replace(self, context=context, store=store, gateway=gateway, trace=trace,
                       pre=deepcopy(self.pre), injector=injector, original=artifact(self.original),
                       faulty=artifact(self.faulty), initial_plan=artifact(self.initial_plan),
                       initial_receipt=artifact(self.initial_receipt), verifier_receipt=artifact(self.verifier_receipt),
                       initial_source_receipts=tuple(artifact(a) for a in self.initial_source_receipts),
                       initial_derivation_receipts=tuple(artifact(a) for a in self.initial_derivation_receipts),
                       initial_effects=tuple(gateway.effects))
