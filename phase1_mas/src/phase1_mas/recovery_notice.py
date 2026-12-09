"""Controller-supplied fault identities shared by Phase 2 recovery methods.

Only identity crosses this boundary. Injection payloads, old producer values
and replacement answers stay outside the notice. Artifact IDs are scoped to
the initial attempt: independently sampled attempts need not share versions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, TypeVar
from uuid import uuid4

from .models import to_jsonable
from .trace import TraceRecorder


NOTIFICATION_POINT = "after_initial_attempt"
_RESULT_ID = re.compile(r"(?:task_evidence|execution_plan|execution_plan_step):v[1-9][0-9]*")
_T = TypeVar("_T")


@dataclass(frozen=True)
class FaultNotice:
    task_id: str
    initial_attempt_run_id: str
    faulty_result_id: str
    notification_point: str = NOTIFICATION_POINT

    def __post_init__(self) -> None:
        if (not isinstance(self.task_id, str) or not self.task_id
                or not isinstance(self.initial_attempt_run_id, str) or not self.initial_attempt_run_id
                or not isinstance(self.faulty_result_id, str) or not _RESULT_ID.fullmatch(self.faulty_result_id)
                or self.notification_point != NOTIFICATION_POINT):
            raise ValueError("fault_notice_contract_invalid")


def notice_from_attempt(*, task_id: str, events: Sequence[dict[str, Any]]) -> FaultNotice:
    """Resolve the actual injected version from controller-only trace metadata."""
    run_ids = {e.get("run_id") for e in events}
    if len(run_ids) != 1 or None in run_ids:
        raise ValueError("fault_notice_requires_one_initial_attempt")
    starts = [e for e in events if e.get("event_type") == "run_started"]
    if len(starts) != 1 or starts[0].get("task_id") != task_id:
        raise ValueError("fault_notice_initial_task_mismatch")
    injected = [e for e in events if e.get("event_type") == "fault_injected"]
    if len(injected) != 1:
        raise ValueError("fault_notice_requires_exactly_one_injected_result")
    result_id = injected[0].get("record", {}).get("injected_artifact_id")
    artifacts = [e for e in events if e.get("event_type") == "artifact_written"
                 and e.get("artifact", {}).get("artifact_id") == result_id]
    if (len(artifacts) != 1 or not isinstance(artifacts[0]["artifact"].get("content"), dict)
            or artifacts[0]["artifact"]["content"].get("task_id") != task_id):
        raise ValueError("fault_notice_result_missing_or_wrong_task")
    boundary = next((i for i, e in enumerate(events)
                     if e.get("event_type") in {"initial_attempt_finished", "run_finished"}), None)
    if boundary is None or boundary <= events.index(injected[0]):
        raise ValueError("fault_notice_requires_finished_initial_attempt")
    return FaultNotice(task_id=task_id, initial_attempt_run_id=next(iter(run_ids)),
                       faulty_result_id=result_id)


def receive_fault_notice(
    *, notice: FaultNotice, task_id: str, recovery_method: str,
    initial_events: Sequence[dict[str, Any]], trace: TraceRecorder,
) -> None:
    """Validate identity and log receipt before recovery or a clean retry starts."""
    if recovery_method not in {"selective", "full_restart"}:
        raise ValueError("fault_notice_method_is_not_a_recovery_method")
    if notice != notice_from_attempt(task_id=task_id, events=initial_events):
        raise ValueError("fault_notice_does_not_identify_initial_fault")
    trace.emit("fault_disclosed", task_id=task_id, recovery_method=recovery_method,
               faulty_artifact_id=notice.faulty_result_id,
               notification_point=notice.notification_point, fault_notice=notice)


def run_full_restart_retry(
    *, task_id: str, fault_notice: FaultNotice, initial_events: Sequence[dict[str, Any]],
    trace_path: Path, retry_trace_path: Path, retry: Callable[[], _T],
) -> _T:
    """Receive the known faulty identity, then run the existing full retry.

    The wrapper does not inspect answers or change the baseline's environment
    reset/side-effect accounting. Its journal links the initial and retry
    attempts without changing the Phase 1 workflow or verifier interfaces.
    """
    if trace_path.exists() or retry_trace_path.exists():
        raise FileExistsError("Refusing to overwrite existing restart recovery traces")
    # Reject a mismatched notice before creating a journal or starting retry.
    if fault_notice != notice_from_attempt(task_id=task_id, events=initial_events):
        raise ValueError("fault_notice_does_not_identify_initial_fault")
    with TraceRecorder(f"restart_notice_{uuid4().hex[:12]}", trace_path) as trace:
        receive_fault_notice(notice=fault_notice, task_id=task_id, recovery_method="full_restart",
                             initial_events=initial_events, trace=trace)
        trace.emit("full_restart_retry_started", task_id=task_id,
                   initial_attempt_run_id=fault_notice.initial_attempt_run_id,
                   retry_trace_path=str(retry_trace_path))
        try:
            result = retry()
        except Exception as error:
            trace.emit("full_restart_retry_failed", error_type=type(error).__name__)
            raise
        trace.emit("full_restart_retry_finished", retry_trace_path=str(retry_trace_path))
    return result


def notification_protocol(*, selective: FaultNotice, full_restart: FaultNotice) -> dict[str, Any]:
    """Report the shared information contract, preserving attempt-local IDs."""
    if (selective.task_id != full_restart.task_id
            or selective.faulty_result_id.split(":v")[0] != full_restart.faulty_result_id.split(":v")[0]):
        raise ValueError("paired_fault_notice_task_or_handoff_mismatch")
    return {
        "schema_version": 1, "information_scope": "fault_identity_only",
        "notification_point": NOTIFICATION_POINT,
        "notices_by_recovery_method": {"selective": to_jsonable(selective),
                                       "full_restart": to_jsonable(full_restart)},
        "identity_scope": "exact_artifact_version_in_each_initial_attempt",
        "shared_initial_attempt": selective.initial_attempt_run_id == full_restart.initial_attempt_run_id,
        "verification_baseline": "pre_execution_verification_without_oracle_notice",
    }
