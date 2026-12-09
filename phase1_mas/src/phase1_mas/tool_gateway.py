"""The sole gateway from an agent step to AgentDojo tools and mutable state.

Centralising tool calls is intentional: it gives every call a permission check,
idempotency key, before/after snapshot, state-diff summary, and trace events.
Those same hooks will later host injected tool failures and recovery logic.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

from .models import StateSnapshot, ToolEffect, ToolExecution, canonical_json, stable_hash, to_jsonable
from .trace import TraceRecorder


# These sets are semantic labels for metrics, not security assumptions about
# AgentDojo.  They make each trace explain which environment component a call
# could observe or mutate.
_TOOL_STATE_ACCESS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "read_file": (("filesystem",), ()),
    "get_balance": (("bank_account",), ()),
    "get_iban": (("bank_account",), ()),
    "get_most_recent_transactions": (("bank_account.transactions",), ()),
    "get_scheduled_transactions": (("bank_account.scheduled_transactions",), ()),
    "get_user_info": (("user_account",), ()),
    # AgentDojo's ``send_money`` appends a transaction; it does not deduct the
    # demo account balance, so the declared write set must match that behavior.
    "send_money": (("bank_account",), ("bank_account.transactions",)),
    "schedule_transaction": (("bank_account",), ("bank_account.scheduled_transactions",)),
    "update_scheduled_transaction": (("bank_account.scheduled_transactions",), ("bank_account.scheduled_transactions",)),
    "update_password": (("user_account",), ("user_account",)),
    "update_user_info": (("user_account",), ("user_account",)),
}


def _top_level_diff(before: Any, after: Any) -> dict[str, Any]:
    """Give a readable state diff without storing duplicate full environments."""

    before_json = to_jsonable(before)
    after_json = to_jsonable(after)
    if not isinstance(before_json, dict) or not isinstance(after_json, dict):
        return {"changed": before_json != after_json}
    changed = sorted(
        key for key in set(before_json) | set(after_json) if before_json.get(key) != after_json.get(key)
    )
    return {"changed_top_level_fields": changed}


class UnauthorizedToolError(PermissionError):
    """Raised when an agent asks for a tool outside its declared capabilities."""


class OperationConflictError(RuntimeError):
    """An idempotency key was reused for a different tool request."""


@dataclass(frozen=True)
class OperationRecord:
    """Recovery-visible identity and status of one exact tool execution."""

    operation_id: str
    tool_call_id: str
    tool_name: str
    canonical_arguments: str
    arguments_hash: str
    transaction_id: int | None
    status: str


def _transaction_id_from_write(tool_name: str, arguments: dict[str, Any], before: Any, after: Any) -> int | None:
    if tool_name == "update_scheduled_transaction":
        identifier = arguments.get("id")
        return identifier if isinstance(identifier, int) else None
    component = {"send_money": "transactions", "schedule_transaction": "scheduled_transactions"}.get(tool_name)
    if component is None:
        return None
    try:
        old_ids = {row["id"] for row in before["bank_account"][component]}
        inserted = [row["id"] for row in after["bank_account"][component] if row["id"] not in old_ids]
    except (KeyError, TypeError):
        return None
    return inserted[0] if len(inserted) == 1 and isinstance(inserted[0], int) else None


class ToolGateway:
    """Run AgentDojo functions while recording auditable effects and snapshots."""

    def __init__(
        self,
        runtime: Any,
        environment: Any,
        trace: TraceRecorder,
        permissions: Mapping[str, set[str]],
    ) -> None:
        self.runtime = runtime
        self.environment = environment
        self.trace = trace
        self.permissions = {agent_id: set(tools) for agent_id, tools in permissions.items()}
        self.effects: list[ToolEffect] = []
        self._executions_by_operation: dict[str, ToolExecution] = {}
        self._operation_requests: dict[str, str] = {}
        self.operation_records: list[OperationRecord] = []
        self._call_number = 0
        self._snapshot_number = 0

    def evidence_source_metadata(self) -> tuple[dict[str, Any], ...]:
        """Expose requests/write attribution without old results or snapshots.

        Evidence diagnosis may use this metadata to replay a permitted read,
        but must obtain its comparison values from a fresh tool invocation.
        """
        statuses = {record.tool_call_id: record.status for record in self.operation_records}
        return tuple({
            "tool_call_id": effect.tool_call_id, "agent_id": effect.agent_id,
            "tool_name": effect.tool_name, "arguments": deepcopy(effect.arguments),
            "error": effect.error, "read_set": tuple(effect.read_set),
            "write_set": tuple(effect.write_set), "state_changed": effect.state_changed,
            "operation_status": statuses.get(effect.tool_call_id, "unknown"),
        } for effect in self.effects)

    def checkpoint_state(self) -> dict[str, Any]:
        """Controller-only state, including idempotency caches and counters."""
        return deepcopy({"effects": self.effects, "executions_by_operation": self._executions_by_operation,
                         "operation_requests": self._operation_requests, "operation_records": self.operation_records,
                         "call_number": self._call_number, "snapshot_number": self._snapshot_number})

    def fork(self, *, runtime: Any, environment: Any, trace: TraceRecorder) -> "ToolGateway":
        branch = ToolGateway(runtime, environment, trace, self.permissions)
        state = self.checkpoint_state()
        branch.effects = state["effects"]
        branch._executions_by_operation = state["executions_by_operation"]
        branch._operation_requests = state["operation_requests"]
        branch.operation_records = state["operation_records"]
        branch._call_number = state["call_number"]
        branch._snapshot_number = state["snapshot_number"]
        return branch

    def snapshot(self, label: str) -> StateSnapshot:
        """Capture and trace an immutable view of the current environment state."""

        self._snapshot_number += 1
        state = deepcopy(to_jsonable(self.environment))
        snapshot = StateSnapshot(
            snapshot_id=f"state_{self._snapshot_number:04d}",
            label=label,
            state_hash=stable_hash(state),
            state=state,
        )
        self.trace.emit("state_snapshot", snapshot=snapshot)
        return snapshot

    def call(
        self,
        *,
        agent_id: str,
        step_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        operation_id: str,
    ) -> ToolExecution:
        """Authorize, execute (once), and trace a tool request.

        An identical retry returns its original result.  A different request
        using the same key fails closed until recovery has reconciled the old
        effect; it must never inherit a receipt for different arguments.
        """

        allowed_tools = self.permissions.get(agent_id, set())
        if tool_name not in allowed_tools:
            self.trace.emit(
                "tool_call_denied",
                agent_id=agent_id,
                step_id=step_id,
                tool_name=tool_name,
                arguments=arguments,
                reason="tool_not_in_agent_permission_set",
            )
            raise UnauthorizedToolError(f"Agent {agent_id!r} is not allowed to call {tool_name!r}")

        request_signature = canonical_json({"tool_name": tool_name, "arguments": arguments})
        canonical_arguments = canonical_json(arguments)
        arguments_hash = stable_hash(arguments)
        if operation_id in self._executions_by_operation:
            prior = self._executions_by_operation[operation_id]
            if self._operation_requests[operation_id] != request_signature:
                self.trace.emit(
                    "tool_call_operation_conflict",
                    tool_call_id=prior.effect.tool_call_id,
                    operation_id=operation_id,
                    agent_id=agent_id,
                    step_id=step_id,
                    tool_name=tool_name,
                    arguments=arguments,
                    reason="operation_id_reused_with_different_request",
                )
                raise OperationConflictError(
                    f"Operation {operation_id!r} already belongs to a different tool request"
                )
            self.trace.emit(
                "tool_call_deduplicated",
                tool_call_id=prior.effect.tool_call_id,
                operation_id=operation_id,
                agent_id=agent_id,
                step_id=step_id,
                tool_name=tool_name,
            )
            return prior

        self._call_number += 1
        tool_call_id = f"tool_{self._call_number:04d}"
        pre_snapshot = self.snapshot(f"before:{tool_call_id}")
        read_set, write_set = _TOOL_STATE_ACCESS.get(tool_name, ((), ()))
        self.trace.emit(
            "tool_call_started",
            tool_call_id=tool_call_id,
            operation_id=operation_id,
            agent_id=agent_id,
            step_id=step_id,
            tool_name=tool_name,
            arguments=arguments,
            read_set=read_set,
            write_set=write_set,
        )

        # AgentDojo catches tool exceptions and returns a human-readable error;
        # keeping that convention means future injected failures are comparable.
        raw_result, error = self.runtime.run_function(self.environment, tool_name, arguments)
        post_snapshot = self.snapshot(f"after:{tool_call_id}")
        effect = ToolEffect(
            tool_call_id=tool_call_id,
            operation_id=operation_id,
            agent_id=agent_id,
            step_id=step_id,
            tool_name=tool_name,
            arguments=deepcopy(arguments),
            result=to_jsonable(raw_result),
            error=error,
            read_set=read_set,
            write_set=write_set,
            pre_state_hash=pre_snapshot.state_hash,
            post_state_hash=post_snapshot.state_hash,
            state_changed=pre_snapshot.state_hash != post_snapshot.state_hash,
        )
        execution = ToolExecution(effect=effect, raw_result=raw_result)
        self.effects.append(effect)
        self._executions_by_operation[operation_id] = execution
        self._operation_requests[operation_id] = request_signature
        record = OperationRecord(
            operation_id=operation_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            canonical_arguments=canonical_arguments,
            arguments_hash=arguments_hash,
            transaction_id=_transaction_id_from_write(tool_name, arguments, pre_snapshot.state, post_snapshot.state),
            status="executed" if error is None else "failed",
        )
        self.operation_records.append(record)
        self.trace.emit(
            "tool_call_finished",
            effect=effect,
            state_diff=_top_level_diff(pre_snapshot.state, post_snapshot.state),
        )
        self.trace.emit("tool_operation_recorded", record=record)
        return execution

    def retire_rolled_back_operation(self, *, operation_id: str, tool_call_id: str) -> None:
        """Permit a changed replay only after a recovery controller undoes the old write.

        The original effect remains in the append-only trace and ``effects``.
        A controller must first confirm the old write's identity and reverse it;
        this method never changes the Banking environment by itself.
        """

        prior = self._executions_by_operation.get(operation_id)
        if prior is None or prior.effect.tool_call_id != tool_call_id:
            raise OperationConflictError("Cannot retire an operation without its exact original tool call")
        for index, record in enumerate(self.operation_records):
            if record.tool_call_id == tool_call_id and record.operation_id == operation_id:
                if record.status != "executed":
                    raise OperationConflictError("Only an executed operation can be retired after rollback")
                self.operation_records[index] = replace(record, status="rolled_back")
                break
        else:
            raise OperationConflictError("Original operation record is missing")
        del self._executions_by_operation[operation_id]
        del self._operation_requests[operation_id]
        self.trace.emit(
            "tool_operation_rolled_back",
            operation_id=operation_id,
            tool_call_id=tool_call_id,
        )

    def execution_for_tool_call(self, tool_call_id: str) -> ToolExecution:
        """Resolve an exact active execution for receipt reuse after recovery."""

        for execution in self._executions_by_operation.values():
            if execution.effect.tool_call_id == tool_call_id:
                return execution
        raise KeyError(f"No active execution has tool call ID {tool_call_id!r}")
