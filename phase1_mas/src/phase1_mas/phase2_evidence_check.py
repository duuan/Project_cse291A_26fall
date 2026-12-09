"""Read-only diagnosis of a disclosed faulty evidence version.

Only the supplied version, request metadata, and fresh permitted tool results
are inspected. Neither prior evidence content, old tool results, snapshots,
nor the injection payload are inputs to this checker. A mismatch means the
fact differs from its current source; it does not establish an injection cause.
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import Any
from uuid import uuid4

from .agents import RESEARCHER_TOOL_NAMES
from .artifact_store import ArtifactStore
from .models import Artifact, canonical_json, to_jsonable
from .phase2_dependencies import record_evidence_facts
from .tool_gateway import ToolGateway


def _same(left: Any, right: Any) -> bool:
    if (isinstance(left, (int, float)) and not isinstance(left, bool)
            and isinstance(right, (int, float)) and not isinstance(right, bool)):
        return Decimal(str(left)) == Decimal(str(right))
    return canonical_json(left) == canonical_json(right)


def _field(result: Any, identity: list | tuple) -> Any:
    """Match records by identity, never by a possibly shifted list index."""
    value = result
    for kind, selector in identity:
        if kind == "key":
            if not isinstance(value, dict) or selector not in value:
                raise ValueError("source_field_missing")
            value = value[selector]
        elif kind == "id":
            if not isinstance(value, list):
                raise ValueError("source_record_collection_changed")
            matches = [row for row in value if isinstance(row, dict)
                       and "id" in row and _same(row["id"], selector)]
            if len(matches) != 1:
                raise ValueError("source_record_missing_or_ambiguous")
            value = matches[0]
        else:
            raise ValueError("positional_record_identity_is_not_verifiable")
    return value


def _overwriting_calls(fact: Artifact, source_tool: str, metadata: tuple[dict, ...]) -> list[str]:
    """Attribute overwritten fields using write requests, not before-images."""
    identity = fact.content["field_identity"]
    record_ids = [value for kind, value in identity if kind == "id"]
    fields = [value for kind, value in identity if kind == "key"]
    field = fields[-1] if fields else None
    calls = []
    for write in metadata:
        if (write["agent_id"] != "executor" or write["error"] is not None
                or not write["state_changed"] or not write["write_set"]
                or write["operation_status"] == "rolled_back"):
            continue
        name, args = write["tool_name"], write["arguments"]
        modified = False
        if source_tool == "get_user_info" and name == "update_user_info":
            modified = not identity or (field in args and args[field] is not None)
        elif source_tool == "get_scheduled_transactions" and name == "update_scheduled_transaction":
            modified = not identity or (record_ids and _same(record_ids[0], args.get("id"))
                                        and field in args and args[field] is not None)
        elif not identity:
            modified = ((source_tool == "get_most_recent_transactions" and name == "send_money")
                        or (source_tool == "get_scheduled_transactions" and name == "schedule_transaction"))
        if modified:
            calls.append(write["tool_call_id"])
    return calls


def check_evidence_version(
    *, store: ArtifactStore, gateway: ToolGateway, evidence_artifact_id: str, task_id: str,
) -> Artifact:
    """Persist a diagnosis report without changing evidence or source state.

    The declared fault is at artifact granularity. Every raw observation fact
    is checked; no knowledge of the injection's field path/value is required.
    Unverifiable facts are reported separately and included in conservative
    invalidation. Free-text Researcher interpretations are outside this scope.
    """
    logical_id, marker, version_text = evidence_artifact_id.rpartition(":v")
    if logical_id != "task_evidence" or not marker or not version_text.isdigit():
        raise ValueError("evidence_check_requires_exact_task_evidence_version")
    check_id = "check_" + uuid4().hex[:12]
    step_id = "recovery.check_evidence"
    evidence = store.read(logical_id, consumer_step_id=step_id, version=int(version_text))
    if evidence.artifact_id != evidence_artifact_id:
        raise ValueError("evidence_check_version_mismatch")
    content = evidence.content if isinstance(evidence.content, dict) else {}
    task_mismatch = content.get("task_id") != task_id
    observations = None if task_mismatch else content.get("observations")
    facts = () if task_mismatch else record_evidence_facts(store, evidence)
    by_observation = defaultdict(list)
    for fact in facts:
        by_observation[fact.content["observation_index"]].append(fact)
    # This API intentionally excludes historical result bodies and snapshots.
    metadata = gateway.evidence_source_metadata()
    by_call = defaultdict(list)
    for record in metadata:
        by_call[record["tool_call_id"]].append(record)
    checks, sources, unknown_scopes, validation_ids = [], [], [], []
    cache: dict[str, dict] = {}
    if not isinstance(observations, list) or not observations:
        unknown_scopes.append({"evidence_artifact_id": evidence_artifact_id,
                               "reason": ("evidence_task_metadata_mismatch" if task_mismatch
                                          else "observation_list_missing_or_empty")})
        observations = []

    for index, observation in enumerate(observations):
        rows = by_observation[index]
        fresh, reason, validation_id = None, None, None
        source_tool = None
        source_id = observation.get("source_tool_call_id") if isinstance(observation, dict) else None
        candidates = by_call.get(source_id, ()) if isinstance(source_id, str) else ()
        source = candidates[0] if len(candidates) == 1 else None
        if not isinstance(observation, dict) or not rows:
            reason = "observation_has_no_checkable_facts"
            unknown_scopes.append({"observation_index": index, "reason": reason})
        elif (source is None or source["agent_id"] != "researcher"
              or source["error"] is not None or source["write_set"] or source["state_changed"]):
            reason = "source_request_metadata_missing_or_invalid"
        elif (source["tool_name"] != observation.get("tool_name")
              or canonical_json(source["arguments"]) != canonical_json(observation.get("arguments"))):
            reason = "source_request_metadata_mismatch"
        elif (source["tool_name"] not in RESEARCHER_TOOL_NAMES
              or source["tool_name"] not in gateway.permissions.get("researcher", set())):
            reason = "source_tool_not_permitted_for_researcher"
        else:
            source_tool = source["tool_name"]
            request = canonical_json({"tool_name": source_tool, "arguments": source["arguments"]})
            if request not in cache:
                try:
                    call = gateway.call(
                        agent_id="researcher", step_id=step_id, tool_name=source_tool,
                        arguments=source["arguments"], operation_id=f"{task_id}:{check_id}:{len(cache)}",
                    )
                    value = {"validation_tool_call_id": call.effect.tool_call_id}
                    if call.effect.error is not None or call.effect.state_changed or call.effect.write_set:
                        value["reason"] = "fresh_source_read_failed_or_changed_state"
                    else:
                        value["value"] = to_jsonable(call.raw_result)
                except (PermissionError, ValueError, RuntimeError) as error:
                    value = {"reason": "fresh_source_read_unavailable", "error_type": type(error).__name__}
                cache[request] = value
            value = cache[request]
            reason = value.get("reason")
            validation_id = value.get("validation_tool_call_id")
            if validation_id is not None:
                validation_ids.append(validation_id)
            if reason is None:
                fresh = value["value"]

        sources.append({"observation_index": index, "source_tool_call_id": source_id,
                        "tool_name": source_tool, "validation_tool_call_id": validation_id,
                        "status": "unavailable" if reason else "read", "reason": reason})
        for fact in rows:
            row = {"evidence_fact_id": fact.artifact_id, "version": fact.version,
                   "evidence_pointer": fact.content["evidence_pointer"], "observation_index": index,
                   "source_tool_call_id": source_id, "validation_tool_call_id": validation_id,
                   "observed_value": fact.content["value"], "status": "uncertain", "reason": reason}
            if reason is None:
                try:
                    current = _field(fresh, fact.content["field_identity"])
                except ValueError as error:
                    row["reason"] = str(error)
                else:
                    row["fresh_value"] = current
                    if _same(fact.content["value"], current):
                        row.update(status="supported", reason="matches_current_source")
                    else:
                        writers = _overwriting_calls(fact, source_tool, metadata)
                        if writers:
                            row.update(reason="source_field_modified_by_execution",
                                       overwriting_tool_call_ids=writers)
                        else:
                            row.update(status="mismatch", reason="differs_from_current_source")
            checks.append(row)
            store.trace.emit("phase2_evidence_fact_checked", check_id=check_id, **row)

    mismatched = [row["evidence_fact_id"] for row in checks if row["status"] == "mismatch"]
    uncertain = [row["evidence_fact_id"] for row in checks if row["status"] == "uncertain"]
    # A declared fault with no located mismatch is not certified as repaired.
    conservative = list(dict.fromkeys((*mismatched, *uncertain)))
    if unknown_scopes or not mismatched:
        conservative = [evidence_artifact_id]
    report = {
        "schema_version": 1, "check_id": check_id, "task_id": task_id,
        "evidence_artifact_id": evidence_artifact_id,
        "status": "mismatches_found" if mismatched else "uncertain",
        "scope": "raw_observation_facts", "cause": "not_determined",
        "mismatched_evidence_fact_ids": mismatched, "uncertain_evidence_fact_ids": uncertain,
        "conservative_invalidation_ids": conservative,
        "has_uncertainty": bool(uncertain or unknown_scopes or not mismatched),
        "unknown_scopes": unknown_scopes, "sources": sources, "fact_checks": checks,
        "unverified_fields": [key for key in content
                              if key not in {"task_id", "user_prompt", "observations"}],
        "validation_tool_call_ids": list(dict.fromkeys(validation_ids)),
    }
    artifact = store.write(
        "evidence_check_report", report, producer_step_id=step_id,
        parent_node_ids=(evidence.artifact_id, *report["validation_tool_call_ids"]),
    )
    store.trace.emit("phase2_evidence_check_finished", report_artifact_id=artifact.artifact_id,
                     check_id=check_id, evidence_artifact_id=evidence.artifact_id,
                     status=report["status"], mismatched_evidence_fact_ids=mismatched,
                     uncertain_evidence_fact_ids=uncertain)
    return artifact
