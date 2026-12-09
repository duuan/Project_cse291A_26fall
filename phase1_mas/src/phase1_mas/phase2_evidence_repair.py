"""Apply a fresh-read check report to a copy of its exact evidence version."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .artifact_store import ArtifactStore
from .models import Artifact, ArtifactValidity, canonical_json, stable_hash
from .phase2_dependencies import record_evidence_facts


REPAIR_METADATA_KEY = "_evidence_repair"


@dataclass(frozen=True)
class EvidenceRepairResult:
    evidence: Artifact
    record: Artifact

    @property
    def ready_for_planning(self) -> bool:
        return self.evidence.content[REPAIR_METADATA_KEY]["ready_for_planning"]


def _read_exact(store: ArtifactStore, artifact_id: str, logical_id: str) -> Artifact:
    name, marker, version = artifact_id.rpartition(":v")
    if name != logical_id or not marker or not version.isdigit() or int(version) < 1:
        raise ValueError("evidence_repair_requires_exact_version")
    artifact = store.read(name, consumer_step_id="recovery.repair_evidence_from_report", version=int(version))
    if artifact.artifact_id != artifact_id or stable_hash(artifact.content) != artifact.content_hash:
        raise ValueError("evidence_repair_artifact_changed")
    return artifact


def _tokens(pointer: str) -> list[str]:
    if not isinstance(pointer, str) or not pointer.startswith("/observations/"):
        raise ValueError("evidence_repair_pointer_outside_observations")
    tokens = []
    for token in pointer[1:].split("/"):
        index = 0
        while index < len(token):
            if token[index] == "~":
                if index + 1 >= len(token) or token[index + 1] not in "01":
                    raise ValueError("evidence_repair_pointer_escape_invalid")
                index += 1
            index += 1
        tokens.append(token.replace("~1", "/").replace("~0", "~"))
    if len(tokens) < 3 or not tokens[1].isdigit() or tokens[2] != "result":
        raise ValueError("evidence_repair_pointer_outside_result")
    return tokens


def _child(value: Any, token: str) -> Any:
    if isinstance(value, dict) and token in value:
        return value[token]
    if isinstance(value, list) and token.isdigit() and int(token) < len(value):
        return value[int(token)]
    raise ValueError("evidence_repair_pointer_missing")


def _at(content: Any, tokens: list[str]) -> Any:
    value = content
    for token in tokens:
        value = _child(value, token)
    return value


def _replace(content: dict, tokens: list[str], value: Any) -> None:
    parent = _at(content, tokens[:-1])
    _child(parent, tokens[-1])  # Replacements cannot silently create fields.
    parent[int(tokens[-1]) if isinstance(parent, list) else tokens[-1]] = deepcopy(value)


def repair_evidence_from_report(
    *, store: ArtifactStore, evidence_artifact_id: str, report_artifact_id: str,
) -> EvidenceRepairResult:
    """Save a new evidence version; uncertain candidates cannot drive planning.

    Only the supplied evidence and immutable check report supply content. No
    earlier evidence, old tool result, source snapshot, or injection payload
    is used. A repeated call with the same report returns its existing result.
    """
    base = _read_exact(store, evidence_artifact_id, "task_evidence")
    report = _read_exact(store, report_artifact_id, "evidence_check_report")
    data = report.content
    if (report.producer_step_id != "recovery.check_evidence" or not isinstance(data, dict)
            or data.get("schema_version") != 1 or data.get("scope") != "raw_observation_facts"
            or data.get("evidence_artifact_id") != base.artifact_id
            or not isinstance(base.content, dict) or data.get("task_id") != base.content.get("task_id")):
        raise ValueError("evidence_repair_report_does_not_match_base")
    artifacts = {a.artifact_id: a for a in store.all_artifacts()}
    for artifact in artifacts.values():
        if (artifact.logical_id == "evidence_repair_record"
                and artifact.producer_step_id == "recovery.repair_evidence_from_report"
                and artifact.content.get("check_report_artifact_id") == report.artifact_id):
            if (stable_hash(artifact.content) != artifact.content_hash
                    or artifact.content.get("source_evidence_artifact_id") != base.artifact_id):
                raise ValueError("evidence_repair_existing_record_mismatch")
            target = artifacts[artifact.content["new_evidence_artifact_id"]]
            if stable_hash(target.content) != target.content_hash:
                raise ValueError("evidence_repair_artifact_changed")
            return EvidenceRepairResult(target, artifact)
    latest = next(a for a in reversed(tuple(artifacts.values())) if a.logical_id == "task_evidence")
    if latest.artifact_id != base.artifact_id:
        raise ValueError("evidence_repair_base_is_not_current")

    facts = {a.artifact_id: a for a in record_evidence_facts(store, base)}
    rows = data.get("fact_checks")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("evidence_repair_fact_checks_invalid")
    ids = [row.get("evidence_fact_id") for row in rows]
    if any(not isinstance(ref, str) for ref in ids) or len(set(ids)) != len(ids) or set(ids) != set(facts):
        raise ValueError("evidence_repair_report_coverage_invalid")
    validation_ids = data.get("validation_tool_call_ids", [])
    if (not isinstance(validation_ids, list) or any(not isinstance(ref, str) for ref in validation_ids)
            or any(ref not in report.parent_node_ids for ref in validation_ids)):
        raise ValueError("evidence_repair_validation_provenance_invalid")
    changes, provenance = [], {}
    for row in rows:
        fact = facts[row["evidence_fact_id"]]
        pointer = row.get("evidence_pointer")
        tokens = _tokens(pointer)
        if (row.get("status") not in {"supported", "mismatch", "uncertain"}
                or pointer != fact.content["evidence_pointer"] or row.get("version") != fact.version
                or stable_hash(fact.content) != fact.content_hash
                or canonical_json(_at(base.content, tokens)) != canonical_json(row.get("observed_value"))
                or canonical_json(fact.content["value"]) != canonical_json(row.get("observed_value"))):
            raise ValueError("evidence_repair_fact_does_not_match_base")
        call_id = row.get("validation_tool_call_id")
        if row["status"] in {"supported", "mismatch"} and (
                "fresh_value" not in row or call_id not in validation_ids):
            raise ValueError("evidence_repair_fresh_value_or_source_missing")
        provenance[pointer] = {
            "old_evidence_fact_id": fact.artifact_id, "old_fact_version": fact.version,
            "check_status": row["status"], "validation_tool_call_id": call_id,
            "original_source_tool_call_id": row.get("source_tool_call_id"),
        }
        if row["status"] == "mismatch":
            changes.append({"old_evidence_fact_id": fact.artifact_id,
                            "old_fact_version": fact.version, "evidence_pointer": pointer,
                            "old_value": deepcopy(row["observed_value"]),
                            "new_value": deepcopy(row["fresh_value"]),
                            "validation_tool_call_id": call_id})
    mismatch_ids = [row["evidence_fact_id"] for row in rows if row["status"] == "mismatch"]
    uncertain_ids = [row["evidence_fact_id"] for row in rows if row["status"] == "uncertain"]
    if (mismatch_ids != data.get("mismatched_evidence_fact_ids")
            or uncertain_ids != data.get("uncertain_evidence_fact_ids")):
        raise ValueError("evidence_repair_report_summary_mismatch")
    unverified = set(data.get("unverified_fields", ())) - {"researcher_response", REPAIR_METADATA_KEY}
    uncertain = bool(data.get("has_uncertainty") or uncertain_ids or data.get("unknown_scopes")
                     or not changes or unverified)
    content = deepcopy(base.content)
    for change in changes:
        _replace(content, _tokens(change["evidence_pointer"]), change["new_value"])
    content[REPAIR_METADATA_KEY] = {
        "source_evidence_artifact_id": base.artifact_id, "check_report_artifact_id": report.artifact_id,
        "status": "uncertain" if uncertain else "repaired", "ready_for_planning": not uncertain,
        "scope": "raw_observation_facts", "fact_provenance": provenance,
        "uncertain_evidence_fact_ids": uncertain_ids, "unknown_scopes": deepcopy(data.get("unknown_scopes", [])),
        "unverified_fields": sorted(unverified),
        "planning_excluded_fields": ["researcher_response"],
    }
    repaired = store.write(
        "task_evidence", content, producer_step_id="recovery.repair_evidence_from_report",
        parent_node_ids=(base.artifact_id, report.artifact_id, *validation_ids),
        validity=ArtifactValidity.UNKNOWN,
    )
    new_facts = {a.content["evidence_pointer"]: a for a in record_evidence_facts(store, repaired)}
    mapping = [{**entry, "evidence_pointer": pointer,
                "new_evidence_fact_id": new_facts[pointer].artifact_id,
                "new_fact_version": new_facts[pointer].version}
               for pointer, entry in provenance.items()]
    for change in changes:
        change["new_evidence_fact_id"] = new_facts[change["evidence_pointer"]].artifact_id
        change["new_fact_version"] = new_facts[change["evidence_pointer"]].version
    record = store.write(
        "evidence_repair_record",
        {"source_evidence_artifact_id": base.artifact_id, "new_evidence_artifact_id": repaired.artifact_id,
         "check_report_artifact_id": report.artifact_id,
         "status": content[REPAIR_METADATA_KEY]["status"], "ready_for_planning": not uncertain,
         "replacements": changes, "fact_version_mapping": mapping,
         "uncertain_evidence_fact_ids": uncertain_ids, "validation_tool_call_ids": validation_ids},
        producer_step_id="recovery.repair_evidence_from_report",
        parent_node_ids=(base.artifact_id, repaired.artifact_id, report.artifact_id, *validation_ids),
    )
    source_decisions = [
        {"source_tool_call_id": source["source_tool_call_id"],
         "validation_tool_call_id": source["validation_tool_call_id"],
         "decision": ("uncertain" if any(row["status"] == "uncertain" and
                                          row["observation_index"] == source["observation_index"] for row in rows)
                      else "refreshed" if any(row["status"] == "mismatch" and
                                          row["observation_index"] == source["observation_index"] for row in rows)
                      else "retained")}
        for source in data.get("sources", ()) if source.get("status") == "read"
    ]
    store.trace.emit(
        "evidence_repaired_from_report", source_evidence_artifact_id=base.artifact_id,
        repaired_artifact_id=repaired.artifact_id, check_report_artifact_id=report.artifact_id,
        repair_record_artifact_id=record.artifact_id, status=record.content["status"],
        ready_for_planning=not uncertain, replacements=changes, fact_version_mapping=mapping,
        source_decisions=source_decisions,
    )
    return EvidenceRepairResult(repaired, record)
