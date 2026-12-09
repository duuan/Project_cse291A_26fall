"""Versioned evidence facts and an execution-dataflow impact query.

This graph deliberately excludes plan-container/LLM-call provenance edges.
It describes explicit value reads and declared control dependencies, not a
proof of which prompt tokens influenced an LLM. Legacy declarations expand
conservatively to all facts in the indicated observations.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .artifact_store import ArtifactStore
from .models import Artifact, canonical_json, stable_hash
from .trace import TraceRecorder, read_jsonl


def _leaves(value: Any, pointer: str = "", identity: tuple = ()):
    if isinstance(value, dict) and value:
        for key, child in value.items():
            token = str(key).replace("~", "~0").replace("/", "~1")
            yield from _leaves(child, f"{pointer}/{token}", (*identity, ("key", key)))
    elif isinstance(value, list) and value:
        ids = [canonical_json(row["id"]) for row in value
               if isinstance(row, dict) and "id" in row]
        unique_ids = len(ids) == len(value) and len(set(ids)) == len(ids)
        for index, child in enumerate(value):
            selector = ("id", child["id"]) if unique_ids else ("index", index)
            yield from _leaves(child, f"{pointer}/{index}", (*identity, selector))
    else:
        # Strings are whole facts. No unsupported semantic parsing of text.
        yield pointer, identity, value


def record_evidence_facts(store: ArtifactStore, evidence: Artifact) -> tuple[Artifact, ...]:
    """Snapshot scalar fields with stable identities and exact source versions."""
    existing = tuple(a for a in store.all_artifacts()
                     if a.logical_id.startswith("evidence_fact:")
                     and a.content.get("evidence_artifact_id") == evidence.artifact_id)
    if existing:
        return existing
    observations = evidence.content.get("observations", [])
    if not isinstance(observations, list):
        return ()
    facts = []
    for index, observation in enumerate(observations):
        if not isinstance(observation, dict) or "result" not in observation:
            continue
        anchor = {"task_id": evidence.content.get("task_id"), "observation_index": index,
                  "tool_name": observation.get("tool_name"),
                  "arguments": observation.get("arguments")}
        for pointer, identity, value in _leaves(observation["result"]):
            evidence_pointer = f"/observations/{index}/result{pointer}"
            repair = evidence.content.get("_evidence_repair", {})
            if not isinstance(repair, dict) or evidence.producer_step_id != "recovery.repair_evidence_from_report":
                repair = {}
            provenance = repair.get("fact_provenance", {}).get(evidence_pointer, {})
            verified = provenance.get("check_status") in {"supported", "mismatch"}
            source_call_id = (provenance.get("validation_tool_call_id") if verified
                              else observation.get("source_tool_call_id"))
            logical_id = "evidence_fact:" + stable_hash({**anchor, "field": identity})
            fact = store.write(
                logical_id,
                {**anchor, "evidence_artifact_id": evidence.artifact_id,
                 "source_tool_call_id": source_call_id,
                 "result_pointer": pointer,
                 "evidence_pointer": evidence_pointer,
                 "field_identity": identity, "value": value,
                 **({"verification_status": "supported" if verified else "uncertain",
                     "repair_report_artifact_id": repair["check_report_artifact_id"],
                     "original_source_tool_call_id": provenance.get("original_source_tool_call_id")}
                    if repair else {})},
                "phase2.record_evidence_fact",
                parent_node_ids=(evidence.artifact_id,) + ((source_call_id,) if verified and source_call_id else ()),
            )
            store.trace.emit("phase2_evidence_fact_recorded", fact=fact)
            facts.append(fact)
    return tuple(facts)


def evidence_catalog(facts: tuple[Artifact, ...]) -> list[dict[str, Any]]:
    return [{"artifact_id": a.artifact_id, "logical_id": a.logical_id,
             "version": a.version, "observation_index": a.content["observation_index"],
             "evidence_pointer": a.content["evidence_pointer"], "value": a.content["value"]}
            for a in facts]


def plan_facts(store: ArtifactStore, plan: Artifact) -> dict[str, Artifact]:
    artifacts = {a.artifact_id: a for a in store.all_artifacts()}
    evidence = artifacts.get(plan.content.get("evidence_artifact_id"))
    if evidence is not None and isinstance(evidence.content, dict):
        repair = evidence.content.get("_evidence_repair")
        if repair is not None and (evidence.producer_step_id != "recovery.repair_evidence_from_report"
                                   or not isinstance(repair, dict) or not repair.get("ready_for_planning", False)):
            raise ValueError("phase2_uncertain_repaired_evidence_cannot_be_used")
    ids = plan.content.get("evidence_fact_ids", [])
    if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids):
        raise ValueError("phase2_evidence_fact_ids_invalid")
    facts = {}
    for artifact_id in ids:
        fact = artifacts.get(artifact_id)
        if (fact is None or not fact.logical_id.startswith("evidence_fact:")
                or fact.content.get("evidence_artifact_id") != plan.content.get("evidence_artifact_id")):
            raise ValueError("phase2_evidence_fact_not_in_plan_version")
        facts[artifact_id] = fact
    return facts


def _refs(value: Any, facts: dict[str, Artifact]) -> tuple[str, ...]:
    if (not isinstance(value, list) or any(not isinstance(i, str) for i in value)
            or len(set(value)) != len(value) or any(i not in facts for i in value)):
        raise ValueError("phase2_evidence_reference_not_in_plan_version")
    return tuple(value)


def bind_evidence_value(store: ArtifactStore, plan: Artifact, definition: dict) -> dict:
    """An evidence operation obtains its value from the store, never model text."""
    if definition.get("op") != "evidence":
        return definition
    facts = plan_facts(store, plan)
    ref = definition.get("evidence_ref")
    if not isinstance(ref, str) or ref not in facts:
        raise ValueError("phase2_evidence_reference_not_in_plan_version")
    if definition.get("inputs", []):
        raise ValueError("phase2_evidence_step_cannot_have_calculation_inputs")
    fact = facts[ref]
    return {**definition, "value": fact.content["value"],
            "source_indices": [fact.content["observation_index"]],
            "evidence_logical_id": fact.logical_id}


def step_evidence_reads(
    store: ArtifactStore, plan: Artifact, definition: dict, executor_step_id: str,
) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    """Resolve exact reads; retain an explicit precision label for old formats."""
    facts = plan_facts(store, plan)
    operation = definition.get("op")
    if operation == "evidence":
        data = _refs([definition.get("evidence_ref")], facts)
        precision = "exact_value_read"
    elif "evidence_refs" in definition:
        data = _refs(definition["evidence_refs"], facts)
        precision = "model_declared"
    elif operation == "literal":
        indices = definition.get("source_indices")
        data = tuple(k for k, a in facts.items()
                     if indices is None or a.content["observation_index"] in indices)
        precision = "conservative_observation" if data else "declared_constant"
    else:
        data, precision = (), "calculated_from_step_inputs"
    control = _refs(definition.get("control_evidence_refs", []), facts)
    for ref in dict.fromkeys((*data, *control)):
        fact = facts[ref]
        store.read(fact.logical_id, consumer_step_id=executor_step_id, version=fact.version)
    return data, control, precision


def record_step_dependencies(
    *, store: ArtifactStore, plan: Artifact, step: Artifact, receipt: Artifact,
    phase: str, evidence_ids: tuple[str, ...] = (), control_ids: tuple[str, ...] = (),
    input_ids: tuple[str, ...] = (), output_ids: tuple[str, ...] = (),
    precision: str = "explicit_step_inputs", executor_step_id: str | None = None,
) -> None:
    """Link a planned step to its exact input versions and execution instance."""
    artifacts = {a.artifact_id: a for a in store.all_artifacts()}
    evidence_inputs = [
        {"artifact_id": ref, "logical_id": artifacts[ref].logical_id,
         "version": artifacts[ref].version, "role": role}
        for refs, role in ((evidence_ids, "value"), (control_ids, "control")) for ref in refs
    ]
    upstream_steps = tuple(dict.fromkeys(
        artifacts[ref].content["plan_step_artifact_id"] for ref in input_ids
        if ref in artifacts and isinstance(artifacts[ref].content, dict)
        and "plan_step_artifact_id" in artifacts[ref].content))
    store.trace.emit(
        "phase2_step_dependencies", schema_version=1, plan_artifact_id=plan.artifact_id,
        plan_step_artifact_id=step.artifact_id,
        plan_step_id=step.content.get("id", f"{step.content['step_kind']}:{step.content.get('step_index', 0)}"),
        step_kind=step.content["step_kind"], phase=phase,
        executor_step_id=executor_step_id or receipt.producer_step_id,
        executor_instance_id=f"{store.trace.run_id}:{step.artifact_id}:{receipt.artifact_id}",
        receipt_artifact_id=receipt.artifact_id,
        evidence_artifact_ids=list(evidence_ids), control_evidence_artifact_ids=list(control_ids),
        evidence_inputs=evidence_inputs, upstream_plan_step_artifact_ids=list(upstream_steps),
        input_artifact_ids=list(input_ids),
        output_artifact_ids=list(dict.fromkeys((receipt.artifact_id, *output_ids))),
        dependency_precision=precision,
    )


def find_evidence_impact(
    events: Iterable[dict[str, Any]], evidence_artifact_id: str,
    *, plan_artifact_id: str | None = None, phase: str | None = None,
) -> dict[str, Any]:
    """Return the reachable execution subgraph for one exact evidence version.

    Whole evidence versions are also accepted, conservatively expanding to all
    their facts. Historical versions never alias each other. Legacy traces
    without this schema are rejected instead of reporting a false empty set.
    """
    events = list(events)
    run_ids = {e.get("run_id") for e in events if e.get("run_id") is not None}
    if len(run_ids) > 1:
        raise ValueError("impact_query_requires_one_run")
    branch_ids = {e["branch_id"] for e in events if e.get("event_type") == "recovery_branch_started"}
    if len(branch_ids) > 1:
        raise ValueError("impact_query_requires_one_recovery_branch")
    facts = {e["fact"]["artifact_id"]: e["fact"] for e in events
             if e.get("event_type") == "phase2_evidence_fact_recorded"}
    records = [e for e in events if e.get("event_type") == "phase2_step_dependencies"]
    if not facts or not records:
        raise ValueError("trace_has_no_fine_grained_dependencies; rerun with dependency recording enabled")
    selected_plan_ids = {plan_artifact_id}
    # The final recovery plan commits the outputs computed against its draft.
    # Preserve both exact versions and include their records when querying
    # that final plan; do not alias unrelated historical plans.
    for event in events:
        if (event.get("event_type") == "phase2_subgraph_plan_updated"
                and event.get("corrected_plan_artifact_id") == plan_artifact_id):
            selected_plan_ids.add(event["draft_plan_artifact_id"])
    if plan_artifact_id is not None and not selected_plan_ids.intersection(r["plan_artifact_id"] for r in records):
        raise ValueError("unknown_plan_version")
    if phase is not None and phase not in {r["phase"] for r in records}:
        raise ValueError("unknown_execution_phase")
    roots = {f["content"]["evidence_artifact_id"] for f in facts.values()}
    if evidence_artifact_id not in facts and evidence_artifact_id not in roots:
        raise ValueError("unknown_evidence_version")
    edges = set()
    for fact_id, fact in facts.items():
        edges.add((fact["content"]["evidence_artifact_id"], fact_id, "contains_fact"))
    for event in events:
        if event.get("event_type") == "phase2_evidence_item_recorded":
            edges.add((event["evidence_artifact_id"], event["item_artifact_id"], "contains_observation"))
    for record in records:
        step = record["plan_step_artifact_id"]
        for key, kind in (("evidence_artifact_ids", "evidence_read"),
                          ("control_evidence_artifact_ids", "control_dependency"),
                          ("input_artifact_ids", "step_input")):
            edges.update((node, step, kind) for node in record[key])
        edges.update((step, node, "execution_output") for node in record["output_artifact_ids"])
    children = defaultdict(set)
    for source, target, _ in edges:
        children[source].add(target)
    reachable, pending = {evidence_artifact_id}, [evidence_artifact_id]
    while pending:
        for child in children[pending.pop()]:
            if child not in reachable:
                reachable.add(child)
                pending.append(child)
    selected = [r for r in records if r["plan_step_artifact_id"] in reachable
                and (plan_artifact_id is None or r["plan_artifact_id"] in selected_plan_ids)
                and (phase is None or r["phase"] == phase)]
    # Compute reachability before filtering, so an upstream phase can feed a
    # retained result in a later phase. Output only the selected subgraph.
    parents = defaultdict(set)
    for source, target, _ in edges:
        if source in reachable and target in reachable:
            parents[target].add(source)
    nodes = {evidence_artifact_id}
    pending = [node for r in selected
               for node in (r["plan_step_artifact_id"], *r["output_artifact_ids"])]
    while pending:
        node = pending.pop()
        if node not in nodes:
            nodes.add(node)
            pending.extend(parents[node])
    keys = ("plan_artifact_id", "plan_step_artifact_id", "plan_step_id", "step_kind", "phase",
            "executor_step_id", "executor_instance_id", "receipt_artifact_id", "dependency_precision",
            "evidence_inputs", "upstream_plan_step_artifact_ids")
    affected = [{**{k: r[k] for k in keys},
                 "direct": evidence_artifact_id in r["evidence_artifact_ids"]
                           or evidence_artifact_id in r["control_evidence_artifact_ids"]}
                for r in selected]
    return {"schema_version": 1, "run_id": next(iter(run_ids), None),
            "faulty_evidence_artifact_id": evidence_artifact_id,
            "scope": "recorded_execution_dataflow_and_declared_control",
            "limitation": "Does not prove absence of undeclared LLM prompt influence; legacy source reads are conservative.",
            "affected_plan_steps": affected,
            "affected_executor_steps": [{k: r[k] for k in ("executor_step_id", "executor_instance_id",
                                                          "plan_step_artifact_id", "receipt_artifact_id")}
                                        for r in selected],
            "subgraph": {"nodes": sorted(nodes),
                         "edges": [{"from": a, "to": b, "kind": kind}
                                   for a, b, kind in sorted(edges) if a in nodes and b in nodes]},
            "conservative": any(r["dependency_precision"].startswith("conservative") for r in selected)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list-evidence", action="store_true")
    group.add_argument("--evidence-id", help="Exact evidence_fact:...:vN or task_evidence:vN")
    parser.add_argument("--plan-id")
    parser.add_argument("--phase")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    events = read_jsonl(args.trace)
    try:
        if args.list_evidence:
            result = [{"artifact_id": e["fact"]["artifact_id"], "version": e["fact"]["version"],
                       **e["fact"]["content"]} for e in events
                      if e.get("event_type") == "phase2_evidence_fact_recorded"]
            if not result:
                raise ValueError("trace_has_no_fine_grained_evidence; rerun with dependency recording enabled")
        else:
            result = find_evidence_impact(events, args.evidence_id,
                                          plan_artifact_id=args.plan_id, phase=args.phase)
    except ValueError as error:
        parser.error(str(error))
    output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
