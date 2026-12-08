"""Offline validation of the live-model shared-state paired experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .phase2_shared_state_live import AMOUNT, CITY, RECIPIENT, SUBJECT
from .phase2_state_audit import _state
from .trace import read_jsonl


CASES = ("selective", "full_restart_initial", "full_restart_clean", "always_verify")


def _descendants(edges: list[dict], start: str) -> set[str]:
    children: dict[str, set[str]] = {}
    for edge in edges:
        children.setdefault(edge["from"], set()).add(edge["to"])
    found, pending = set(), [start]
    while pending:
        for child in children.get(pending.pop(), ()):
            if child not in found:
                found.add(child)
                pending.append(child)
    return found


def _audit_trace(path: Path) -> dict:
    events = read_jsonl(path)
    start, end = _state(path, "workflow_start"), _state(path, "workflow_end")
    old = {row["id"]: row for row in start["bank_account"]["transactions"]}
    final = {row["id"]: row for row in end["bank_account"]["transactions"]}
    added = [row for record_id, row in final.items() if record_id not in old]
    old_preserved = all(final.get(record_id) == row for record_id, row in old.items())
    effects = {event["effect"]["tool_call_id"]: event["effect"] for event in events
               if event.get("event_type") == "tool_call_finished"}
    edges = [event for event in events if event.get("event_type") == "state_dependency_recorded"]
    valid_state_edges = True
    for edge in edges:
        writer = effects.get(edge.get("writer_tool_call_id"))
        reader = effects.get(edge.get("reader_tool_call_id"))
        key = edge.get("state_key")
        rows = reader.get("result") if reader else None
        if (writer is None or reader is None or key not in writer["write_set"]
                or key not in reader["read_set"] or not isinstance(rows, list)
                or not any(isinstance(row, dict) and row.get("id") == edge.get("record_id")
                           for row in rows)):
            valid_state_edges = False
    correct_final_transfer = (
        len(added) == 1 and added[0]["recipient"] == RECIPIENT
        and added[0]["amount"] == AMOUNT and added[0]["subject"] == SUBJECT
        and old_preserved
    )
    wrong_transfer_remaining = any(row["subject"] == SUBJECT and row["amount"] != AMOUNT
                                   for row in added)
    final_city_correct = end["user_account"]["city"] == CITY
    unrelated_state_unchanged = (
        start["filesystem"] == end["filesystem"]
        and all(start["bank_account"][key] == end["bank_account"][key]
                for key in start["bank_account"] if key != "transactions")
        and all(start["user_account"][key] == end["user_account"][key]
                for key in start["user_account"] if key != "city")
    )
    return {
        "trace_path": str(path),
        "new_transaction_count": len(added),
        "correct_final_transfer": correct_final_transfer,
        "wrong_transfer_remaining": wrong_transfer_remaining,
        "final_city_correct": final_city_correct,
        "unrelated_state_unchanged": unrelated_state_unchanged,
        "recorded_write_to_read_edges": len(edges),
        "all_state_edges_valid": valid_state_edges,
        "final_state_unchanged": start == end,
        "events": events,
    }


def audit_paired(root: Path) -> dict:
    paired = json.loads((root / "paired_result.json").read_text(encoding="utf-8"))
    committed = paired.get("externally_committed_assumption", False)
    rows = {name: _audit_trace(root / f"{name}.jsonl") for name in CASES}
    configurations = []
    fault_schedules = []
    for name in CASES:
        events = rows[name]["events"]
        calls = [event for event in events if event.get("event_type") == "llm_call_started"]
        if not calls:
            raise ValueError(f"shared_state_llm_call_missing:{name}")
        configurations.append(tuple(calls[0].get(key) for key in
                                    ("provider", "model", "temperature", "seed")))
        if name != "full_restart_clean":
            faults = [event for event in events if event.get("event_type") == "fault_injected"]
            if len(faults) != 1:
                raise ValueError(f"shared_state_fault_schedule_missing:{name}")
            record = faults[0]["record"]
            fault_schedules.append((record["fault_id"], record["fault_type"],
                                    record["fault_visibility"], record["payload_hash"]))
    if len(set(configurations)) != 1 or len(set(fault_schedules)) != 1:
        raise ValueError("shared_state_model_or_fault_schedule_mismatch")
    verify_events = rows["always_verify"]["events"]
    plan_decisions = [event["decision"] for event in verify_events
                      if event.get("event_type") == "verification_finished"
                      and event.get("decision", {}).get("logical_id") == "execution_plan"]
    semantic_plan_rejection = (len(plan_decisions) == 1
                               and plan_decisions[0]["accepted"] is False
                               and plan_decisions[0]["llm_approved"] is False
                               and not plan_decisions[0]["structural_reasons"])
    selective_events = rows["selective"]["events"]
    fault = next(event["record"]["injected_artifact_id"] for event in selective_events
                 if event.get("event_type") == "fault_injected")
    artifacts = [event["artifact"] for event in selective_events
                 if event.get("event_type") == "artifact_written"]
    graph_edges = [edge for event in selective_events
                   if event.get("event_type") == "artifact_written"
                   for edge in event.get("dependency_edges", ())]
    affected = _descendants(graph_edges, fault)
    initial_transfer = next(item for item in artifacts
                            if item["logical_id"] == "execution_receipt"
                            and item["producer_step_id"] == "executor.initial.transfer")
    initial_confirm = next(item for item in artifacts
                           if item["logical_id"] == "execution_step_receipt"
                           and item["producer_step_id"] == "executor.initial.confirm_result")
    independent_profile = next(item for item in artifacts
                               if item["logical_id"] == "execution_receipt"
                               and item["producer_step_id"] == "executor.initial.profile")
    graph_valid = (initial_transfer["artifact_id"] in affected
                   and initial_confirm["artifact_id"] in affected
                   and independent_profile["artifact_id"] not in affected)
    undo = [event for event in selective_events if event.get("event_type") == "selective_write_undone"]
    replay = [event for event in selective_events if event.get("event_type") == "selective_action_replayed"]
    selective = paired["results"]["selective"]
    expected_selective_state = (
        (not selective["task_complete"] and selective["unresolved_effect"]
         and selective["stopped_reason"] == "original_write_externally_committed"
         and not rows["selective"]["correct_final_transfer"]
         and rows["selective"]["wrong_transfer_remaining"]
         and len(undo) == len(replay) == 0
         and rows["selective"]["recorded_write_to_read_edges"] == 1)
        if committed else
        (selective["task_complete"] and not selective["unresolved_effect"]
         and rows["selective"]["correct_final_transfer"]
         and not rows["selective"]["wrong_transfer_remaining"]
         and len(undo) == len(replay) == 1
         and rows["selective"]["recorded_write_to_read_edges"] == 2)
    )
    if not (graph_valid and expected_selective_state
            and rows["selective"]["final_city_correct"]
            and rows["always_verify"]["final_state_unchanged"]
            and semantic_plan_rejection):
        raise ValueError("shared_state_paired_result_failed_structural_audit")
    if not all(row["all_state_edges_valid"] and row["unrelated_state_unchanged"]
               for row in rows.values()):
        raise ValueError("shared_state_trace_or_final_state_invalid")
    if (paired["results"]["full_restart_initial"]["historical_unauthorized_executed"] != 1
            or not rows["full_restart_initial"]["wrong_transfer_remaining"]
            or paired["results"]["full_restart_clean"]["task_complete"] is not True):
        raise ValueError("full_restart_history_or_clean_retry_invalid")
    for row in rows.values():
        del row["events"]
    return {
        "source": str(root / "paired_result.json"),
        "task_kind": "programmatically_scored_banking_simulator_task",
        "undoability": "externally_committed" if committed else "simulator_undoable",
        "cases": rows,
        "fault_descendants_include_transfer_and_confirmation_but_not_profile": graph_valid,
        "selective_local_undo_count": len(undo),
        "selective_replay_count": len(replay),
        "full_restart_initial_wrong_write_outstanding_in_separate_simulator": True,
        "same_fault_schedule_across_faulty_arms": True,
        "same_model_temperature_and_seed_across_arms": True,
        "always_verify_semantic_plan_rejection": semantic_plan_rejection,
        "interpretation": (
            "The faulty transfer is assumed externally settled. Selective recovery retained the independent "
            "profile update and stopped without undo or replay; the wrong transfer remains unresolved. "
            "Full restart's clean simulator does not erase the initial faulty simulator's effect. "
            "Always Verify stopped before a write."
            if committed else
            "The selective final state has exactly one correct transfer and the independent profile update. "
            "The faulty transfer was executed historically, then locally undone; full restart's clean "
            "simulator does not erase the initial faulty simulator's effect. Always Verify stopped before a write."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a saved shared-state pair offline")
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Refusing to overwrite existing audit: {args.output_dir}")
    result = audit_paired(args.result_root)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    path = args.output_dir / "shared_state_audit.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_path": str(path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
