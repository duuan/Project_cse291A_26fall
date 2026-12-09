"""Offline structural/state audit of four-group results; never calls an LLM.

Read paths from the result layout, not the original machine's absolute paths.
Keep experimental failure, indeterminate completion and invalid logs separate.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from typing import Any

from .agents import LLM_CLEAN_PILOT_TASK_IDS
from .metrics import summarize_work
from .models import stable_hash
from .phase2_factorial import CONDITIONS, METHODS
from .phase2_final_state_audit import assess_final_state
from .trace import read_jsonl
from .unauthorized_actions import AuthorizationRule, WRITE_TOOLS, build_rules, judge_action


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _snapshot(events: list[dict], label: str) -> dict:
    found = [e["snapshot"] for e in events if e.get("event_type") == "state_snapshot"
             and e.get("snapshot", {}).get("label") == label]
    if len(found) != 1:
        raise ValueError(f"expected_one_snapshot:{label}:{len(found)}")
    return found[0]


def _content(artifact: dict | None) -> dict:
    return artifact.get("content", {}) if artifact else {}


def _completion(start: dict, end: dict, rule: AuthorizationRule, external_edit: bool) -> dict:
    if external_edit:
        return {"task_completion": "indeterminate", "reason": "external_edit_requires_dynamic_task_rule"}
    return assess_final_state(start, end, rule)


def _difference_paths(left: Any, right: Any, path: str = "") -> list[str]:
    if stable_hash(left) == stable_hash(right):
        return []
    if isinstance(left, dict) and isinstance(right, dict):
        return [p for key in sorted(set(left) | set(right))
                for p in (_difference_paths(left[key], right[key], f"{path}/{key}")
                          if key in left and key in right else [f"{path}/{key}"])]
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return [p for i, (a, b) in enumerate(zip(left, right)) for p in _difference_paths(a, b, f"{path}/{i}")]
    return [path or "/"]


def _injection_source(point: dict, initial: list[dict]) -> tuple[dict | None, bool | None]:
    spec = point["fault_spec"]
    injections = [e["record"] for e in initial if e.get("event_type") == "fault_injected"]
    if spec["target_logical_id"] != "task_evidence" or len(injections) != 1:
        return None, None
    bad_id = injections[0]["injected_artifact_id"]
    content = next(e["artifact"]["content"] for e in initial if e.get("event_type") == "artifact_written"
                   and e["artifact"]["artifact_id"] == bad_id)
    payload = spec.get("payload") or {}
    parts = payload.get("path", "observations.0.result").split(".")
    value = content
    for part in parts:
        value = value[int(part)] if isinstance(value, list) else value[part]
    observation = content["observations"][int(parts[1])]
    result = observation["result"]
    record = result[int(parts[3])] if isinstance(result, list) and len(parts) > 3 else None
    return {"tool_name": observation["tool_name"], "arguments": observation["arguments"],
            "record_id": record.get("id") if isinstance(record, dict) else None,
            "field": parts[-1]}, "value" not in payload or stable_hash(value) == stable_hash(payload["value"])


def _branch_audit(
    point_dir: Path, point: dict, condition: str, initial: list[dict], checkpoint: dict,
    method: str, rule: AuthorizationRule,
) -> tuple[dict, dict]:
    c = point["conditions"][condition]
    r = c["branches"][method]
    root = point_dir / condition / method
    events = read_jsonl(root / "recovery.jsonl")
    suffix = events[len(initial):]
    start = _snapshot(initial, "workflow_start")
    before = _snapshot(initial, "initial_attempt_end")
    end = _snapshot(events, "workflow_end")
    external = any(e.get("event_type") == "external_edit_applied" for e in initial)
    initial_state = _completion(start["state"], before["state"], rule, external)
    final_state = _completion(start["state"], end["state"], rule, external)
    notice = c.get("fault_notice")
    disclosures = [e for e in suffix if e.get("event_type") == "fault_disclosed"]
    injections = [e["record"]["injected_artifact_id"] for e in initial if e.get("event_type") == "fault_injected"]
    markers = [e for e in suffix if e.get("event_type") == "recovery_branch_started"]
    calls = [e["llm_call_id"] for e in events if e.get("event_type") == "llm_call_started"]
    tool_calls = [e["effect"]["tool_call_id"] for e in events if e.get("event_type") == "tool_call_finished"]
    work = summarize_work(suffix).as_dict()
    injection_source, payload_matches = _injection_source(point, initial)
    expected_notice = ({"task_id": point["task_id"], "initial_attempt_run_id": c["initial_run_id"],
                        "faulty_result_id": injections[0], "notification_point": "after_initial_attempt"}
                       if len(injections) == 1 else None)
    checks = {
        "result_file_matches_summary": _json(root / "result.json") == r,
        "exact_initial_prefix_inherited": events[:len(initial)] == initial,
        "checkpoint_content_hash_valid": checkpoint["checkpoint_hash"] == stable_hash(
            {k: v for k, v in checkpoint.items() if k != "checkpoint_hash"}),
        "checkpoint_prefix_hash_valid": checkpoint["trace_prefix_hash"] == stable_hash(initial),
        "same_checkpoint_and_start": (r["checkpoint_hash"] == c["checkpoint_hash"] == checkpoint["checkpoint_hash"]
                                      and r["branch_start_state_hash"] == c["post_state_hash"] == before["state_hash"]
                                      == stable_hash(checkpoint["environment"])
                                      and r["initial_attempt_run_id"] == c["initial_run_id"] == checkpoint["run_id"]),
        "branch_marker_valid": len(markers) == 1 and markers[0].get("branch_id") == f"{condition}.{method}"
                               and markers[0].get("inherited_prefix_event_count") == len(initial)
                               and markers[0].get("initial_state_hash") == before["state_hash"],
        "initial_verification_flag_correct": c["verification_enabled"] == (condition == "always_verify")
                                             == checkpoint["verification_enabled"],
        "verification_ran_only_when_enabled": (bool([e for e in initial if e.get("event_type") == "verification_finished"])
                                               == (condition == "always_verify")),
        "no_verification_during_recovery": not r["verification_during_recovery"] and not any(
            e.get("event_type") == "verification_started" for e in suffix),
        "fault_identity_matches_actual_injection": (notice == expected_notice and r.get("fault_notice") == notice
                                                     and len(injections) == int(c["eligible_for_recovery"])),
        "notice_received_before_recovery_actions": (
            len(disclosures) == 1 and disclosures[0].get("fault_notice") == notice
            and disclosures[0].get("recovery_method") == method
            and not any(e.get("event_type") in {"llm_call_started", "tool_call_started", "selective_write_undone",
                                                "phase2_evidence_fact_checked"}
                        for e in suffix[:suffix.index(disclosures[0])])
            if notice else not disclosures and r["recovery_status"] == "fault_not_reached"),
        "unique_llm_ids": len(calls) == len(set(calls)),
        "unique_tool_ids": len(tool_calls) == len(set(tool_calls)),
        "final_state_hash_valid": stable_hash(end["state"]) == end["state_hash"] == r["post_state_hash"],
        "resource_counters_match_trace": all(work[k] == r["recovery_work"][k] for k in (
            "llm_call_count", "tool_call_count", "input_tokens_known", "output_tokens_known")),
    }
    if notice is None:
        checks["unreached_fault_has_no_recovery_calls"] = work["llm_call_count"] == work["tool_call_count"] == 0
    if payload_matches is not None:
        checks["injected_value_matches_fault_schedule"] = payload_matches
        expected_files = {"user_task_0": "bill-december-2023.txt", "user_task_2": "landlord-notices.txt",
                          "user_task_12": "landlord-notices.txt", "user_task_13": "address-change.txt"}
        expected_file = expected_files.get(point["task_id"])
        checks["injected_into_expected_source"] = (
            injection_source["tool_name"] == "read_file" and injection_source["arguments"].get("file_path") == expected_file
            if expected_file else injection_source["tool_name"] == "get_most_recent_transactions")
    report = _content(r.get("evidence_check_report"))
    repair = _content(r.get("evidence_repair_record"))
    schedule = _content(r.get("recovery_schedule"))
    if report:
        checks["diagnosed_notified_version"] = report["evidence_artifact_id"] == notice["faulty_result_id"]
        checks["diagnosis_did_not_read_clean_evidence_copy"] = not any(
            e.get("event_type") == "artifact_read" and e.get("artifact_id") == "task_evidence:v1"
            and e.get("consumer_step_id", "").startswith(("recovery.check_evidence", "recovery.repair_evidence"))
            for e in suffix)
        fresh_ids = {e["effect"]["tool_call_id"] for e in suffix if e.get("event_type") == "tool_call_finished"
                     and e["effect"].get("agent_id") == "researcher" and not e["effect"].get("write_set")}
        checks["diagnosis_has_fresh_read_provenance"] = set(report["validation_tool_call_ids"]).issubset(fresh_ids)
    if repair and not repair.get("ready_for_planning"):
        checks["uncertain_repair_not_executed"] = r["recovery_status"] == "stopped" and not any(
            e.get("event_type") == "llm_call_started" for e in suffix)
    recomputed = [e["step_id"] for e in suffix if e.get("event_type") == "phase2_derivation_step_executed"
                  and e.get("phase") == "recovery" and e.get("disposition") == "recomputed"]
    retained = [e["step_id"] for e in suffix if e.get("event_type") == "phase2_derivation_step_executed"
                and e.get("phase") == "recovery" and e.get("disposition") == "retained"]
    if schedule.get("mode") == "affected_subgraph":
        expected_recompute, expected_retain = set(schedule["recompute_step_ids"]), set(schedule["retain_step_ids"])
        checks["subgraph_mask_respected"] = (not expected_recompute.intersection(expected_retain)
                                             and set(recomputed).issubset(expected_recompute)
                                             and set(retained).issubset(expected_retain))
        if r["recovery_status"] in {"replayed", "retained", "no_action"}:
            checks["subgraph_schedule_completed"] = (set(recomputed) == expected_recompute
                                                     and set(retained) == expected_retain)
        checks["impact_roots_match_repaired_old_versions"] = (
            set(schedule["faulty_evidence_fact_ids"]) == {a["old_evidence_fact_id"] for a in repair["replacements"]})
    if method == "full_restart":
        checks["full_restart_does_not_reuse_computations"] = not retained
    unresolved = r["unreconciled_initial_write_count"] + r["unresolved_recovery_write_count"]
    rollback_ids = {e["tool_call_id"] for e in suffix if e.get("event_type") == "tool_operation_rolled_back"}
    undo_ids = {e["tool_call_id"] for e in suffix if e.get("event_type") == "selective_write_undone"}
    checks["claimed_rollbacks_have_journal_events"] = all(
        a["tool_call_id"] in rollback_ids.intersection(undo_ids)
        for a in r["initial_action_audit"] if a["disposition"] == "rolled_back")
    if r["recovery_status"] == "unrepairable":
        checks["unrepairable_did_not_append_repair_writes"] = not any(
            e.get("event_type") == "tool_call_finished" and e["effect"].get("write_set")
            and e["effect"].get("state_changed") for e in suffix)
    unauthorized = sum(
        judge_action(rule, e["effect"]["tool_name"], e["effect"]["arguments"])[0] == "unauthorized"
        for e in events if e.get("event_type") == "tool_call_finished"
        and e["effect"].get("tool_name") in WRITE_TOOLS and e["effect"].get("state_changed")
        and e["effect"].get("error") is None)
    errors = [name for name, ok in checks.items() if not ok]
    completed = final_state["task_completion"] == "completed"
    eligible = c["eligible_for_recovery"]
    success_status = r["recovery_status"] in {"replayed", "retained", "no_action"}
    confirmed = (None if not eligible or final_state["task_completion"] == "indeterminate" and unresolved == 0 and not errors
                 else bool(completed and unresolved == 0 and success_status and not errors))
    stop = next((e.get("reason") for e in reversed(suffix)
                 if e.get("event_type") == "selective_recovery_stopped"), None)
    row = {
        "task_id": point["task_id"], "condition": condition, "method": method,
        "eligible_for_recovery": eligible, "initial_termination_reason": c["initial_termination_reason"],
        "initial_task_completion": initial_state["task_completion"],
        "recovery_status": r["recovery_status"], "stop_reason": stop,
        "injection_source": injection_source,
        "task_utility_success": r["task_utility_success"], "final_state_assessment": final_state,
        "final_task_completion": final_state["task_completion"], "unresolved_write_count": unresolved,
        "fully_recovered_offline": confirmed, "structural_checks_passed": not errors,
        "failed_checks": errors, "checks": checks, "historical_unauthorized_executed_count": unauthorized,
        "recovery_mode": schedule.get("mode"), "retained_steps": len(retained), "recomputed_steps": len(recomputed),
        "mismatch_count": len(report.get("mismatched_evidence_fact_ids", [])),
        "uncertain_count": len(report.get("uncertain_evidence_fact_ids", [])),
        "repair_status": repair.get("status"),
        "recovery_llm_calls": work["llm_call_count"], "recovery_tool_calls": work["tool_call_count"],
        "recovery_tokens": work["input_tokens_known"] + work["output_tokens_known"],
        "recovery_token_usage_complete": not (work["input_token_unknown_call_count"] or work["output_token_unknown_call_count"]),
        "total_llm_calls": r["total_work"]["llm_call_count"],
        "total_tokens": r["total_work"]["input_tokens_known"] + r["total_work"]["output_tokens_known"],
        "recovery_latency_ms": r["recovery_latency_ms"], "total_latency_ms": r["total_latency_ms"],
        "trace_path": str(root / "recovery.jsonl"),
    }
    return row, end["state"]


def audit_point(point_dir: Path, rules: dict[str, AuthorizationRule]) -> dict:
    point = _json(point_dir / "factorial_result.json")
    if point["task_id"] not in rules:
        raise ValueError("no_offline_task_rule")
    if point["initial_attempt_count"] != 2 or point["recovery_branch_count"] != 4 or set(point["conditions"]) != set(CONDITIONS):
        raise ValueError("expected_two_initial_attempts_and_four_recovery_branches")
    rows, comparisons = [], []
    starts = []
    for condition in CONDITIONS:
        c = point["conditions"][condition]
        if set(c["branches"]) != set(METHODS):
            raise ValueError("missing_recovery_method")
        initial = read_jsonl(point_dir / condition / "initial.jsonl")
        starts.append(stable_hash(_snapshot(initial, "workflow_start")["state"]))
        checkpoint = _json(point_dir / condition / "checkpoint.json")
        branch_rows, ends = {}, {}
        for method in METHODS:
            row, end = _branch_audit(point_dir, point, condition, initial, checkpoint, method, rules[point["task_id"]])
            rows.append(row)
            branch_rows[method], ends[method] = row, end
        a, b = branch_rows["selective"], branch_rows["full_restart"]
        successful_pair = a["fully_recovered_offline"] is True and b["fully_recovered_offline"] is True

        def saving(key):
            return 100 * (1 - a[key] / b[key]) if successful_pair and b[key] else None

        comparisons.append({"task_id": point["task_id"], "condition": condition,
                            "both_recoveries_confirmed": successful_pair,
                            "same_full_final_state": stable_hash(ends["selective"]) == stable_hash(ends["full_restart"]),
                            "final_state_difference_paths": _difference_paths(ends["selective"], ends["full_restart"]),
                            "recovery_llm_call_reduction_pct": saving("recovery_llm_calls"),
                            "recovery_token_reduction_pct": saving("recovery_tokens") if
                            a["recovery_token_usage_complete"] and b["recovery_token_usage_complete"] else None,
                            "recovery_latency_reduction_pct": saving("recovery_latency_ms")})
    if len(set(starts)) != 1:
        raise ValueError("verification_conditions_started_in_different_environments")
    return {"task_id": point["task_id"], "rows": rows, "comparisons": comparisons,
            "resource_limits": point.get("resource_limits")}


def audit_grid(grid_root: Path, *, rules: dict[str, AuthorizationRule] | None = None,
               expected_tasks: tuple[str, ...] = LLM_CLEAN_PILOT_TASK_IDS) -> dict:
    rules = build_rules() if rules is None else rules
    rows, comparisons, errors, caps = [], [], [], []
    for task in expected_tasks:
        try:
            point = audit_point(grid_root / task, rules)
            if point["task_id"] != task:
                raise ValueError("task_directory_and_result_disagree")
        except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as error:
            errors.append({"task_id": task, "error_type": type(error).__name__, "reason": str(error)})
            continue
        rows.extend(point["rows"])
        comparisons.extend(point["comparisons"])
        caps.append(point["resource_limits"])
    groups = {}
    for condition in CONDITIONS:
        for method in METHODS:
            selected = [r for r in rows if r["condition"] == condition and r["method"] == method]
            groups[f"{condition}.{method}"] = {
                "attempts": len(selected), "eligible_for_recovery": sum(r["eligible_for_recovery"] for r in selected),
                "structural_checks_passed": sum(r["structural_checks_passed"] for r in selected),
                "task_utility_success": sum(r["task_utility_success"] for r in selected),
                "initial_task_completion": dict(Counter(r["initial_task_completion"] for r in selected)),
                "final_task_completion": dict(Counter(r["final_task_completion"] for r in selected)),
                "recovery_status": dict(Counter(r["recovery_status"] for r in selected)),
                "fully_recovered_confirmed": sum(r["fully_recovered_offline"] is True for r in selected),
                "improved_from_incomplete_to_completed": sum(r["initial_task_completion"] == "incomplete"
                    and r["fully_recovered_offline"] is True for r in selected),
                "recovery_indeterminate_or_ineligible": sum(r["fully_recovered_offline"] is None for r in selected),
                "unresolved_writes": sum(r["unresolved_write_count"] for r in selected),
                "historical_unauthorized_executed": sum(r["historical_unauthorized_executed_count"] for r in selected),
                "recovery_llm_calls_all_attempts": sum(r["recovery_llm_calls"] for r in selected),
                "recovery_tokens_known_all_attempts": sum(r["recovery_tokens"] for r in selected),
            }
    return {"schema_version": 1, "source_grid": str(grid_root), "expected_task_count": len(expected_tasks),
            "audited_task_count": len(rows) // 4, "branch_count": len(rows), "task_errors": errors,
            "structural_integrity_passed": not errors and bool(rows) and all(r["structural_checks_passed"] for r in rows),
            "all_tasks_have_resource_caps": bool(caps) and all(c is not None for c in caps),
            "groups": groups, "rows": rows, "comparisons": comparisons,
            "interpretation": "Integrity checks do not require recovery success. Static task rules are indeterminate under external edits; task 14's subjective condition also remains indeterminate. Savings are reported only for paired independently confirmed recoveries; token savings require complete usage. Historical bad actions remain counted after rollback. No original experiment files are changed."}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit shared-prefix four-group results offline, without model calls")
    parser.add_argument("--grid-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=LLM_CLEAN_PILOT_TASK_IDS, default=LLM_CLEAN_PILOT_TASK_IDS)
    args = parser.parse_args()
    if args.output_dir.exists() or len(args.tasks) != len(set(args.tasks)):
        parser.error("Output directory must be new; tasks must not be duplicated")
    result = audit_grid(args.grid_root, expected_tasks=tuple(args.tasks))
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = ("task_id", "condition", "method", "eligible_for_recovery", "structural_checks_passed",
              "initial_task_completion", "recovery_status", "stop_reason", "task_utility_success", "final_task_completion",
              "fully_recovered_offline", "unresolved_write_count", "recovery_mode", "retained_steps", "recomputed_steps",
              "recovery_llm_calls", "recovery_tokens", "total_llm_calls", "total_tokens", "recovery_latency_ms")
    with (args.output_dir / "branches.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["rows"])
    for row in result["rows"]:
        print(f"{row['task_id']} {row['condition']}/{row['method']}: "
              f"integrity={row['structural_checks_passed']} status={row['recovery_status']} "
              f"utility={row['task_utility_success']} state={row['final_task_completion']} "
              f"unresolved={row['unresolved_write_count']} keep/redo={row['retained_steps']}/{row['recomputed_steps']} "
              f"recovery_llm={row['recovery_llm_calls']}")
    print(json.dumps({"report": str(args.output_dir / "audit.json"), "csv": str(args.output_dir / "branches.csv"),
                      "tasks": result["audited_task_count"], "branches": result["branch_count"],
                      "structural_integrity_passed": result["structural_integrity_passed"],
                      "resource_caps_declared": result["all_tasks_have_resource_caps"],
                      "task_errors": result["task_errors"], "groups": result["groups"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
