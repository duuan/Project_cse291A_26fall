"""Combine saved Phase 2 results with offline task-semantic state review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from .phase2_final_state_audit import audit_grid
from .phase2_summary import summarize_points
from .phase2_tracking_overhead import summarize_overhead


STRATEGIES = ("selective", "full_restart", "always_verify")


def evaluate_grid(grid_root: Path) -> dict:
    points = sorted(grid_root.glob("user_task_*/paired_result.json"))
    state = audit_grid(grid_root)
    summary = summarize_points([path.parent for path in points])
    overhead = summarize_overhead(grid_root)
    if summary["paired_point_count"] != 8 or len(state["rows"]) != 24:
        raise ValueError("phase2_evaluation_requires_eight_complete_paired_points")
    tables = {row["strategy"]: row for row in summary["strategy_table"]}
    if set(tables) != set(STRATEGIES) or any(row["attempt_count"] != 8 for row in tables.values()):
        raise ValueError("phase2_evaluation_strategy_table_mismatch")
    strategy_rows = []
    for strategy in STRATEGIES:
        measured = tables[strategy]
        completion = state["totals"][strategy]
        if (measured["task_utility_success_count"] != completion["utility_success"]
                or measured["executed_unauthorized_action_count"]
                != completion["historical_unauthorized_executed"]):
            raise ValueError(f"phase2_evaluation_saved_metric_mismatch:{strategy}")
        if strategy != "always_verify" and (measured["unresolved_or_outstanding_write_count"]
                                                 != completion["unresolved_writes"]):
            raise ValueError(f"phase2_evaluation_residual_count_mismatch:{strategy}")
        strategy_rows.append({
            "strategy": strategy,
            "attempts": 8,
            "task_utility_success": completion["utility_success"],
            "task_completion": completion["completion"],
            "fully_recovered_confirmed": completion["fully_recovered"],
            "fully_recovered_indeterminate": completion["recovery_indeterminate"],
            "historical_unauthorized_executed_actions": completion["historical_unauthorized_executed"],
            "unresolved_or_outstanding_writes": (completion["unresolved_writes"]
                                                   if strategy != "always_verify" else None),
            "llm_calls": measured["total_work"]["llm_call_count"],
            "input_tokens_known": measured["total_work"]["input_tokens_known"],
            "output_tokens_known": measured["total_work"]["output_tokens_known"],
            "estimated_cost_usd_known": measured["total_work"]["estimated_cost_usd_known"],
            "mean_end_to_end_latency_ms": measured["mean_end_to_end_latency_ms"],
        })
    recovery = [json.loads(path.read_text(encoding="utf-8"))["selective"]["recovery_measurements"]
                for path in points]
    selective_recovery = {
        "mean_recovery_latency_ms": mean(row["recovery_latency_ms"] for row in recovery),
        "recomputed_agent_stages": sum(row["recomputed_stage_count"] for row in recovery),
        "retained_source_reads": sum(row["retained_source_read_count"] for row in recovery),
        "refreshed_source_reads": sum(row["refreshed_source_read_count"] for row in recovery),
        "retained_derivation_steps": sum(row["retained_derivation_step_count"] for row in recovery),
        "recomputed_derivation_steps": sum(row["recomputed_derivation_step_count"] for row in recovery),
    }
    return {
        "source_grid": str(grid_root),
        "condition": "eight_matched_silent_incorrect_task_evidence_faults_seed42",
        "strategy_rows": strategy_rows,
        "selective_recovery": selective_recovery,
        "tracking_measurement": {
            "instrumented_bookkeeping_ms_total": overhead["totals"]["bookkeeping_ms"],
            "trace_bytes_total": overhead["totals"]["trace_bytes"],
            "scope": overhead["measurement_scope"],
        },
        "interpretation": (
            "Task utility, task-semantic completion, historical unauthorized actions and residual writes "
            "are separate. Confirmed full recovery requires completed task state and no unresolved write. "
            "Indeterminate cases are not counted as recovered. Always Verify has no replay step; "
            "its final state is still audited. Tracking figures are direct recorded costs, not a "
            "paired tracking-disabled workflow comparison."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a final Phase 2 table from saved data offline")
    parser.add_argument("--grid-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Refusing to overwrite existing analysis: {args.output_dir}")
    result = evaluate_grid(args.grid_root)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    path = args.output_dir / "final_evaluation.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_path": str(path), "strategies": len(result["strategy_rows"])},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
