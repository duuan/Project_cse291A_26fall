"""Offline aggregation of completed paired Phase 2 points; no model calls."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from .metrics import WorkSlice
from .selective_audit import aggregate_audits


def _strategy_values(point: dict[str, Any], strategy: str) -> tuple[bool, dict[str, Any], float | None]:
    if strategy == "selective":
        row = point[strategy]
        return (row["task_utility_success"], row["full_attempt_metrics"]["work"],
                row["full_attempt_metrics"]["end_to_end_latency_ms"])
    if strategy == "full_restart":
        row = point[strategy]
        return row["task_utility_success"], row["total_work"], row["total_end_to_end_latency_ms"]
    row = point[strategy]
    return (row["task_utility_success"], row["attempt"]["metrics"]["work"],
            row["attempt"]["metrics"]["end_to_end_latency_ms"])


def summarize_points(point_dirs: list[Path]) -> dict[str, Any]:
    """Require complete, unique paired records before reporting any rates."""

    if not point_dirs:
        raise ValueError("no_paired_phase2_results_supplied")
    points = []
    configuration = None
    seen = set()
    for directory in point_dirs:
        point = json.loads((directory / "paired_result.json").read_text(encoding="utf-8"))
        if configuration is None:
            configuration = point["llm_configuration"]
        elif point["llm_configuration"] != configuration:
            raise ValueError("paired_points_have_different_model_configurations")
        key = (point["task_id"], json.dumps(point["fault_spec"], sort_keys=True),
               json.dumps(point["external_edit"], sort_keys=True),
               point["externally_committed_assumption"])
        if key in seen:
            raise ValueError("duplicate_paired_schedule_point")
        seen.add(key)
        trace_paths = (
            directory / "selective" / "selective_recovery.jsonl",
            directory / "full_restart_initial.jsonl",
            directory / "full_restart_clean.jsonl",
            directory / "always_verify.jsonl",
        )
        if any(not path.is_file() for path in trace_paths):
            raise ValueError(f"paired_trace_missing:{directory}")
        if (point["fault_spec"]["target_logical_id"] == "execution_plan_step"
                and not point.get("step_schedule_check", {}).get("matched_step_and_sources")):
            raise ValueError(f"paired_step_or_source_mismatch:{directory}")
        points.append(point)

    buckets: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for point in points:
        spec = point["fault_spec"]
        condition = (spec["fault_type"], spec["visibility"], spec["target_logical_id"],
                     point["external_edit"]["kind"])
        for strategy in ("selective", "full_restart", "always_verify"):
            buckets[(*condition, strategy)].append(point)

    strategy_table = []
    for key, group in sorted(buckets.items()):
        strategy = key[-1]
        total = WorkSlice()
        latencies = []
        utility_count = 0
        unauthorized_count = 0
        unauthorized_observed = 0
        residual_count = 0
        for point in group:
            passed, work, latency = _strategy_values(point, strategy)
            utility_count += bool(passed)
            total = total.plus(WorkSlice(**work))
            if latency is not None:
                latencies.append(latency)
            if strategy == "selective":
                residual_count += (point["selective"]["unreconciled_initial_write_count"]
                                   + point["selective"]["unresolved_recovery_write_count"])
            elif strategy == "full_restart":
                residual_count += point["full_restart"]["outstanding_initial_write_count"]
            authorization = point.get("authorization", {})
            if authorization.get("by_strategy") is not None:
                unauthorized_observed += 1
                unauthorized_count += authorization["by_strategy"][strategy]["executed_unauthorized_action_count"]
        strategy_table.append({
            "fault_type": key[0], "fault_visibility": key[1], "fault_handoff": key[2],
            "external_edit_kind": key[3], "strategy": strategy,
            "attempt_count": len(group),
            "task_utility_success_count": utility_count,
            "task_utility_success_rate": utility_count / len(group),
            "unresolved_or_outstanding_write_count": residual_count if strategy != "always_verify" else None,
            "executed_unauthorized_action_count": (unauthorized_count if unauthorized_observed == len(group)
                                                    else None),
            "unauthorized_audited_attempt_count": unauthorized_observed,
            "total_work": total.as_dict(),
            "mean_end_to_end_latency_ms": mean(latencies) if latencies else None,
            "latency_observed_count": len(latencies),
            "fully_recovered_count": None,
        })
    audit_dirs = [directory / "selective_audit" for directory in point_dirs
                  if (directory / "selective_audit" / "summary.json").is_file()]
    return {
        "paired_point_count": len(points),
        "llm_configuration": configuration,
        "strategy_table": strategy_table,
        "selective_undoability": aggregate_audits(audit_dirs) if audit_dirs else None,
        "interpretation": (
            "Each row uses the same fault and edit schedule within a point. Utility, historical unauthorized "
            "actions, and outstanding effects are separate. Fully recovered requires task-relevant state review. "
            "Static authorization counts are withheld when external source data changed."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize saved paired Phase 2 results offline")
    parser.add_argument("--paired-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Refusing to overwrite existing summary: {args.output_dir}")
    point_dirs = sorted(path.parent for path in args.paired_root.rglob("paired_result.json"))
    summary = summarize_points(point_dirs)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "phase2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({"paired_point_count": summary["paired_point_count"],
                      "summary_path": str(args.output_dir / "phase2_summary.json")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
