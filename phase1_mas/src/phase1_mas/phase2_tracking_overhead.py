"""Summarize recorded Phase 2 bookkeeping time and trace size offline.

These are direct instrumentation and file-size measurements, not a paired
tracking-on versus tracking-off latency experiment.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median


ARTIFACT_EVENTS = frozenset({"artifact_written", "artifact_read"})
STATE_DEPENDENCY_EVENTS = frozenset({"state_dependency_recorded"})
PHASE2_DEPENDENCY_EVENTS = frozenset({
    "phase2_evidence_item_recorded", "phase2_plan_step_resolved",
    "phase2_dependency_invalidation", "phase2_derivation_step_executed",
})


def _category(event_type: str) -> str:
    if event_type == "state_snapshot":
        return "state_snapshots"
    if event_type in ARTIFACT_EVENTS:
        return "artifact_records"
    if event_type in STATE_DEPENDENCY_EVENTS:
        return "state_dependency_records"
    if event_type in PHASE2_DEPENDENCY_EVENTS:
        return "phase2_dependency_records"
    return "other_trace_events"


def measure_point(point_dir: Path) -> dict:
    point = json.loads((point_dir / "paired_result.json").read_text(encoding="utf-8"))
    trace_path = point_dir / "selective" / "selective_recovery.jsonl"
    measurements = point["selective"]["recovery_measurements"]
    elapsed_ms = point["selective"]["full_attempt_metrics"]["end_to_end_latency_ms"]
    bookkeeping_ms = measurements["bookkeeping_overhead_ms"]
    if bookkeeping_ms is None or elapsed_ms is None or elapsed_ms <= 0:
        raise ValueError(f"missing_instrumented_timing:{point_dir}")
    bytes_by_category: Counter[str] = Counter()
    events_by_category: Counter[str] = Counter()
    with trace_path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            category = _category(json.loads(line)["event_type"])
            bytes_by_category[category] += len(line)
            events_by_category[category] += 1
    trace_bytes = trace_path.stat().st_size
    if sum(bytes_by_category.values()) != trace_bytes or trace_bytes != measurements["trace_bytes"]:
        raise ValueError(f"trace_byte_accounting_mismatch:{point_dir}")
    if sum(events_by_category.values()) != measurements["trace_event_count"]:
        raise ValueError(f"trace_event_accounting_mismatch:{point_dir}")
    return {
        "task_id": point["task_id"],
        "trace_path": str(trace_path),
        "bookkeeping_ms": bookkeeping_ms,
        "end_to_end_latency_ms": elapsed_ms,
        "bookkeeping_share_of_latency_percent": 100 * bookkeeping_ms / elapsed_ms,
        "trace_bytes": trace_bytes,
        "trace_event_count": sum(events_by_category.values()),
        "bytes_by_category": dict(bytes_by_category),
        "events_by_category": dict(events_by_category),
    }


def summarize_overhead(grid_root: Path) -> dict:
    points = sorted(grid_root.glob("user_task_*/paired_result.json"))
    expected = {f"user_task_{number}" for number in (0, 2, 3, 6, 11, 12, 13, 14)}
    if {path.parent.name for path in points} != expected:
        raise ValueError("expected_exact_eight_task_phase2_grid")
    rows = [measure_point(path.parent) for path in points]
    bytes_by_category: Counter[str] = Counter()
    events_by_category: Counter[str] = Counter()
    for row in rows:
        bytes_by_category.update(row["bytes_by_category"])
        events_by_category.update(row["events_by_category"])
    total_bytes = sum(row["trace_bytes"] for row in rows)
    total_bookkeeping = sum(row["bookkeeping_ms"] for row in rows)
    total_elapsed = sum(row["end_to_end_latency_ms"] for row in rows)
    return {
        "source_grid": str(grid_root),
        "scope": "eight_saved_selective_recovery_attempts",
        "measurement_scope": "trace_emit_and_artifact_store_read_write_only",
        "rows": rows,
        "totals": {
            "attempts": len(rows),
            "trace_bytes": total_bytes,
            "trace_events": sum(row["trace_event_count"] for row in rows),
            "bytes_by_category": dict(bytes_by_category),
            "events_by_category": dict(events_by_category),
            "bookkeeping_ms": total_bookkeeping,
            "mean_bookkeeping_ms": mean(row["bookkeeping_ms"] for row in rows),
            "median_bookkeeping_ms": median(row["bookkeeping_ms"] for row in rows),
            "bookkeeping_share_of_total_latency_percent": 100 * total_bookkeeping / total_elapsed,
            "mean_trace_bytes": mean(row["trace_bytes"] for row in rows),
        },
        "limitations": [
            "No paired tracking-disabled run exists, so these values are not incremental tracking overhead.",
            "Bookkeeping timing covers trace emission and ArtifactStore read/write, not every dependency operation.",
            "Trace categories describe serialized bytes; they do not imply those bytes could all be removed.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize recorded Phase 2 tracing costs offline")
    parser.add_argument("--grid-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Refusing to overwrite existing analysis: {args.output_dir}")
    result = summarize_overhead(args.grid_root)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    path = args.output_dir / "tracking_overhead.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_path": str(path), "totals": result["totals"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
