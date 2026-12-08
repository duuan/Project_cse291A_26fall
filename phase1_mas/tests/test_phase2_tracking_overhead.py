"""Offline accounting checks for the saved Phase 2 tracking measurements."""

import json
import tempfile
import unittest
from pathlib import Path

from phase1_mas.phase2_tracking_overhead import measure_point, summarize_overhead


class TrackingOverheadTests(unittest.TestCase):
    def test_trace_byte_accounting_and_mismatch_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            point = Path(directory)
            trace = point / "selective" / "selective_recovery.jsonl"
            trace.parent.mkdir()
            lines = [json.dumps({"event_type": event}) + "\n" for event in
                     ("artifact_written", "state_snapshot", "llm_call_started")]
            trace.write_text("".join(lines), encoding="utf-8")
            result = {
                "task_id": "user_task_0",
                "selective": {
                    "recovery_measurements": {"bookkeeping_overhead_ms": 10.0,
                                              "trace_bytes": trace.stat().st_size,
                                              "trace_event_count": 3},
                    "full_attempt_metrics": {"end_to_end_latency_ms": 1000.0},
                },
            }
            summary = point / "paired_result.json"
            summary.write_text(json.dumps(result), encoding="utf-8")
            measured = measure_point(point)
            self.assertEqual(measured["bytes_by_category"]["artifact_records"], len(lines[0].encode()))
            self.assertEqual(measured["bytes_by_category"]["state_snapshots"], len(lines[1].encode()))
            self.assertEqual(measured["bookkeeping_share_of_latency_percent"], 1.0)
            result["selective"]["recovery_measurements"]["trace_bytes"] += 1
            summary.write_text(json.dumps(result), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "trace_byte_accounting_mismatch"):
                measure_point(point)

    def test_saved_eight_task_measurements_are_complete(self):
        root = Path(__file__).resolve().parents[1] / "results" / "phase2_silent_incorrect_seed42_matched_steps_grid"
        if not root.exists():
            self.skipTest("saved Phase 2 grid is not available")
        report = summarize_overhead(root)
        self.assertEqual(report["totals"]["attempts"], 8)
        self.assertEqual(sum(report["totals"]["bytes_by_category"].values()),
                         report["totals"]["trace_bytes"])
        self.assertGreater(report["totals"]["bookkeeping_ms"], 0)


if __name__ == "__main__":
    unittest.main()
