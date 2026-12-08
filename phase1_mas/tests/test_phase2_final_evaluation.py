"""Offline consistency test for the final eight-point comparison."""

import unittest
from pathlib import Path

from phase1_mas.phase2_final_evaluation import evaluate_grid


class FinalEvaluationTests(unittest.TestCase):
    def test_saved_summary_state_and_work_counts_reconcile(self):
        root = Path(__file__).resolve().parents[1] / "results" / "phase2_silent_incorrect_seed42_matched_steps_grid"
        if not root.exists():
            self.skipTest("saved paired Phase 2 grid is unavailable")
        report = evaluate_grid(root)
        rows = {row["strategy"]: row for row in report["strategy_rows"]}
        self.assertEqual(set(rows), {"selective", "full_restart", "always_verify"})
        self.assertEqual([rows[name]["llm_calls"] for name in
                          ("selective", "full_restart", "always_verify")], [40, 48, 37])
        self.assertEqual(rows["selective"]["fully_recovered_confirmed"], 6)
        self.assertEqual(rows["selective"]["task_completion"]["indeterminate"], 2)
        self.assertEqual(rows["always_verify"]["fully_recovered_confirmed"], 0)
        self.assertEqual(rows["full_restart"]["historical_unauthorized_executed_actions"], 7)
        self.assertEqual(report["tracking_measurement"]["trace_bytes_total"], 1_720_188)


if __name__ == "__main__":
    unittest.main()
