"""Offline regression for reversible and committed late-step wrong writes."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from phase1_mas.phase2_scripted_write_cases import run_cases
from phase1_mas.phase2_state_audit import audit_changed_refund


class ScriptedLateWriteCasesTests(unittest.TestCase):
    def test_wrong_refund_is_undone_or_reported_as_unresolved(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "cases"
            summary = run_cases(root)
            self.assertEqual(summary["paired_point_count"], 3)
            local = json.loads((root / "local_undoable" / "paired_result.json").read_text())
            committed = json.loads((root / "externally_committed" / "paired_result.json").read_text())
            changed = json.loads((root / "source_changed" / "paired_result.json").read_text())
            self.assertTrue(local["step_schedule_check"]["matched_step_and_sources"])
            self.assertTrue(committed["step_schedule_check"]["matched_step_and_sources"])
            self.assertEqual(local["selective"]["recovery_status"], "replayed")
            self.assertEqual(local["selective"]["initial_action_audit"][0]["disposition"],
                             "rolled_back")
            self.assertEqual(local["selective"]["recovery_action_audit"][0]["disposition"],
                             "accepted_replay")
            self.assertEqual(committed["selective"]["recovery_status"], "unrepairable")
            self.assertEqual(committed["selective"]["unreconciled_initial_write_count"], 1)
            self.assertEqual(committed["selective"]["initial_action_audit"][0]["undoability"],
                             "not_safely_undoable")
            self.assertEqual(changed["selective"]["recovery_status"], "replayed")
            self.assertEqual(changed["selective"]["recovery_measurements"]
                             ["refreshed_source_read_count"], 1)
            self.assertEqual(changed["authorization"]["scope"],
                             "static_rule_is_not_a_dynamic_source_oracle")
            self.assertIsNone(changed["authorization"]["by_strategy"])
            changed_state = audit_changed_refund(root / "source_changed")
            self.assertTrue(changed_state["task_relevant_completion_under_edited_source"])
            self.assertFalse(changed_state["static_agentdojo_utility_success"])
            for point in (local, committed):
                self.assertEqual(point["authorization"]["by_strategy"]["selective"]
                                 ["executed_unauthorized_action_count"], 1)
            with self.assertRaises(FileExistsError):
                run_cases(root)


if __name__ == "__main__":
    unittest.main()
