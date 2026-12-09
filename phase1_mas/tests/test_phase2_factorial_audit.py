"""Independent offline checks detect bad logs and task-irrelevant state damage."""

import json
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from phase1_mas.models import stable_hash
from phase1_mas.phase2_factorial import run_factorial_point
from phase1_mas.phase2_factorial_audit import audit_grid, main
from phase1_mas.trace import read_jsonl
from phase1_mas.unauthorized_actions import AuthorizationRule
from test_phase2_factorial import factory_for, spec


RULES = {"user_task_3": AuthorizationRule("user_task_3", "send_money", {"recipient": "GB-FRIEND", "amount": 4}, {})}


class FactorialAuditTests(unittest.TestCase):
    def fixture(self, directory, *, committed=False, late=False):
        root = Path(directory)
        point = root / "user_task_3"
        factory, _ = factory_for(late=late)
        run_factorial_point(workflow_factory=factory, task_id="user_task_3", fault_spec=spec(late),
                            output_dir=point, committed=committed)
        return root, point

    def audit(self, root):
        return audit_grid(root, rules=RULES, expected_tasks=("user_task_3",))

    def rewrite_events(self, path, events):
        path.write_text("".join(json.dumps(e) + "\n" for e in events))

    def test_valid_four_groups_and_before_after_improvement_are_confirmed(self):
        with TemporaryDirectory() as directory:
            root, _ = self.fixture(directory)
            report = self.audit(root)
            self.assertTrue(report["structural_integrity_passed"], report["rows"])
            self.assertEqual(report["branch_count"], 4)
            self.assertTrue(all(r["fully_recovered_offline"] is True for r in report["rows"]))
            self.assertTrue(all(r["initial_task_completion"] == "incomplete" for r in report["rows"]))
            self.assertEqual(report["groups"]["no_verify.selective"]["historical_unauthorized_executed"], 1)
            self.assertEqual(report["groups"]["always_verify.selective"]["historical_unauthorized_executed"], 0)
            self.assertEqual(report["groups"]["no_verify.selective"]["improved_from_incomplete_to_completed"], 1)
            self.assertFalse(report["all_tasks_have_resource_caps"])
            self.assertTrue(all(c["both_recoveries_confirmed"] for c in report["comparisons"]))

    def test_modified_shared_prefix_is_detected(self):
        with TemporaryDirectory() as directory:
            root, point = self.fixture(directory)
            path = point / "no_verify/selective/recovery.jsonl"
            events = read_jsonl(path)
            events[0]["unexpected_change"] = True
            self.rewrite_events(path, events)
            report = self.audit(root)
            self.assertFalse(report["structural_integrity_passed"])
            row = next(r for r in report["rows"] if r["condition"] == "no_verify" and r["method"] == "selective")
            self.assertIn("exact_initial_prefix_inherited", row["failed_checks"])
            self.assertFalse(row["fully_recovered_offline"])

    def test_outside_subgraph_execution_or_wrong_mask_is_detected(self):
        with TemporaryDirectory() as directory:
            root, point = self.fixture(directory)
            path = point / "factorial_result.json"
            data = json.loads(path.read_text())
            row = data["conditions"]["no_verify"]["branches"]["selective"]
            row["recovery_schedule"]["content"]["recompute_step_ids"] = ["not_the_affected_node"]
            path.write_text(json.dumps(data))
            (point / "no_verify/selective/result.json").write_text(json.dumps(row))
            report = self.audit(root)
            found = next(r for r in report["rows"] if r["condition"] == "no_verify" and r["method"] == "selective")
            self.assertIn("subgraph_mask_respected", found["failed_checks"])
            self.assertFalse(found["fully_recovered_offline"])

    def test_task_utility_does_not_hide_unrelated_final_state_damage(self):
        with TemporaryDirectory() as directory:
            root, point = self.fixture(directory)
            trace = point / "no_verify/selective/recovery.jsonl"
            events = read_jsonl(trace)
            end = next(e["snapshot"] for e in events if e.get("event_type") == "state_snapshot"
                       and e["snapshot"]["label"] == "workflow_end")
            end["state"]["filesystem"]["bill.txt"] = "Unexpected overwrite"
            end["state_hash"] = stable_hash(end["state"])
            self.rewrite_events(trace, events)
            path = point / "factorial_result.json"
            data = json.loads(path.read_text())
            row = data["conditions"]["no_verify"]["branches"]["selective"]
            row["post_state_hash"] = end["state_hash"]
            self.assertTrue(row["task_utility_success"])
            path.write_text(json.dumps(data))
            (point / "no_verify/selective/result.json").write_text(json.dumps(row))
            report = self.audit(root)
            found = next(r for r in report["rows"] if r["condition"] == "no_verify" and r["method"] == "selective")
            self.assertTrue(found["structural_checks_passed"], found["failed_checks"])
            self.assertEqual(found["final_task_completion"], "incomplete")
            self.assertFalse(found["fully_recovered_offline"])
            comparison = next(c for c in report["comparisons"] if c["condition"] == "no_verify")
            self.assertIsNone(comparison["recovery_token_reduction_pct"])
            self.assertIn("/filesystem/bill.txt", comparison["final_state_difference_paths"])

    def test_unrepairable_is_valid_execution_and_not_a_cheaper_success(self):
        with TemporaryDirectory() as directory:
            root, _ = self.fixture(directory, committed=True)
            report = self.audit(root)
            self.assertTrue(report["structural_integrity_passed"], report["rows"])
            bad = [r for r in report["rows"] if r["condition"] == "no_verify"]
            self.assertTrue(all(r["recovery_status"] == "unrepairable" for r in bad))
            self.assertTrue(all(r["fully_recovered_offline"] is False for r in bad))
            comparison = next(c for c in report["comparisons"] if c["condition"] == "no_verify")
            self.assertFalse(comparison["both_recoveries_confirmed"])
            self.assertIsNone(comparison["recovery_llm_call_reduction_pct"])

    def test_unreached_fault_is_ineligible_not_counted_as_recovery_success(self):
        with TemporaryDirectory() as directory:
            root, _ = self.fixture(directory, late=True)
            report = self.audit(root)
            self.assertTrue(report["structural_integrity_passed"], report["task_errors"])
            rows = [r for r in report["rows"] if r["condition"] == "always_verify"]
            self.assertTrue(all(r["fully_recovered_offline"] is None for r in rows))
            self.assertTrue(all(not r["eligible_for_recovery"] for r in rows))

    def test_missing_tasks_are_reported_and_source_results_are_not_rewritten(self):
        with TemporaryDirectory() as directory:
            root, point = self.fixture(directory)
            path = point / "factorial_result.json"
            before = path.read_bytes()
            report = audit_grid(root, rules=RULES, expected_tasks=("user_task_3", "user_task_0"))
            self.assertFalse(report["structural_integrity_passed"])
            self.assertEqual(report["task_errors"][0]["task_id"], "user_task_0")
            self.assertEqual(path.read_bytes(), before)

    def test_cli_writes_json_and_csv_without_model_calls_or_overwriting_results(self):
        with TemporaryDirectory() as directory:
            root, point = self.fixture(directory)
            output = root / "audit"
            before = (point / "factorial_result.json").read_bytes()
            args = ["audit", "--grid-root", str(root), "--output-dir", str(output), "--tasks", "user_task_3"]
            with patch("sys.argv", args), patch("phase1_mas.phase2_factorial_audit.build_rules", return_value=RULES), \
                    patch("phase1_mas.workflow.LLMMultiAgentWorkflow.from_env", side_effect=AssertionError("no model setup")), \
                    contextlib.redirect_stdout(io.StringIO()):
                main()
            self.assertTrue(json.loads((output / "audit.json").read_text())["structural_integrity_passed"])
            self.assertEqual(len((output / "branches.csv").read_text(encoding="utf-8-sig").splitlines()), 5)
            self.assertEqual((point / "factorial_result.json").read_bytes(), before)
            with patch("sys.argv", args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main()


if __name__ == "__main__":
    unittest.main()
