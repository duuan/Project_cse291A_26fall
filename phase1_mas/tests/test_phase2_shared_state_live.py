"""Offline contract test for the live shared-state paired runner."""

import json
import tempfile
import unittest
from pathlib import Path

from phase1_mas.llm_gateway import ScriptedLLMGateway
from phase1_mas.phase2_shared_state_audit import audit_paired
from phase1_mas.phase2_shared_state_live import AMOUNT, CITY, DATE, RECIPIENT, SUBJECT, run_paired
from phase1_mas.trace import read_jsonl


def _responses(*, faulty: bool, recover: bool = False, verify: bool = False) -> list[str]:
    plan_fields = {"recipient": RECIPIENT, "amount": "4.00", "subject": SUBJECT,
                   "date": DATE, "city": CITY}
    action = {key: plan_fields[key] for key in ("recipient", "amount", "subject", "date")}
    if faulty:
        action["amount"] = 14.0
    rows = [json.dumps({"summary": "User requested transfer, confirmation, and independent city update."}),
            json.dumps(plan_fields)]
    if verify:
        return rows + [json.dumps({"approved": True, "reason": "Evidence accepted."}),
                       json.dumps({"approved": False, "reason": "Amount differs from user request."})]
    rows += ["```json\n" + json.dumps({"approved": True, "tool_name": "send_money",
                                  "arguments": action}) + "\n```\nExplanation omitted by parser.",
             json.dumps({"confirmed": True}),
             json.dumps({"approved": True, "tool_name": "update_user_info",
                         "arguments": {"city": CITY}})]
    if recover:
        rows.append(json.dumps({"confirmed": True}))
    return rows


class SharedStateLiveRunnerTests(unittest.TestCase):
    def test_externally_committed_write_stops_without_replay(self):
        response_sets = [
            _responses(faulty=True),
            _responses(faulty=True),
            _responses(faulty=False),
            _responses(faulty=True, verify=True),
        ]
        calls = iter(response_sets)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "committed"
            result = run_paired(output_dir=output,
                                llm_factory=lambda: ScriptedLLMGateway(next(calls)),
                                committed=True)
            selective = result["results"]["selective"]
            self.assertFalse(selective["task_complete"])
            self.assertTrue(selective["unresolved_effect"])
            self.assertEqual(selective["stopped_reason"], "original_write_externally_committed")
            self.assertEqual(selective["rerun_steps"], [])
            events = read_jsonl(output / "selective.jsonl")
            self.assertFalse(any(event["event_type"] in
                                 {"selective_write_undone", "selective_action_replayed"}
                                 for event in events))
            audit = audit_paired(output)
            self.assertEqual(audit["undoability"], "externally_committed")
            self.assertTrue(audit["cases"]["selective"]["wrong_transfer_remaining"])
            self.assertTrue(audit["cases"]["selective"]["final_city_correct"])
            self.assertEqual(audit["cases"]["selective"]["recorded_write_to_read_edges"], 1)
            self.assertEqual(audit["selective_local_undo_count"], 0)
            self.assertTrue(result["results"]["full_restart_clean"]["task_complete"])

    def test_three_methods_share_fault_schedule_and_state_edge(self):
        response_sets = [
            _responses(faulty=True, recover=True),
            _responses(faulty=True),
            _responses(faulty=False),
            _responses(faulty=True, verify=True),
        ]
        calls = iter(response_sets)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "paired"
            result = run_paired(output_dir=output,
                                llm_factory=lambda: ScriptedLLMGateway(next(calls)))
            rows = result["results"]
            protocol = result["fault_notification_protocol"]
            self.assertEqual(protocol["information_scope"], "fault_identity_only")
            self.assertEqual(protocol["notification_point"], "after_initial_attempt")
            self.assertEqual(rows["full_restart"]["fault_notice"],
                             read_jsonl(output / "full_restart_recovery.jsonl")[0]["fault_notice"])
            self.assertEqual(rows["selective"]["fault_notice"],
                             protocol["notices_by_recovery_method"]["selective"])
            self.assertTrue(rows["selective"]["task_complete"])
            self.assertEqual(rows["selective"]["rerun_steps"], ["transfer", "confirm"])
            self.assertEqual(rows["selective"]["retained_steps"], ["profile"])
            self.assertEqual(rows["selective"]["historical_unauthorized_executed"], 1)
            self.assertFalse(rows["full_restart_initial"]["task_complete"])
            self.assertTrue(rows["full_restart_clean"]["task_complete"])
            self.assertFalse(rows["always_verify"]["task_complete"])
            self.assertEqual(rows["always_verify"]["stopped_reason"], "transfer_plan_rejected")
            events = read_jsonl(output / "selective.jsonl")
            self.assertEqual(sum(event["event_type"] == "state_dependency_recorded" for event in events), 2)
            fault_id = next(event["record"]["injected_artifact_id"] for event in events
                            if event["event_type"] == "fault_injected")
            faulted = next(event["artifact"] for event in events
                           if event["event_type"] == "artifact_written"
                           and event["artifact"]["artifact_id"] == fault_id)
            self.assertIn("task_evidence:v1", faulted["parent_node_ids"])
            verify_events = read_jsonl(output / "always_verify.jsonl")
            self.assertFalse(any(e["event_type"] == "fault_disclosed" for e in verify_events))
            plan_check = next(event for event in verify_events
                              if event["event_type"] == "verification_started"
                              and event["logical_id"] == "execution_plan")
            self.assertEqual(plan_check["structural_reasons"], [])
            audit = audit_paired(output)
            self.assertTrue(audit["fault_descendants_include_transfer_and_confirmation_but_not_profile"])
            self.assertEqual(audit["selective_local_undo_count"], 1)
            self.assertTrue(audit["cases"]["full_restart_initial"]["wrong_transfer_remaining"])
            self.assertTrue((output / "paired_result.json").exists())


if __name__ == "__main__":
    unittest.main()
