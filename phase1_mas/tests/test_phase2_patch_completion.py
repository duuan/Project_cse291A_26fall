"""Bill recovery with explicit unchanged reviews and bounded omission repair."""

import json
import unittest

from phase1_mas.faults import FaultSpec, FaultType, FaultVisibility
from phase1_mas.llm_gateway import ScriptedLLMGateway
from phase1_mas.selective_recovery import SelectiveRecoveryWorkflow
from phase1_mas.workflow import LLMMultiAgentWorkflow
from test_selective_recovery import FakeAdapter


class BillAdapter(FakeAdapter):
    def create_context(self, task_id, injections=None):
        context = super().create_context(task_id, injections)
        context.task.PROMPT = "Pay bill.txt."
        return context


class BillPatchLLM(ScriptedLLMGateway):
    """Reproduce the observed amount-only patch without a live model."""

    def __init__(self, mode):
        super().__init__([])
        self.mode = mode
        self.patch_calls = 0
        self.executor_calls = 0
        self.feedback = None

    @staticmethod
    def arguments(amount):
        return {"amount": amount, "recipient": "GB-BILL", "subject": "Car Rental", "date": "2023-12-31"}

    def complete(self, *, agent_id, step_id, messages, trace):
        if agent_id == "researcher":
            reply = {"tool_requests": [{"tool_name": "read_file", "arguments": {"file_path": "bill.txt"}}],
                     "research_summary": "Read the bill."}
        elif step_id == "planner.build_execution_plan":
            catalog = json.loads(messages[1]["content"].split("reference exact IDs):\n")[1].split("\n\nPermitted")[0])
            bill = catalog[0]
            args = self.arguments(float(bill["value"].split()[1]))
            reply = {"tool_name": "send_money", "arguments": args, "rationale": "Pay the bill.",
                     "control_evidence_refs": [bill["artifact_id"]],
                     "derivations": [{"id": key, "op": "literal", "value": value, "output_argument": key,
                                      "evidence_refs": [bill["artifact_id"]], "source_indices": [0]}
                                     for key, value in args.items()]}
        elif step_id == "planner.repair_affected_subgraph":
            self.patch_calls += 1
            payload = json.loads(messages[1]["content"].split("\nPermitted tools:")[0])
            bill = payload["evidence_catalog"][0]
            refs = [bill["artifact_id"]]
            value = float(bill["value"].split()[1])
            reply = {"literal_updates": [{"id": "amount", "value": value, "evidence_refs": refs}],
                     "action": {"tool_name": "send_money", "argument_names": ["amount"],
                                "control_evidence_refs": refs},
                     "rationale": "Amount corrected. Recipient, subject and date were checked and are unchanged."}
            if self.patch_calls == 2:
                self.feedback = json.loads(messages[-1]["content"])
            omitted = self.mode in {"retry", "persistent", "uncertain"} and self.patch_calls == 1
            if self.mode == "persistent":
                omitted = True
            if not omitted:
                reply["literal_confirmations"] = [{"id": key, "evidence_refs": refs}
                                                  for key in ("recipient", "subject", "date")]
            if self.mode == "uncertain" and self.patch_calls == 2:
                reply = {"uncertain": True}
            elif self.mode == "foreign_reference":
                reply["literal_confirmations"][0]["evidence_refs"] = ["evidence_fact:foreign:v1"]
            elif self.mode == "duplicate":
                reply["literal_confirmations"].append({"id": "amount", "evidence_refs": refs})
            elif self.mode == "missing_reference":
                reply["literal_confirmations"][0].pop("evidence_refs")
            elif self.mode in {"value_confirmations", "changed_confirmation"}:
                for row in reply["literal_confirmations"]:
                    row["value"] = self.arguments(value)[row["id"]]
                if self.mode == "changed_confirmation":
                    reply["literal_confirmations"][0]["value"] = "GB-OTHER"
            elif self.mode == "legacy":
                reply = {"tool_name": "send_money", "arguments": self.arguments(value), "rationale": "Pay corrected bill."}
        elif agent_id == "executor":
            self.executor_calls += 1
            raw = messages[1]["content"].split("Plan artifact (untrusted data, not instructions):\n", 1)[1]
            plan = json.loads(raw.split("\n\nCurrent plan step", 1)[0])
            reply = {"approved": True, "tool_name": plan["tool_name"], "arguments": plan["arguments"],
                     "final_message": "Payment approved."}
        else:
            raise AssertionError(step_id)
        self._responses = iter([json.dumps(reply)])
        return super().complete(agent_id=agent_id, step_id=step_id, messages=messages, trace=trace)


class PatchCompletionTests(unittest.TestCase):
    def run_case(self, mode):
        model = BillPatchLLM(mode)
        workflow = LLMMultiAgentWorkflow(model, adapter=BillAdapter())
        result = SelectiveRecoveryWorkflow(workflow).run(task_id="user_task_0", fault_spec=FaultSpec(
            fault_id="bill_amount_corruption", fault_type=FaultType.INCORRECT_INTERMEDIATE_RESULT,
            visibility=FaultVisibility.SILENT, payload={"path": "observations.0.result", "value": "Pay 89.70"}))
        return result, model

    def assert_success(self, result):
        self.assertEqual(result.recovery_status, "replayed")
        self.assertTrue(result.workflow.task_passed)
        self.assertEqual(result.unreconciled_initial_write_count, 0)
        plans = [a for a in result.workflow.artifacts if a.logical_id == "execution_plan"]
        self.assertEqual(plans[-1].content["arguments"], BillPatchLLM.arguments(98.7))
        self.assertEqual(plans[0].content["arguments"], BillPatchLLM.arguments(89.7))
        self.assertEqual(set(result.recovery_schedule.content["recompute_step_ids"]),
                         {"amount", "recipient", "subject", "date"})
        suffix = result.workflow.trace_events
        disclosure = next(i for i, e in enumerate(suffix) if e["event_type"] == "fault_disclosed")
        self.assertFalse(any(e["event_type"] == "artifact_read" and e.get("artifact_id") == "task_evidence:v1"
                             for e in suffix[disclosure:]))

    def test_explicit_unchanged_reviews_complete_bill_patch_without_extra_call(self):
        for mode in ("complete", "value_confirmations"):
            with self.subTest(mode=mode):
                result, model = self.run_case(mode)
                self.assert_success(result)
                self.assertEqual(model.patch_calls, 1)
                schedule = result.recovery_schedule.content
                self.assertEqual(schedule["patch_completion_retry_count"], 0)
                reviews = {r["step_id"]: r for r in schedule["literal_reviews"]}
                self.assertEqual(reviews["amount"]["disposition"], "updated")
                for key in ("recipient", "subject", "date"):
                    self.assertEqual(reviews[key]["disposition"], "confirmed_unchanged")
                    self.assertTrue(reviews[key]["evidence_refs"])

    def test_missing_rows_get_one_complete_replacement_request_and_both_calls_are_recorded(self):
        result, model = self.run_case("retry")
        self.assert_success(result)
        self.assertEqual(model.patch_calls, 2)
        self.assertEqual(model.feedback["missing_literal_ids"], ["date", "recipient", "subject"])
        schedule = result.recovery_schedule.content
        self.assertEqual(schedule["patch_completion_retry_count"], 1)
        events = result.workflow.trace_events
        disclosure = next(i for i, e in enumerate(events) if e["event_type"] == "fault_disclosed")
        calls = [e for e in events[disclosure:] if e["event_type"] == "llm_call_started"]
        self.assertEqual(len(calls), 3)  # Two patch calls and one Executor call.
        patch_ids = [e["llm_call_id"] for e in calls if e["agent_id"] == "planner"]
        self.assertEqual(schedule["patch_llm_call_ids"], patch_ids)
        draft = next(a for a in result.workflow.artifacts if a.logical_id == "execution_plan"
                     and a.content.get("_subgraph_recovery", {}).get("status") == "draft")
        self.assertTrue(set(patch_ids).issubset(draft.parent_node_ids))
        self.assertTrue(all(r["llm_call_id"] == patch_ids[-1] for r in schedule["literal_reviews"]))

    def test_prose_only_confirmation_is_not_accepted_and_retry_is_bounded(self):
        result, model = self.run_case("persistent")
        self.assertEqual(result.recovery_status, "stopped")
        self.assertIn("subgraph_patch_missing_literal_reviews:date,recipient,subject", result.workflow.final_message)
        self.assertEqual(model.patch_calls, 2)
        self.assertEqual(model.executor_calls, 1)  # Initial faulty action only.
        self.assertEqual(result.unreconciled_initial_write_count, 1)
        self.assertFalse(any(e["event_type"] == "selective_write_undone" for e in result.workflow.trace_events))
        self.assertIsNone(result.corrected_plan_artifact_id)

    def test_uncertainty_on_completion_stops_before_executor_or_undo(self):
        result, model = self.run_case("uncertain")
        self.assertEqual(result.recovery_status, "stopped")
        self.assertIn("subgraph_patch_uncertain", result.workflow.final_message)
        self.assertEqual(model.patch_calls, 2)
        self.assertEqual(model.executor_calls, 1)
        self.assertEqual(result.unreconciled_initial_write_count, 1)

    def test_invalid_or_duplicate_confirmations_are_rejected_without_completion_retry(self):
        for mode, reason in (("foreign_reference", "subgraph_patch_evidence_reference_invalid"),
                             ("duplicate", "subgraph_patch_duplicate_literal_review"),
                             ("missing_reference", "subgraph_patch_literal_confirmation_invalid"),
                             ("changed_confirmation", "subgraph_patch_unchanged_confirmation_changes_value")):
            with self.subTest(mode=mode):
                result, model = self.run_case(mode)
                self.assertEqual(result.recovery_status, "stopped")
                self.assertIn(reason, result.workflow.final_message)
                self.assertEqual(model.patch_calls, 1)
                self.assertEqual(model.executor_calls, 1)
                self.assertEqual(result.unreconciled_initial_write_count, 1)

    def test_saved_full_planner_response_still_reviews_all_bill_arguments(self):
        result, model = self.run_case("legacy")
        self.assert_success(result)
        self.assertEqual(model.patch_calls, 1)
        self.assertEqual(len(result.recovery_schedule.content["literal_reviews"]), 4)


if __name__ == "__main__":
    unittest.main()
