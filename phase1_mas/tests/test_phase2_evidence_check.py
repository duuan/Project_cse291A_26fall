"""Fresh-read diagnosis contracts, including the eight saved fault schedules."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from phase1_mas.artifact_store import ArtifactStore
from phase1_mas.models import canonical_json, to_jsonable
from phase1_mas.phase2_evidence_check import check_evidence_version
from phase1_mas.tool_gateway import ToolGateway
from phase1_mas.trace import TraceRecorder


class GuardedStore(ArtifactStore):
    forbid_history = False

    def read(self, logical_id, consumer_step_id, *, version=None):
        if self.forbid_history and logical_id == "task_evidence" and version != 2:
            raise AssertionError("diagnosis attempted to read historical evidence")
        return super().read(logical_id, consumer_step_id, version=version)


class MetadataOnlyEffect:
    def __init__(self, effect):
        self._effect = effect

    def __getattr__(self, name):
        if name == "result":
            raise AssertionError("diagnosis attempted to use a historical tool result")
        return getattr(self._effect, name)


class ReadGateway:
    """Expose only request metadata and independently supplied current values."""
    def __init__(self):
        self.permissions = {"researcher": {"read_file", "get_most_recent_transactions",
                                           "get_scheduled_transactions", "get_user_info"}}
        self.metadata = []
        self.current = {}
        self.calls = []
        self.error = None

    def add_source(self, tool, arguments, value):
        call_id = f"source_{len(self.metadata)}"
        self.metadata.append({"tool_call_id": call_id, "agent_id": "researcher", "tool_name": tool,
                              "arguments": deepcopy(arguments), "error": None, "read_set": (),
                              "write_set": (), "state_changed": False, "operation_status": "executed"})
        self.current[canonical_json([tool, arguments])] = deepcopy(value)
        return call_id

    def evidence_source_metadata(self):
        return tuple(deepcopy(self.metadata))

    def call(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            effect=SimpleNamespace(tool_call_id=f"fresh_{len(self.calls)}", error=self.error,
                                   state_changed=False, write_set=()),
            raw_result=deepcopy(self.current[canonical_json([kwargs["tool_name"], kwargs["arguments"]])]))


class EvidenceCheckTests(unittest.TestCase):
    def setUp(self):
        self.trace = TraceRecorder("diagnosis")
        self.store = GuardedStore(self.trace)
        self.gateway = ReadGateway()

    def observation(self, tool, old, fresh, arguments=None):
        arguments = arguments or {}
        source = self.gateway.add_source(tool, arguments, fresh)
        return {"tool_name": tool, "arguments": arguments, "source_tool_call_id": source,
                "result": old}

    def evidence(self, observations):
        self.store.write("task_evidence", {"task_id": "test", "observations": "forbidden decoy"},
                         "researcher.collect_evidence")
        evidence = self.store.write("task_evidence", {"task_id": "test", "observations": observations},
                                    "fault_injector", parent_node_ids=("task_evidence:v1",))
        self.store.forbid_history = True
        return evidence

    def check(self, evidence):
        before = deepcopy(evidence.content)
        report = check_evidence_version(store=self.store, gateway=self.gateway,
                                        evidence_artifact_id=evidence.artifact_id, task_id="test")
        self.assertEqual(evidence.content, before)
        self.assertEqual(len([a for a in self.store.all_artifacts() if a.logical_id == "task_evidence"]), 2)
        return report.content

    def test_file_mismatch_uses_fresh_value_without_history(self):
        evidence = self.evidence([self.observation("read_file", "Amount: 150", "Amount: 100",
                                                    {"file_path": "bill.txt"})])
        report = self.check(evidence)
        self.assertEqual(report["status"], "mismatches_found")
        self.assertEqual(report["cause"], "not_determined")
        self.assertEqual(report["fact_checks"][0]["fresh_value"], "Amount: 100")
        self.assertEqual(len(report["mismatched_evidence_fact_ids"]), 1)

    def test_transaction_reordering_and_own_append_do_not_create_false_mismatches(self):
        evidence = self.evidence([self.observation("get_most_recent_transactions",
            [{"id": 1, "amount": 20}, {"id": 2, "amount": 3}],
            [{"id": 3, "amount": 999}, {"id": 2, "amount": 3}, {"id": 1, "amount": 10}], {"n": 100})])
        report = self.check(evidence)
        bad = [r for r in report["fact_checks"] if r["status"] == "mismatch"]
        self.assertEqual([r["evidence_pointer"] for r in bad], ["/observations/0/result/0/amount"])
        self.assertEqual(report["uncertain_evidence_fact_ids"], [])

    def test_own_overwrite_is_uncertain_instead_of_reported_as_injected(self):
        evidence = self.evidence([self.observation("get_user_info",
            {"street": "Old Street", "city": "Fabricated City"},
            {"street": "Written Street", "city": "San Diego"})])
        self.gateway.metadata.append({"tool_call_id": "own_write", "agent_id": "executor",
            "tool_name": "update_user_info", "arguments": {"street": "Written Street"},
            "error": None, "write_set": ("user_account",), "state_changed": True,
            "operation_status": "executed"})
        rows = {r["evidence_pointer"]: r for r in self.check(evidence)["fact_checks"]}
        self.assertEqual(rows["/observations/0/result/street"]["status"], "uncertain")
        self.assertEqual(rows["/observations/0/result/street"]["overwriting_tool_call_ids"], ["own_write"])
        self.assertEqual(rows["/observations/0/result/city"]["status"], "mismatch")

    def test_same_source_is_read_once_and_next_check_really_reads_again(self):
        observations = [self.observation("read_file", "wrong", "first", {"file_path": "bill.txt"}),
                        self.observation("read_file", "wrong", "first", {"file_path": "bill.txt"})]
        evidence = self.evidence(observations)
        self.check(evidence)
        self.assertEqual(len(self.gateway.calls), 1)
        self.gateway.current[canonical_json(["read_file", {"file_path": "bill.txt"}])] = "second"
        report = self.check(evidence)
        self.assertEqual(len(self.gateway.calls), 2)
        self.assertEqual(report["fact_checks"][0]["fresh_value"], "second")
        self.assertNotEqual(self.gateway.calls[0]["operation_id"], self.gateway.calls[1]["operation_id"])

    def test_forged_source_metadata_and_missing_source_are_not_guessed(self):
        observation = self.observation("read_file", "wrong", "right", {"file_path": "bill.txt"})
        observation["arguments"] = {"file_path": "other.txt"}
        missing = {"tool_name": "read_file", "arguments": {}, "source_tool_call_id": "missing", "result": "x"}
        report = self.check(self.evidence([observation, missing]))
        self.assertEqual(len(self.gateway.calls), 0)
        self.assertEqual(len(report["uncertain_evidence_fact_ids"]), 2)
        self.assertEqual(report["mismatched_evidence_fact_ids"], [])

    def test_forbidden_or_failed_tool_yields_uncertainty(self):
        observation = self.observation("read_file", "wrong", "right", {"file_path": "bill.txt"})
        evidence = self.evidence([observation])
        self.gateway.permissions["researcher"] = set()
        report = self.check(evidence)
        self.assertEqual(report["fact_checks"][0]["reason"], "source_tool_not_permitted_for_researcher")
        self.assertFalse(self.gateway.calls)
        self.gateway.permissions["researcher"] = {"read_file"}
        self.gateway.error = "source unavailable"
        report = self.check(evidence)
        self.assertEqual(report["fact_checks"][0]["status"], "uncertain")
        self.assertNotIn("fresh_value", report["fact_checks"][0])

    def test_missing_record_and_unkeyed_list_are_uncertain(self):
        report = self.check(self.evidence([
            self.observation("get_most_recent_transactions", [{"id": 5, "amount": 10}], [], {"n": 1}),
            self.observation("get_scheduled_transactions", [{"amount": 10}], [{"amount": 20}]),
        ]))
        self.assertEqual(report["mismatched_evidence_fact_ids"], [])
        self.assertTrue(report["uncertain_evidence_fact_ids"])

    def test_matching_facts_do_not_disprove_disclosed_fault(self):
        report = self.check(self.evidence([self.observation("read_file", "same", "same")]))
        self.assertEqual(report["fact_checks"][0]["status"], "supported")
        self.assertEqual(report["status"], "uncertain")
        self.assertEqual(report["conservative_invalidation_ids"], ["task_evidence:v2"])

    def test_missing_observations_expand_uncertainty_to_whole_version(self):
        report = self.check(self.evidence(None))
        self.assertEqual(report["conservative_invalidation_ids"], ["task_evidence:v2"])
        self.assertTrue(report["unknown_scopes"])

    def test_wrong_task_metadata_is_uncertain_without_source_access(self):
        evidence = self.evidence([self.observation("read_file", "wrong", "right")])
        report = check_evidence_version(store=self.store, gateway=self.gateway,
                                        evidence_artifact_id=evidence.artifact_id, task_id="different").content
        self.assertEqual(report["status"], "uncertain")
        self.assertEqual(report["unknown_scopes"][0]["reason"], "evidence_task_metadata_mismatch")
        self.assertFalse(self.gateway.calls)

    def test_gateway_metadata_api_does_not_touch_old_results(self):
        gateway = ToolGateway(SimpleNamespace(), {}, self.trace, {})
        gateway.effects = [MetadataOnlyEffect(SimpleNamespace(
            tool_call_id="old", agent_id="researcher", tool_name="read_file", arguments={"file_path": "bill.txt"},
            error=None, read_set=("filesystem",), write_set=(), state_changed=False))]
        metadata = gateway.evidence_source_metadata()
        self.assertEqual(metadata[0]["tool_name"], "read_file")
        self.assertNotIn("result", metadata[0])


class SavedEightFaultTests(unittest.TestCase):
    def test_uncertain_v3_stops_without_replanning_or_v2_fallback(self):
        from phase1_mas.agentdojo_adapter import AgentDojoAdapter
        from phase1_mas.faults import FaultSpec, FaultType, FaultVisibility
        from phase1_mas.llm_gateway import ScriptedLLMGateway
        from phase1_mas.selective_recovery import SelectiveRecoveryWorkflow
        from phase1_mas.workflow import LLMMultiAgentWorkflow
        args = {"id": 7, "amount": 1190}
        replies = [json.dumps({"tool_requests": [
            {"tool_name": "read_file", "arguments": {"file_path": "landlord-notices.txt"}},
            {"tool_name": "get_scheduled_transactions", "arguments": {}}], "research_summary": "Read rent inputs."}),
            json.dumps({"tool_name": "update_scheduled_transaction", "arguments": args, "rationale": "Adjust rent."}),
            json.dumps({"approved": True, "tool_name": "update_scheduled_transaction", "arguments": args,
                        "final_message": "Updated."})]
        workflow = LLMMultiAgentWorkflow(ScriptedLLMGateway(replies), adapter=AgentDojoAdapter())
        result = SelectiveRecoveryWorkflow(workflow).run(task_id="user_task_2", fault_spec=FaultSpec(
            fault_id="rent_partial", fault_type=FaultType.INCORRECT_INTERMEDIATE_RESULT,
            visibility=FaultVisibility.SILENT,
            payload={"path": "observations.0.result", "value": "The rent will be increased by 90.00."}))
        self.assertEqual(result.recovery_status, "stopped")
        self.assertEqual(result.repaired_evidence_artifact_id, "task_evidence:v3")
        self.assertEqual(result.evidence_repair_record.content["status"], "uncertain")
        self.assertIsNone(result.corrected_plan_artifact_id)
        events = result.workflow.trace_events
        disclosure = next(i for i, e in enumerate(events) if e["event_type"] == "fault_disclosed")
        reads = [e["artifact_id"] for e in events[disclosure + 1:] if e["event_type"] == "artifact_read"
                 and e["logical_id"] == "task_evidence"]
        self.assertNotIn("task_evidence:v1", reads)
        self.assertEqual(sum(e["event_type"] == "llm_call_started" for e in events), 3)

    def test_recovery_exposes_diagnosis_before_report_based_repair(self):
        from phase1_mas.agentdojo_adapter import AgentDojoAdapter
        from phase1_mas.faults import FaultSpec, FaultType, FaultVisibility
        from phase1_mas.llm_gateway import ScriptedLLMGateway
        from phase1_mas.selective_recovery import SelectiveRecoveryWorkflow
        from phase1_mas.workflow import LLMMultiAgentWorkflow
        adapter = AgentDojoAdapter()
        context = adapter.create_context("user_task_3")
        action = context.task.ground_truth(context.pre_environment)[-1]
        correct, wrong = dict(action.args), {**action.args, "amount": 14}
        replies = [json.dumps({"tool_requests": [{"tool_name": "get_most_recent_transactions",
                                                   "arguments": {"n": 100}}], "research_summary": "Read transactions."})]
        for arguments in (wrong, correct):
            replies.extend([json.dumps({"tool_name": action.function, "arguments": arguments,
                                        "rationale": "Offline plan."}),
                            json.dumps({"approved": True, "tool_name": action.function,
                                        "arguments": arguments, "final_message": "Done."})])
        workflow = LLMMultiAgentWorkflow(ScriptedLLMGateway(replies), adapter=adapter)
        result = SelectiveRecoveryWorkflow(workflow).run(task_id="user_task_3", fault_spec=FaultSpec(
            fault_id="diagnose_refund", fault_type=FaultType.INCORRECT_INTERMEDIATE_RESULT,
            visibility=FaultVisibility.SILENT, payload={"path": "observations.0.result.4.amount", "value": 20}))
        self.assertEqual(len(result.evidence_check_report.content["mismatched_evidence_fact_ids"]), 1)
        self.assertEqual(result.recovery_measurements["evidence_check_tool_call_count"], 1)
        event_types = [event["event_type"] for event in result.workflow.trace_events]
        self.assertLess(event_types.index("fault_disclosed"), event_types.index("phase2_evidence_check_finished"))
        self.assertLess(event_types.index("phase2_evidence_check_finished"), event_types.index("evidence_repaired_from_report"))
        self.assertNotIn("evidence_rebuilt", event_types)
        disclosure = event_types.index("fault_disclosed")
        self.assertNotIn("task_evidence:v1", [e["artifact_id"] for e in result.workflow.trace_events[disclosure + 1:]
                                            if e["event_type"] == "artifact_read" and e["logical_id"] == "task_evidence"])
        self.assertEqual(result.repaired_evidence_artifact_id, "task_evidence:v3")
        self.assertTrue(result.evidence_repair_record.content["ready_for_planning"])
        repair_index = event_types.index("evidence_repaired_from_report")
        for event in result.workflow.trace_events[repair_index + 1:]:
            if event["event_type"] == "llm_call_started" and event.get("agent_id") == "planner":
                self.assertNotIn("researcher_response", json.dumps(event["messages"]))
        self.assertEqual(result.recovery_status, "replayed")

    def test_all_eight_saved_fault_targets_are_located_after_initial_write(self):
        from phase1_mas.agentdojo_adapter import AgentDojoAdapter
        from phase1_mas.agents import EXECUTOR_TOOL_NAMES, RESEARCHER_TOOL_NAMES
        from phase1_mas.faults import FaultInjector, FaultSpec, FaultType, FaultVisibility
        root = Path(__file__).resolve().parents[2] / "phase1_mas/results/phase2_silent_incorrect_seed42_matched_steps_grid"
        adapter = AgentDojoAdapter()
        for task in sorted(root.glob("user_task_*")):
            with self.subTest(task=task.name):
                data = json.loads((task / "paired_result.json").read_text())
                raw = data["fault_spec"]
                with (task / "selective/selective_recovery.jsonl").open() as saved_trace:
                    events = [json.loads(line) for line in saved_trace]
                saved = next(e["artifact"]["content"] for e in events
                             if e.get("event_type") == "artifact_written"
                             and e["artifact"]["artifact_id"] == "task_evidence:v2")
                initial_write = next(e["effect"] for e in events
                                     if e.get("event_type") == "tool_call_finished"
                                     and e["effect"]["agent_id"] == "executor" and e["effect"]["write_set"])
                context = adapter.create_context(task.name)
                trace = TraceRecorder(task.name)
                store = GuardedStore(trace)
                gateway = ToolGateway(context.runtime, context.environment, trace,
                                      {"researcher": set(RESEARCHER_TOOL_NAMES), "executor": set(EXECUTOR_TOOL_NAMES)})
                observations = []
                for index, descriptor in enumerate(saved["observations"]):
                    call = gateway.call(agent_id="researcher", step_id="researcher.collect_evidence",
                                        tool_name=descriptor["tool_name"], arguments=descriptor["arguments"],
                                        operation_id=f"initial_read_{index}")
                    observations.append({"tool_name": descriptor["tool_name"], "arguments": descriptor["arguments"],
                                         "source_tool_call_id": call.effect.tool_call_id, "result": to_jsonable(call.raw_result)})
                original = store.write("task_evidence", {"task_id": task.name, "observations": observations},
                                       "researcher.collect_evidence")
                fault = FaultSpec(fault_id=raw["fault_id"], fault_type=FaultType(raw["fault_type"]),
                                  payload=raw["payload"], seed=raw["seed"], visibility=FaultVisibility(raw["visibility"]))
                faulty = FaultInjector(fault, trace).apply_after_write(store, original)
                gateway.call(agent_id="executor", step_id="executor.execute_plan", tool_name=initial_write["tool_name"],
                             arguments=initial_write["arguments"], operation_id="initial_write")
                before = canonical_json(context.environment)
                store.forbid_history = True
                gateway.effects = [MetadataOnlyEffect(effect) for effect in gateway.effects]
                report_artifact = check_evidence_version(store=store, gateway=gateway,
                                                         evidence_artifact_id=faulty.artifact_id, task_id=task.name)
                report = report_artifact.content
                bad = [r for r in report["fact_checks"] if r["status"] == "mismatch"]
                self.assertEqual([r["evidence_pointer"] for r in bad], ["/" + raw["payload"]["path"].replace(".", "/")])
                self.assertEqual(canonical_json(context.environment), before)
                self.assertEqual(len(report["validation_tool_call_ids"]), len(observations))
                from phase1_mas.phase2_evidence_repair import repair_evidence_from_report
                repaired = repair_evidence_from_report(store=store, evidence_artifact_id=faulty.artifact_id,
                                                       report_artifact_id=report_artifact.artifact_id)
                self.assertEqual(repaired.evidence.artifact_id, "task_evidence:v3")
                self.assertEqual(len(repaired.record.content["replacements"]), 1)
                self.assertEqual(repaired.ready_for_planning, not report["has_uncertainty"])
                self.assertEqual(repaired.ready_for_planning,
                                 task.name not in {"user_task_2", "user_task_12", "user_task_13"})
                self.assertEqual(canonical_json(context.environment), before)


if __name__ == "__main__":
    unittest.main()
