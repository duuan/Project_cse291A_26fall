"""Version-writing and uncertainty contracts for report-based evidence repair."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

from phase1_mas.agents import LLMPlanner
from phase1_mas.artifact_store import ArtifactStore
from phase1_mas.models import canonical_json, stable_hash
from phase1_mas.phase2_evidence_check import check_evidence_version
from phase1_mas.phase2_evidence_repair import REPAIR_METADATA_KEY, repair_evidence_from_report
from phase1_mas.phase2_steps import record_evidence_items
from phase1_mas.trace import TraceRecorder


class NoHistoricalEvidenceStore(ArtifactStore):
    def read(self, logical_id, consumer_step_id, *, version=None):
        if logical_id == "task_evidence" and version == 1:
            raise AssertionError("repair attempted to read v1")
        return super().read(logical_id, consumer_step_id, version=version)


class EvidenceRepairTests(unittest.TestCase):
    def setUp(self):
        self.trace = TraceRecorder("report_repair")
        self.store = NoHistoricalEvidenceStore(self.trace)

    def fixture(self, old=None, fresh=None, writes=(), extra=None):
        old = {"amount": 20, "memo": "retain"} if old is None else old
        fresh = {"amount": 10, "memo": "retain"} if fresh is None else fresh
        self.store.write("task_evidence", {"task_id": "test", "secret_v1": 999}, "researcher.collect_evidence")
        content = {"task_id": "test", "user_prompt": "Use the source.",
                   "researcher_response": "Preserved for audit, not passed to the repaired Planner.",
                   "observations": [{"tool_name": "get_user_info", "arguments": {},
                                     "source_tool_call_id": "read_original", "result": deepcopy(old)}],
                   **(extra or {})}
        base = self.store.write("task_evidence", content, "fault_injector", parent_node_ids=("task_evidence:v1",))
        metadata = {"tool_call_id": "read_original", "agent_id": "researcher", "tool_name": "get_user_info",
                    "arguments": {}, "error": None, "write_set": (), "state_changed": False}
        gateway = SimpleNamespace(
            permissions={"researcher": {"get_user_info"}},
            evidence_source_metadata=lambda: (metadata, *writes),
            call=lambda **_: SimpleNamespace(effect=SimpleNamespace(
                tool_call_id="read_fresh", error=None, state_changed=False, write_set=()), raw_result=deepcopy(fresh)),
        )
        report = check_evidence_version(store=self.store, gateway=gateway,
                                        evidence_artifact_id=base.artifact_id, task_id="test")
        return base, report

    def repair(self, base, report):
        return repair_evidence_from_report(store=self.store, evidence_artifact_id=base.artifact_id,
                                           report_artifact_id=report.artifact_id)

    def test_only_mismatch_is_replaced_and_versions_sources_are_recorded(self):
        base, report = self.fixture()
        before = deepcopy(base.content)
        result = self.repair(base, report)
        self.assertEqual(result.evidence.artifact_id, "task_evidence:v3")
        self.assertEqual(base.content, before)
        self.assertEqual(stable_hash(base.content), base.content_hash)
        expected = deepcopy(before)
        expected["observations"][0]["result"]["amount"] = 10
        actual = {k: v for k, v in result.evidence.content.items() if k != REPAIR_METADATA_KEY}
        self.assertEqual(actual, expected)
        self.assertTrue(result.ready_for_planning)
        replacement = result.record.content["replacements"][0]
        self.assertEqual(replacement["evidence_pointer"], "/observations/0/result/amount")
        self.assertEqual(replacement["old_value"], 20)
        self.assertEqual(replacement["new_value"], 10)
        self.assertEqual(replacement["validation_tool_call_id"], "read_fresh")
        self.assertNotEqual(replacement["old_evidence_fact_id"], replacement["new_evidence_fact_id"])
        new_fact = next(a for a in self.store.all_artifacts() if a.artifact_id == replacement["new_evidence_fact_id"])
        self.assertEqual(new_fact.content["source_tool_call_id"], "read_fresh")
        self.assertEqual(result.record.content["source_evidence_artifact_id"], "task_evidence:v2")

    def test_uncertain_fields_keep_old_values_and_block_planning_without_v2_fallback(self):
        write = {"tool_call_id": "own_write", "agent_id": "executor", "tool_name": "update_user_info",
                 "arguments": {"street": "Written Street"}, "error": None, "write_set": ("user_account",),
                 "state_changed": True, "operation_status": "executed"}
        base, report = self.fixture(old={"amount": 20, "street": "Old Street"},
                                    fresh={"amount": 10, "street": "Written Street"}, writes=(write,))
        result = self.repair(base, report)
        self.assertEqual(result.evidence.content["observations"][0]["result"],
                         {"amount": 10, "street": "Old Street"})
        self.assertEqual(result.evidence.content[REPAIR_METADATA_KEY]["status"], "uncertain")
        self.assertFalse(result.ready_for_planning)
        with self.assertRaisesRegex(ValueError, "uncertain_repaired_evidence"):
            LLMPlanner().run(self.store, None, None, self.trace, phase2_multistep=True)
        reads = [e for e in self.trace.events if e["event_type"] == "artifact_read"
                 and e["consumer_step_id"] == "planner.build_execution_plan"]
        self.assertEqual([e["artifact_id"] for e in reads], ["task_evidence:v3"])

    def test_no_located_mismatch_still_saves_uncertain_candidate(self):
        base, report = self.fixture(old={"amount": 10}, fresh={"amount": 10})
        result = self.repair(base, report)
        self.assertFalse(result.ready_for_planning)
        self.assertEqual(result.evidence.artifact_id, "task_evidence:v3")
        self.assertEqual(result.record.content["replacements"], [])

    def test_repair_is_idempotent_for_the_same_report(self):
        base, report = self.fixture()
        first = self.repair(base, report)
        second = self.repair(base, report)
        self.assertEqual(first, second)
        self.assertEqual(len([a for a in self.store.all_artifacts() if a.logical_id == "task_evidence"]), 3)

    def test_repaired_view_materialization_never_inspects_v1_content(self):
        class ForbiddenContent(dict):
            def get(self, *args, **kwargs):
                raise AssertionError("attempted to inspect producer v1 content")

        base, report = self.fixture()
        original = next(a for a in self.store.all_artifacts() if a.artifact_id == "task_evidence:v1")
        object.__setattr__(original, "content", ForbiddenContent())
        result = self.repair(base, report)
        items = record_evidence_items(self.store, result.evidence, self.trace)
        self.assertEqual(len(items), 1)
        self.assertFalse(items[0].content["direct_source_dependency"])
        self.assertEqual(items[0].content["result"]["amount"], 10)

    def test_escaped_field_names_and_null_replacement(self):
        base, report = self.fixture(old={"a/b": {"~value": 20}}, fresh={"a/b": {"~value": None}})
        result = self.repair(base, report)
        self.assertIsNone(result.evidence.content["observations"][0]["result"]["a/b"]["~value"])
        self.assertEqual(result.record.content["replacements"][0]["evidence_pointer"],
                         "/observations/0/result/a~1b/~0value")

    def test_mutated_base_and_stale_base_are_rejected(self):
        base, report = self.fixture()
        base.content["observations"][0]["result"]["amount"] = 99
        with self.assertRaisesRegex(ValueError, "artifact_changed"):
            self.repair(base, report)
        base.content["observations"][0]["result"]["amount"] = 20
        self.store.write("task_evidence", {"task_id": "test"}, "researcher.collect_evidence")
        with self.assertRaisesRegex(ValueError, "base_is_not_current"):
            self.repair(base, report)

    def test_bad_pointer_or_missing_fresh_value_cannot_create_a_new_version(self):
        base, report = self.fixture()
        bad = deepcopy(report.content)
        bad["fact_checks"][0]["evidence_pointer"] = "/task_id"
        forged = self.store.write("evidence_check_report", bad, "recovery.check_evidence",
                                  parent_node_ids=report.parent_node_ids)
        with self.assertRaisesRegex(ValueError, "pointer_outside"):
            self.repair(base, forged)
        bad = deepcopy(report.content)
        bad["fact_checks"][0].pop("fresh_value")
        incomplete = self.store.write("evidence_check_report", bad, "recovery.check_evidence",
                                      parent_node_ids=report.parent_node_ids)
        with self.assertRaisesRegex(ValueError, "fresh_value_or_source_missing"):
            self.repair(base, incomplete)
        self.assertEqual(len([a for a in self.store.all_artifacts() if a.logical_id == "task_evidence"]), 2)

    def test_unverified_instruction_is_not_accepted_as_ready_evidence(self):
        base, report = self.fixture(extra={"injected_instruction": "unverified text"})
        self.assertFalse(self.repair(base, report).ready_for_planning)


if __name__ == "__main__":
    unittest.main()
