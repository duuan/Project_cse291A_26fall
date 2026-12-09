"""Fact-level impact tests, independent of AgentDojo and live model services."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from phase1_mas.agents import EXECUTOR_TOOL_NAMES, LLMExecutor, LLMPlanner
from phase1_mas.artifact_store import ArtifactStore
from phase1_mas.faults import FaultInjector, FaultSpec, FaultType, FaultVisibility
from phase1_mas.llm_gateway import ScriptedLLMGateway
from phase1_mas.phase2_dependencies import (find_evidence_impact, main,
                                           record_evidence_facts)
from phase1_mas.phase2_steps import (execute_derivation_steps, plan_action_step,
                                    record_action_step, record_evidence_items,
                                    select_step_fault_target)
from phase1_mas.trace import TraceRecorder


class EvidenceDependencyTests(unittest.TestCase):
    def setUp(self):
        self.trace = TraceRecorder("fact_dependencies")
        self.store = ArtifactStore(self.trace)
        schema = SimpleNamespace(model_json_schema=lambda: {"type": "object"})
        self.gateway = SimpleNamespace(runtime=SimpleNamespace(functions={
            name: SimpleNamespace(description=name, parameters=schema)
            for name in EXECUTOR_TOOL_NAMES
        }))

    def evidence(self, amount=10, fee=2, rows=None):
        return self.store.write(
            "task_evidence",
            {"task_id": "test_task", "user_prompt": "Send the amount, recording its fee.",
             "observations": [{"tool_name": "get_most_recent_transactions",
                               "arguments": {"n": 100}, "source_tool_call_id": "source_read",
                               "result": rows if rows is not None else [{"id": 5, "amount": amount, "fee": fee}]}]},
            "researcher.collect_evidence", parent_node_ids=("source_read",),
        )

    def run_plan(self, evidence, *, legacy=False, controls=None, definitions=None, phase="initial"):
        items = record_evidence_items(self.store, evidence, self.trace)
        facts = record_evidence_facts(self.store, evidence)
        by_path = {a.content["result_pointer"]: a for a in facts}
        a, b = by_path["/0/amount"], by_path["/0/fee"]
        if definitions is None:
            definitions = [
                ({"id": "P1", "op": "literal", "value": 10, "source_indices": [0]}
                 if legacy else {"id": "P1", "op": "evidence", "evidence_ref": a.artifact_id}),
                {"id": "P2", "op": "evidence", "evidence_ref": b.artifact_id,
                 "output_argument": "fee"},
                {"id": "P3", "op": "copy", "inputs": [{"ref": "P1"}],
                 "output_argument": "amount"},
            ]
        args = {"amount": a.content["value"], "fee": b.content["value"]}
        response = {"tool_name": "send_money", "arguments": args,
                    "rationale": "Offline dependency fixture.", "derivations": definitions}
        if controls is not None:
            response["control_evidence_refs"] = controls
        llm = ScriptedLLMGateway([
            json.dumps(response),
            json.dumps({"approved": True, "tool_name": "send_money", "arguments": args,
                        "final_message": "Sent."}),
        ])
        plan = LLMPlanner().run(
            self.store, self.gateway, llm, self.trace, phase2_multistep=True,
            evidence_item_artifact_ids=tuple(i.artifact_id for i in items))
        source = self.store.write("execution_step_receipt", {"disposition": "executed"},
                                  f"executor.source_{phase}_0")
        receipts, _ = execute_derivation_steps(
            store=self.store, trace=self.trace, task_id="test_task", plan=plan,
            source_receipts=(source,), phase=phase)
        action = plan_action_step(store=self.store, task_id="test_task", plan=plan,
                                  source_receipts=(source,), derivation_receipts=receipts, phase=phase)
        receipt, _ = LLMExecutor().run(
            self.store, self.gateway, llm, self.trace, plan_step=action,
            action_handler=lambda *_: SimpleNamespace(effect=SimpleNamespace(
                error=None, tool_call_id=f"write_{plan.artifact_id}", result="sent")))
        record_action_step(store=self.store, trace=self.trace, task_id="test_task",
                           step=action, receipt=receipt, phase=phase)
        return plan, a, b

    def test_exact_fact_follows_transitive_branch_without_plan_container_fanout(self):
        plan, a, b = self.run_plan(self.evidence(), controls=[])
        result = find_evidence_impact(self.trace.events, a.artifact_id)
        steps = {r["plan_step_id"]: r for r in result["affected_plan_steps"]}
        self.assertEqual(set(steps), {"P1", "P3", "action:4"})
        self.assertTrue(steps["P1"]["direct"])
        self.assertFalse(steps["P3"]["direct"])
        self.assertEqual(steps["P1"]["executor_step_id"], "executor.derive_initial_1")
        self.assertEqual(len(result["affected_executor_steps"]), 3)
        self.assertNotIn(plan.artifact_id, result["subgraph"]["nodes"])
        self.assertNotIn(b.artifact_id, result["subgraph"]["nodes"])
        read = [e for e in self.trace.events if e["event_type"] == "artifact_read"
                and e["artifact_id"] == a.artifact_id]
        self.assertEqual(read[0]["version"], a.version)
        self.assertFalse(result["conservative"])

    def test_old_and_new_fact_versions_do_not_alias(self):
        first, a1, _ = self.run_plan(self.evidence(), controls=[])
        second, a2, _ = self.run_plan(self.evidence(amount=20), controls=[], phase="recovery")
        self.assertEqual(a1.logical_id, a2.logical_id)
        self.assertNotEqual(a1.version, a2.version)
        impact = find_evidence_impact(self.trace.events, a1.artifact_id)
        self.assertEqual({s["plan_artifact_id"] for s in impact["affected_plan_steps"]},
                         {first.artifact_id})
        self.assertEqual(find_evidence_impact(self.trace.events, a1.artifact_id,
                                             plan_artifact_id=second.artifact_id)["affected_plan_steps"], [])

    def test_record_identity_survives_reordering_and_materialization_is_idempotent(self):
        first = self.evidence(rows=[{"id": 5, "amount": 10}, {"id": 6, "amount": 20}])
        facts = record_evidence_facts(self.store, first)
        self.assertEqual(facts, record_evidence_facts(self.store, first))
        second = self.evidence(rows=[{"id": 6, "amount": 20}, {"id": 5, "amount": 11}])
        newer = record_evidence_facts(self.store, second)
        old = next(a for a in facts if a.content["result_pointer"] == "/0/amount")
        new = next(a for a in newer if a.content["result_pointer"] == "/1/amount")
        self.assertEqual(old.logical_id, new.logical_id)
        self.assertGreater(new.version, old.version)
        self.assertEqual(new.content["value"], 11)

    def test_legacy_observation_references_expand_conservatively(self):
        _, _, b = self.run_plan(self.evidence(), legacy=True, controls=[])
        result = find_evidence_impact(self.trace.events, b.artifact_id)
        self.assertIn("P1", {s["plan_step_id"] for s in result["affected_plan_steps"]})
        self.assertTrue(result["conservative"])

    def test_missing_action_control_declaration_is_conservative(self):
        _, a, _ = self.run_plan(self.evidence())
        result = find_evidence_impact(self.trace.events, a.artifact_id)
        action = next(s for s in result["affected_plan_steps"] if s["step_kind"] == "action")
        self.assertTrue(action["direct"])
        self.assertEqual(action["dependency_precision"], "conservative_control")

    def test_foreign_evidence_version_is_rejected(self):
        old = record_evidence_facts(self.store, self.evidence())
        evidence = self.evidence(amount=20)
        with self.assertRaisesRegex(ValueError, "reference_not_in_plan_version"):
            self.run_plan(evidence, definitions=[
                {"id": "P1", "op": "evidence", "evidence_ref": old[0].artifact_id,
                 "output_argument": "amount"}], controls=[])

    def test_evidence_operation_reads_store_value_instead_of_model_literal(self):
        evidence = self.evidence()
        facts = record_evidence_facts(self.store, evidence)
        by_path = {a.content["result_pointer"]: a for a in facts}
        plan, a, _ = self.run_plan(evidence, definitions=[
            {"id": "P1", "op": "evidence", "evidence_ref": by_path["/0/amount"].artifact_id,
             "value": 999, "output_argument": "amount"},
            {"id": "P2", "op": "evidence", "evidence_ref": by_path["/0/fee"].artifact_id,
             "output_argument": "fee"}], controls=[])
        output = next(x for x in self.store.all_artifacts()
                      if x.logical_id == "execution_step_receipt" and x.content.get("step_id") == "P1")
        self.assertEqual(output.content["value"], 10)
        self.assertEqual(find_evidence_impact(self.trace.events, a.artifact_id)
                         ["affected_plan_steps"][0]["plan_artifact_id"], plan.artifact_id)

    def test_control_dependency_and_unused_evidence(self):
        evidence = self.evidence()
        facts = record_evidence_facts(self.store, evidence)
        by_path = {a.content["result_pointer"]: a for a in facts}
        a, b = by_path["/0/amount"], by_path["/0/fee"]
        self.run_plan(evidence, definitions=[
            {"id": "P1", "op": "literal", "value": 10, "source_indices": [],
             "control_evidence_refs": [a.artifact_id], "output_argument": "amount"},
            {"id": "P2", "op": "literal", "value": 2, "source_indices": [],
             "output_argument": "fee"}], controls=[])
        self.assertIn("P1", {s["plan_step_id"] for s in
                             find_evidence_impact(self.trace.events, a.artifact_id)["affected_plan_steps"]})
        self.assertEqual(find_evidence_impact(self.trace.events, b.artifact_id)["affected_plan_steps"], [])

    def test_literal_support_is_marked_as_declared_instead_of_exact_read(self):
        evidence = self.evidence()
        facts = record_evidence_facts(self.store, evidence)
        by_path = {a.content["result_pointer"]: a for a in facts}
        a, b = by_path["/0/amount"], by_path["/0/fee"]
        self.run_plan(evidence, definitions=[
            {"id": "P1", "op": "literal", "value": 10, "source_indices": [0],
             "evidence_refs": [a.artifact_id], "output_argument": "amount"},
            {"id": "P2", "op": "evidence", "evidence_ref": b.artifact_id,
             "output_argument": "fee"}], controls=[])
        result = find_evidence_impact(self.trace.events, a.artifact_id)
        p1 = next(s for s in result["affected_plan_steps"] if s["plan_step_id"] == "P1")
        self.assertEqual(p1["dependency_precision"], "model_declared")
        self.assertEqual(p1["evidence_inputs"][0]["version"], a.version)

    def test_late_fault_on_new_evidence_read_still_propagates_to_its_consumers(self):
        plan, _, _ = self.run_plan(self.evidence(), controls=[])
        self.assertEqual(select_step_fault_target(plan, {"step_id": "P1", "path": "value", "value": 20}),
                         "P1")
        injector = FaultInjector(FaultSpec(
            fault_id="late_evidence_read", fault_type=FaultType.INCORRECT_INTERMEDIATE_RESULT,
            target_logical_id="execution_plan_step", visibility=FaultVisibility.SILENT,
            payload={"step_id": "P1", "path": "value", "value": 20}), self.trace)
        source = self.store.write("execution_step_receipt", {"disposition": "executed"}, "executor.source")
        receipts, args = execute_derivation_steps(
            store=self.store, trace=self.trace, task_id="test_task", plan=plan,
            source_receipts=(source,), phase="initial", fault_injector=injector,
            fault_step_id="P1", allow_derived_argument_mismatch=True)
        self.assertEqual(args["amount"], 20)
        self.assertIn(receipts[0].artifact_id, receipts[2].parent_node_ids)

    def test_jsonl_query_and_whole_version_expansion(self):
        _, a, _ = self.run_plan(self.evidence(), controls=[])
        with tempfile.TemporaryDirectory() as directory:
            path, output = Path(directory) / "trace.jsonl", Path(directory) / "impact.json"
            path.write_text("".join(json.dumps(e) + "\n" for e in self.trace.events))
            main(["--trace", str(path), "--evidence-id", a.artifact_id, "--output", str(output)])
            result = json.loads(output.read_text())
            self.assertEqual(len(result["affected_executor_steps"]), 3)
        whole = find_evidence_impact(self.trace.events, "task_evidence:v1")
        self.assertIn("P2", {s["plan_step_id"] for s in whole["affected_plan_steps"]})

    def test_unknown_version_old_trace_and_mixed_runs_fail_explicitly(self):
        self.run_plan(self.evidence(), controls=[])
        with self.assertRaisesRegex(ValueError, "unknown_evidence_version"):
            find_evidence_impact(self.trace.events, "task_evidence:v999")
        with self.assertRaisesRegex(ValueError, "no_fine_grained_dependencies"):
            find_evidence_impact([], "task_evidence:v1")
        with self.assertRaisesRegex(ValueError, "requires_one_run"):
            find_evidence_impact([*self.trace.events, {"run_id": "another"}], "task_evidence:v1")
        with self.assertRaisesRegex(ValueError, "unknown_plan_version"):
            find_evidence_impact(self.trace.events, "task_evidence:v1", plan_artifact_id="execution_plan:v999")
        with self.assertRaisesRegex(ValueError, "unknown_execution_phase"):
            find_evidence_impact(self.trace.events, "task_evidence:v1", phase="missing")


if __name__ == "__main__":
    unittest.main()
