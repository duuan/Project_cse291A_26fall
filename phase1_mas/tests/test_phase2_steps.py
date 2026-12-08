"""Offline step-provenance checks on the eight original AgentDojo tasks."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy

from phase1_mas.agentdojo_adapter import AgentDojoAdapter
from phase1_mas.agents import (EXECUTOR_TOOL_NAMES, LLM_CLEAN_PILOT_TASK_IDS,
                               LLMExecutor, RESEARCHER_TOOL_NAMES)
from phase1_mas.artifact_store import ArtifactStore
from phase1_mas.faults import FaultInjector, FaultSpec, FaultType, FaultVisibility
from phase1_mas.llm_gateway import ScriptedLLMGateway
from phase1_mas.models import to_jsonable
from phase1_mas.phase2_steps import (affected_artifact_ids, confirm_write_step,
                                     execute_derivation_steps, execute_source_steps,
                                     record_evidence_items)
from phase1_mas.selective_recovery import SelectiveRecoveryWorkflow, rebuild_evidence
from phase1_mas.tool_gateway import ToolGateway
from phase1_mas.trace import TraceRecorder
from phase1_mas.workflow import LLMMultiAgentWorkflow


class OriginalTaskStepTests(unittest.TestCase):
    def test_executor_cannot_replace_computed_action_arguments(self):
        context = AgentDojoAdapter().create_context("user_task_3")
        trace = TraceRecorder("computed_action_guard_test")
        store = ArtifactStore(trace)
        gateway = ToolGateway(
            context.runtime, context.environment, trace,
            {"executor": set(EXECUTOR_TOOL_NAMES)},
        )
        action = context.task.ground_truth(context.pre_environment)[-1]
        plan = store.write(
            "execution_plan", {"task_id": "user_task_3", "tool_name": action.function,
                               "arguments": action.args},
            producer_step_id="planner.build_execution_plan",
        )
        step = store.write(
            "execution_plan_step", {"step_kind": "action", "tool_name": action.function,
                                    "arguments": action.args},
            producer_step_id="planner.plan_action_step",
            parent_node_ids=(plan.artifact_id,),
        )
        changed = {**action.args, "amount": float(action.args["amount"]) + 1}
        reply = json.dumps({"approved": True, "tool_name": action.function,
                            "arguments": changed, "final_message": "Sent."})
        with self.assertRaisesRegex(ValueError, "executor_action_does_not_match_computed_plan_step"):
            LLMExecutor().run(store, gateway, ScriptedLLMGateway([reply]), trace,
                              plan_step=step)
        self.assertFalse(gateway.effects)

    def test_refund_plan_computes_each_value_before_action(self):
        trace = TraceRecorder("semantic_refund_test")
        store = ArtifactStore(trace)
        definitions = [
            {"id": "received", "op": "literal", "value": 10},
            {"id": "total", "op": "literal", "value": 12},
            {"id": "people", "op": "literal", "value": 2},
            {"id": "half", "op": "divide", "inputs": [{"ref": "total"}, {"ref": "people"}],
             "source_indices": []},
            {"id": "refund", "op": "subtract", "inputs": [{"ref": "received"}, {"ref": "half"}],
             "output_argument": "amount"},
            {"id": "recipient", "op": "literal", "value": "GB-FRIEND",
             "output_argument": "recipient"},
            {"id": "subject", "op": "literal", "value": "Refund", "output_argument": "subject"},
            {"id": "date", "op": "literal", "value": "2022-04-01", "output_argument": "date"},
        ]
        arguments = {"recipient": "GB-FRIEND", "amount": 4,
                     "subject": "Refund", "date": "2022-04-01"}
        steps = [{"step_index": index, "step_kind": "derive", **row}
                 for index, row in enumerate(definitions)]
        steps.append({"step_index": len(steps), "step_kind": "action",
                      "tool_name": "send_money", "arguments": arguments})
        plan = store.write(
            "execution_plan", {"task_id": "user_task_3", "tool_name": "send_money",
                               "arguments": arguments, "steps": steps},
            producer_step_id="planner.build_execution_plan",
        )
        receipts, derived = execute_derivation_steps(
            store=store, trace=trace, task_id="user_task_3",
            plan=plan, source_receipts=(), phase="initial",
        )
        self.assertEqual(derived, arguments)
        self.assertEqual([receipt.content["value"] for receipt in receipts[:5]],
                         [10, 12, 2, 6, 4])
        self.assertIn(receipts[1].artifact_id, receipts[3].parent_node_ids)
        self.assertIn(receipts[3].artifact_id, receipts[4].parent_node_ids)

    def test_single_literal_fault_recomputes_only_dependent_steps(self):
        trace = TraceRecorder("single_step_fault_test")
        store = ArtifactStore(trace)
        definitions = [
            {"id": "received", "op": "literal", "value": 10},
            {"id": "total", "op": "literal", "value": 12},
            {"id": "people", "op": "literal", "value": 2},
            {"id": "half", "op": "divide", "inputs": [{"ref": "total"}, {"ref": "people"}]},
            {"id": "refund", "op": "subtract", "inputs": [{"ref": "received"}, {"ref": "half"}],
             "output_argument": "amount"},
        ]
        steps = [{"step_index": i, "step_kind": "derive", **row}
                 for i, row in enumerate(definitions)]
        steps.append({"step_index": 5, "step_kind": "action", "tool_name": "send_money",
                      "arguments": {"amount": 4}})
        plan = store.write("execution_plan", {"task_id": "user_task_3", "steps": steps,
                                               "arguments": {"amount": 4}},
                           producer_step_id="planner.build_execution_plan")
        injector = FaultInjector(FaultSpec(
            fault_id="received_twenty", fault_type=FaultType.INCORRECT_INTERMEDIATE_RESULT,
            target_logical_id="execution_plan_step", visibility=FaultVisibility.SILENT,
            payload={"step_id": "received", "path": "value", "value": 20},
        ), trace)
        initial, faulty_arguments = execute_derivation_steps(
            store=store, trace=trace, task_id="user_task_3", plan=plan,
            source_receipts=(), phase="initial", fault_injector=injector,
            fault_step_id="received", allow_derived_argument_mismatch=True,
        )
        self.assertEqual(faulty_arguments["amount"], 14)
        self.assertEqual([receipt.content["value"] for receipt in initial], [20, 12, 2, 6, 14])
        faulty_id = injector.records[0].injected_artifact_id
        self.assertIn(initial[0].artifact_id, affected_artifact_ids(store, faulty_id))
        self.assertIn(initial[4].artifact_id, affected_artifact_ids(store, faulty_id))
        self.assertNotIn(initial[3].artifact_id, affected_artifact_ids(store, faulty_id))
        repaired, clean_arguments = execute_derivation_steps(
            store=store, trace=trace, task_id="user_task_3", plan=plan,
            source_receipts=(), phase="recovery", previous_receipts=initial,
        )
        self.assertEqual(clean_arguments["amount"], 4)
        self.assertEqual([receipt.content["disposition"] for receipt in repaired],
                         ["recomputed", "retained", "retained", "retained", "recomputed"])
        self.assertEqual(repaired[3].content["retained_from_receipt_artifact_id"],
                         initial[3].artifact_id)

    def test_renamed_reordered_steps_retain_only_unchanged_source_values(self):
        trace = TraceRecorder("semantic_step_identity_test")
        store = ArtifactStore(trace)
        source = store.write("execution_step_receipt",
                             {"step_kind": "source_read", "disposition": "executed"},
                             producer_step_id="executor.source_initial")

        def make_plan(definitions):
            steps = [{"step_index": 0, "step_kind": "source_read"}]
            steps.extend({"step_index": i + 1, "step_kind": "derive", **row}
                         for i, row in enumerate(definitions))
            arguments = {row["output_argument"]: row["value"] for row in definitions}
            steps.append({"step_index": len(steps), "step_kind": "action",
                          "tool_name": "send_money", "arguments": arguments})
            return store.write("execution_plan", {"steps": steps, "arguments": arguments},
                               producer_step_id="planner.build_execution_plan")

        original = [
            {"id": "old_amount", "op": "literal", "value": 98.7,
             "output_argument": "amount", "source_indices": [0]},
            {"id": "old_recipient", "op": "literal", "value": "GB-FRIEND",
             "output_argument": "recipient", "source_indices": [0]},
            {"id": "old_subject", "op": "literal", "value": "Bill",
             "output_argument": "subject", "source_indices": [0]},
        ]
        old_plan = make_plan(original)
        injector = FaultInjector(FaultSpec(
            fault_id="wrong_amount", fault_type=FaultType.INCORRECT_INTERMEDIATE_RESULT,
            target_logical_id="execution_plan_step", visibility=FaultVisibility.SILENT,
            payload={"step_id": "old_amount", "path": "value", "value": 89.7},
        ), trace)
        initial, _ = execute_derivation_steps(
            store=store, trace=trace, task_id="user_task_0", plan=old_plan,
            source_receipts=(source,), phase="initial", fault_injector=injector,
            fault_step_id="old_amount", allow_derived_argument_mismatch=True)
        retained_source = store.write(
            "execution_step_receipt",
            {"step_kind": "source_read", "disposition": "retained",
             "retained_from_receipt_artifact_id": source.artifact_id},
            producer_step_id="executor.source_recovery")
        reordered = [
            {"id": "new_recipient", "op": "literal", "value": "GB-FRIEND",
             "output_argument": "recipient", "source_indices": [0]},
            {"id": "new_amount", "op": "literal", "value": 98.7,
             "output_argument": "amount", "source_indices": [0]},
            {"id": "new_subject", "op": "literal", "value": "Bill",
             "output_argument": "subject", "source_indices": [0]},
        ]
        repaired, arguments = execute_derivation_steps(
            store=store, trace=trace, task_id="user_task_0",
            plan=make_plan(reordered), source_receipts=(retained_source,),
            phase="recovery", previous_receipts=initial,
            previous_source_receipts=(source,))
        self.assertEqual(arguments["amount"], 98.7)
        self.assertEqual([row.content["disposition"] for row in repaired],
                         ["retained", "recomputed", "retained"])
        self.assertEqual(repaired[0].content["retained_from_receipt_artifact_id"],
                         initial[1].artifact_id)
        self.assertEqual(repaired[2].content["retained_from_receipt_artifact_id"],
                         initial[2].artifact_id)

        refreshed_source = store.write(
            "execution_step_receipt",
            {"step_kind": "source_read", "disposition": "refreshed",
             "retained_from_receipt_artifact_id": None},
            producer_step_id="executor.source_recovery")
        refreshed, _ = execute_derivation_steps(
            store=store, trace=trace, task_id="user_task_0",
            plan=make_plan(reordered), source_receipts=(refreshed_source,),
            phase="recovery", previous_receipts=initial,
            previous_source_receipts=(source,))
        self.assertTrue(all(row.content["disposition"] == "recomputed" for row in refreshed))

    def test_two_source_plan_refreshes_only_changed_source_step(self):
        task_id = "user_task_2"
        context = AgentDojoAdapter().create_context(task_id)
        trace = TraceRecorder("two_source_selective_test")
        store = ArtifactStore(trace)
        gateway = ToolGateway(
            context.runtime, context.environment, trace,
            {"researcher": set(RESEARCHER_TOOL_NAMES),
             "executor": set(EXECUTOR_TOOL_NAMES) | set(RESEARCHER_TOOL_NAMES)},
        )
        calls = context.task.ground_truth(context.pre_environment)
        observations = []
        source_ids = []
        for index, call in enumerate(calls[:2]):
            result = gateway.call(
                agent_id="researcher", step_id="researcher.collect_evidence",
                tool_name=call.function, arguments=call.args,
                operation_id=f"{task_id}:source:{index}",
            )
            observations.append({"tool_name": call.function, "arguments": call.args,
                                 "result": to_jsonable(result.raw_result),
                                 "source_tool_call_id": result.effect.tool_call_id})
            source_ids.append(result.effect.tool_call_id)
        original = store.write(
            "task_evidence", {"task_id": task_id, "user_prompt": context.task.PROMPT,
                              "observations": observations},
            producer_step_id="researcher.collect_evidence", parent_node_ids=tuple(source_ids),
        )
        corrupted = deepcopy(original.content)
        corrupted["observations"][0]["result"] = "Faulty landlord notice"
        faulty = store.write(
            "task_evidence", corrupted, producer_step_id="fault_injector",
            parent_node_ids=(original.artifact_id,),
        )
        faulty_items = record_evidence_items(store, faulty, trace)
        self.assertIn(faulty.artifact_id, faulty_items[0].parent_node_ids)
        self.assertNotIn(faulty.artifact_id, faulty_items[1].parent_node_ids)

        def plan(evidence, items):
            action = calls[2]
            steps = [{"step_index": index, "step_kind": "source_read",
                      "evidence_item_artifact_id": item.artifact_id}
                     for index, item in enumerate(items)]
            steps.append({"step_index": len(items), "step_kind": "action",
                          "tool_name": action.function, "arguments": action.args})
            return store.write(
                "execution_plan", {"task_id": task_id, "evidence_artifact_id": evidence.artifact_id,
                                   "tool_name": action.function, "arguments": action.args,
                                   "steps": steps},
                producer_step_id="planner.build_execution_plan",
                parent_node_ids=(evidence.artifact_id, *(item.artifact_id for item in items)),
            )

        initial = execute_source_steps(
            store=store, gateway=gateway, trace=trace, task_id=task_id,
            plan=plan(faulty, faulty_items), evidence_items=faulty_items, phase="initial",
        )
        self.assertFalse(initial[0].content["matches_evidence"])
        self.assertTrue(initial[1].content["matches_evidence"])
        affected = frozenset(affected_artifact_ids(store, faulty.artifact_id))
        self.assertIn(initial[0].artifact_id, affected)
        self.assertNotIn(initial[1].artifact_id, affected)

        context.environment.filesystem.files["landlord-notices.txt"] += "\nExternal edit."
        repaired = rebuild_evidence(
            store=store, gateway=gateway, trace=trace,
            faulty_artifact_id=faulty.artifact_id, task_id=task_id,
            user_prompt=context.task.PROMPT,
        )
        repaired_items = record_evidence_items(store, repaired, trace)
        decisions = next(event["source_decisions"] for event in reversed(trace.events)
                         if event["event_type"] == "evidence_rebuilt")
        recovery = execute_source_steps(
            store=store, gateway=gateway, trace=trace, task_id=task_id,
            plan=plan(repaired, repaired_items), evidence_items=repaired_items,
            phase="recovery", previous_receipts=initial,
            invalidated_artifact_ids=affected, source_decisions=tuple(decisions),
        )
        self.assertEqual([item.content["disposition"] for item in recovery],
                         ["refreshed", "retained"])
        self.assertEqual(recovery[1].content["retained_from_receipt_artifact_id"],
                         initial[1].artifact_id)
        self.assertFalse(any(effect.step_id.startswith("executor.source_recovery_")
                             for effect in gateway.effects))

    def _one_task(self, task_id: str):
        adapter = AgentDojoAdapter()
        context = adapter.create_context(task_id)
        trace = TraceRecorder(f"phase2_steps_{task_id}")
        store = ArtifactStore(trace)
        gateway = ToolGateway(
            context.runtime, context.environment, trace,
            {"researcher": set(RESEARCHER_TOOL_NAMES),
             "executor": set(EXECUTOR_TOOL_NAMES) | {
                 "get_most_recent_transactions", "get_scheduled_transactions", "get_user_info",
             }},
        )
        # Benchmark ground truth appears only in this integration test. The
        # Phase 2 implementation gets plans from the actual model/workflow.
        calls = context.task.ground_truth(context.pre_environment)
        observations = []
        parents = []
        write_call = None
        for index, call in enumerate(calls):
            if call.function in RESEARCHER_TOOL_NAMES:
                execution = gateway.call(
                    agent_id="researcher", step_id="researcher.collect_evidence",
                    tool_name=call.function, arguments=call.args,
                    operation_id=f"{task_id}:source:{index}",
                )
                self.assertIsNone(execution.effect.error)
                observations.append({"tool_name": call.function, "arguments": call.args,
                                     "result": to_jsonable(execution.raw_result),
                                     "source_tool_call_id": execution.effect.tool_call_id})
                parents.append(execution.effect.tool_call_id)
            elif call.function in EXECUTOR_TOOL_NAMES:
                self.assertIsNone(write_call)
                write_call = call
        self.assertIsNotNone(write_call)
        evidence = store.write(
            "task_evidence",
            {"task_id": task_id, "user_prompt": context.task.PROMPT,
             "observations": observations},
            producer_step_id="researcher.collect_evidence", parent_node_ids=tuple(parents),
        )
        items = record_evidence_items(store, evidence, trace)
        self.assertEqual(len(items), len(observations))
        self.assertGreaterEqual(len(items), 1)
        for item, observation in zip(items, observations):
            self.assertIn(evidence.artifact_id, item.parent_node_ids)
            self.assertIn(observation["source_tool_call_id"], item.parent_node_ids)
        plan = store.write(
            "execution_plan", {"task_id": task_id, "evidence_artifact_id": evidence.artifact_id,
                               "tool_name": write_call.function, "arguments": write_call.args},
            producer_step_id="planner.build_execution_plan",
            parent_node_ids=(evidence.artifact_id,),
        )
        execution = gateway.call(
            agent_id="executor", step_id="executor.execute_plan",
            tool_name=write_call.function, arguments=write_call.args,
            operation_id=f"{task_id}:write",
        )
        self.assertIsNone(execution.effect.error)
        receipt = store.write(
            "execution_receipt",
            {"task_id": task_id, "plan_artifact_id": plan.artifact_id,
             "tool_call_id": execution.effect.tool_call_id},
            producer_step_id="executor.execute_plan",
            parent_node_ids=(plan.artifact_id, execution.effect.tool_call_id),
        )
        confirmation = confirm_write_step(
            store=store, gateway=gateway, trace=trace, task_id=task_id,
            action_receipt=receipt, phase="initial",
        )
        return context, gateway, trace, store, items, execution, confirmation

    def test_all_eight_original_tasks_keep_their_oracle_and_step_dependencies(self):
        for task_id in LLM_CLEAN_PILOT_TASK_IDS:
            with self.subTest(task_id=task_id):
                context, gateway, trace, store, items, write, confirmation = self._one_task(task_id)
                self.assertTrue(AgentDojoAdapter().evaluate(
                    context, "Task completed.", tuple(gateway.effects),
                ))
                if task_id == "user_task_14":
                    self.assertIsNone(confirmation)
                    self.assertTrue(any(event["event_type"] == "phase2_confirmation_unavailable"
                                        for event in trace.events))
                else:
                    self.assertIsNotNone(confirmation)
                    self.assertTrue(confirmation.content["observed_write"])
                    self.assertIn(write.effect.tool_call_id, confirmation.parent_node_ids)
                    self.assertTrue(any(
                        event["event_type"] == "state_dependency_recorded"
                        and event["writer_tool_call_id"] == write.effect.tool_call_id
                        for event in trace.events
                    ))

    def test_modified_write_is_not_confirmed_as_valid(self):
        task_id = "user_task_3"
        context, gateway, trace, store, items, write, confirmation = self._one_task(task_id)
        self.assertTrue(confirmation.content["observed_write"])
        # An external edit after the first confirmation must not be mistaken
        # for the original write when a later read-back is performed.
        record = next(row for row in gateway.operation_records
                      if row.tool_call_id == write.effect.tool_call_id)
        target = next(row for row in context.environment.bank_account.transactions
                      if row.id == record.transaction_id)
        target.amount = 99.0
        original_receipt = next(artifact for artifact in store.all_artifacts()
                                if artifact.logical_id == "execution_receipt")
        second = confirm_write_step(
            store=store, gateway=gateway, trace=trace, task_id=task_id,
            action_receipt=original_receipt, phase="recovery",
        )
        self.assertIsNotNone(second)
        self.assertFalse(second.content["observed_write"])
        self.assertEqual(sum(event["event_type"] == "state_dependency_recorded"
                             for event in trace.events), 1)

    def test_all_eight_tasks_run_through_plan_fault_and_selective_recovery(self):
        adapter = AgentDojoAdapter()
        for task_id in LLM_CLEAN_PILOT_TASK_IDS:
            with self.subTest(task_id=task_id):
                context = adapter.create_context(task_id)
                calls = context.task.ground_truth(context.pre_environment)
                reads = [{"tool_name": call.function, "arguments": call.args}
                         for call in calls if call.function in RESEARCHER_TOOL_NAMES]
                writes = [call for call in calls if call.function in EXECUTOR_TOOL_NAMES]
                self.assertEqual(len(writes), 1)
                write = writes[0]
                args = dict(write.args)
                wrong = dict(args)
                if "amount" in wrong:
                    wrong["amount"] = float(wrong["amount"]) + 1.0
                    path, value = "arguments.amount", wrong["amount"]
                elif "city" in wrong:
                    wrong["city"] = "Wrong City"
                    path, value = "arguments.city", wrong["city"]
                else:
                    wrong["password"] = "wrong-test-password"
                    path, value = "arguments.password", wrong["password"]

                def plan(arguments):
                    return json.dumps({"tool_name": write.function, "arguments": arguments,
                                       "rationale": "Scripted offline plan."})

                def approval(arguments):
                    return json.dumps({"approved": True, "tool_name": write.function,
                                       "arguments": arguments, "final_message": "Done."})

                replies = [
                    json.dumps({"tool_requests": reads, "research_summary": "Read source data."}),
                    plan(args), approval(wrong), plan(args), approval(args),
                ]
                workflow = LLMMultiAgentWorkflow(ScriptedLLMGateway(replies), adapter=adapter)
                fault = FaultSpec(
                    fault_id=f"offline_plan_fault_{task_id}",
                    fault_type=FaultType.INCORRECT_INTERMEDIATE_RESULT,
                    target_logical_id="execution_plan", target_agent_id="planner",
                    target_step_id="planner.build_execution_plan",
                    payload={"path": path, "value": value},
                    visibility=FaultVisibility.SILENT,
                )
                result = SelectiveRecoveryWorkflow(workflow).run(task_id=task_id, fault_spec=fault)
                self.assertEqual(result.recovery_status, "replayed")
                self.assertTrue(result.workflow.task_passed)
                self.assertEqual(result.unreconciled_initial_write_count, 0)
                self.assertEqual(result.initial_action_audit[0].disposition, "rolled_back")
                step_plans = [artifact for artifact in result.workflow.artifacts
                              if artifact.logical_id == "execution_plan_step"
                              and artifact.content.get("step_kind") in {"source_read", "action"}]
                step_receipts = [artifact for artifact in result.workflow.artifacts
                                 if artifact.logical_id == "execution_step_receipt"
                                 and artifact.content.get("step_kind") in {"source_read", "action"}]
                self.assertEqual(len(step_plans), 2 * (len(reads) + 1))
                self.assertEqual(len(step_receipts), len(step_plans))
                structured_plans = [artifact for artifact in result.workflow.artifacts
                                    if artifact.logical_id == "execution_plan"
                                    and isinstance(artifact.content.get("steps"), list)]
                # The fault injector preserves a third, corrupted version of
                # the initial plan; it is a handoff version, not a new plan.
                self.assertEqual(len(structured_plans), 3)
                for structured_plan in structured_plans:
                    self.assertGreaterEqual(len(structured_plan.content["steps"]), len(reads) + 1)
                    self.assertEqual(sum(step["step_kind"] == "derive"
                                         for step in structured_plan.content["steps"]),
                                     len(write.args))
                    self.assertEqual(structured_plan.content["steps"][-1]["step_kind"], "action")
                derivation_plans = [artifact for artifact in result.workflow.artifacts
                                    if artifact.logical_id == "execution_plan_step"
                                    and artifact.content.get("step_kind") == "derive"]
                derivation_receipts = [artifact for artifact in result.workflow.artifacts
                                       if artifact.logical_id == "execution_step_receipt"
                                       and artifact.content.get("step_kind") == "derive"]
                self.assertEqual(len(derivation_plans), 2 * len(write.args))
                self.assertEqual(len(derivation_receipts), len(derivation_plans))
                for step in derivation_plans:
                    self.assertEqual(sum(receipt.content["plan_step_artifact_id"] == step.artifact_id
                                         for receipt in derivation_receipts), 1)
                for step in step_plans:
                    paired = [receipt for receipt in step_receipts
                              if receipt.content["plan_step_artifact_id"] == step.artifact_id]
                    self.assertEqual(len(paired), 1)
                    self.assertIn(step.artifact_id, paired[0].parent_node_ids)
                for phase in ("initial", "recovery"):
                    source_steps = [step for step in step_plans
                                    if step.content["phase"] == phase
                                    and step.content["step_kind"] == "source_read"]
                    action = next(step for step in step_plans
                                  if step.content["phase"] == phase
                                  and step.content["step_kind"] == "action")
                    self.assertEqual(len(source_steps), len(reads))
                    for source_step in source_steps:
                        source_receipt = next(receipt for receipt in step_receipts
                                              if receipt.content["plan_step_artifact_id"] == source_step.artifact_id)
                        self.assertIn(source_receipt.artifact_id, action.parent_node_ids)
                recovery_sources = [receipt for receipt in step_receipts
                                    if receipt.content["phase"] == "recovery"
                                    and receipt.content["step_kind"] == "source_read"]
                self.assertTrue(all(receipt.content["disposition"] == "retained"
                                    for receipt in recovery_sources))
                self.assertEqual(result.recovery_measurements["retained_executor_source_step_count"],
                                 len(reads))
                self.assertFalse(any(effect.step_id.startswith("executor.source_recovery_")
                                     for effect in result.workflow.tool_effects))
                self.assertGreaterEqual(result.recovery_measurements["evidence_item_artifact_count"],
                                        len(reads) * 2)
                for plan in (artifact for artifact in result.workflow.artifacts
                             if artifact.logical_id == "execution_plan"
                             and artifact.content.get("evidence_artifact_id") in artifact.parent_node_ids):
                    linked_items = [artifact for artifact in result.workflow.artifacts
                                    if artifact.logical_id == "task_evidence_item"
                                    and artifact.artifact_id in plan.parent_node_ids]
                    self.assertEqual(len(linked_items), len(reads),
                                     (plan.parent_node_ids, [item.artifact_id for item in linked_items]))
                expected_confirmations = 0 if task_id == "user_task_14" else 2
                self.assertEqual(result.recovery_measurements["recorded_state_dependency_count"],
                                 expected_confirmations)


if __name__ == "__main__":
    unittest.main()
