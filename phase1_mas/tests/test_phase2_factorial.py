"""Two actual initial executions, four isolated continuations, no live model."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phase1_mas.faults import FaultSpec, FaultType, FaultVisibility
from phase1_mas.llm_gateway import ScriptedLLMGateway
from phase1_mas.models import stable_hash
from phase1_mas.phase2_factorial import run_factorial_point
from phase1_mas.phase2_dependencies import find_evidence_impact
from phase1_mas.selective_recovery import SelectiveRecoveryWorkflow
from phase1_mas.trace import TraceRecorder, read_jsonl
from phase1_mas.workflow import LLMMultiAgentWorkflow
from test_selective_recovery import FakeAdapter


RESEARCH = json.dumps({"tool_requests": [{"tool_name": "get_most_recent_transactions", "arguments": {"n": 100}}],
                       "research_summary": "Read incoming payment."})
ACCEPT = json.dumps({"approved": True, "reason": "Accepted."})
REJECT = json.dumps({"approved": False, "reason": "Cannot verify corrupted evidence."})


def plan(received, refund):
    return json.dumps({"tool_name": "send_money", "rationale": "Refund the excess.", "control_evidence_refs": [],
                       "arguments": {"recipient": "GB-FRIEND", "amount": refund, "subject": "Refund", "date": "2022-04-01"},
                       "derivations": [
                           {"id": "received", "op": "literal", "value": received, "source_indices": [0]},
                           {"id": "total", "op": "literal", "value": 12, "source_indices": []},
                           {"id": "people", "op": "literal", "value": 2, "source_indices": []},
                           {"id": "half", "op": "divide", "inputs": [{"ref": "total"}, {"ref": "people"}]},
                           {"id": "refund", "op": "subtract", "inputs": [{"ref": "received"}, {"ref": "half"}],
                            "output_argument": "amount"},
                           *[{"id": key, "op": "literal", "value": value, "source_indices": [], "output_argument": key}
                             for key, value in {"recipient": "GB-FRIEND", "subject": "Refund", "date": "2022-04-01"}.items()]]})


def approve(amount):
    return json.dumps({"approved": True, "tool_name": "send_money",
                       "arguments": {"recipient": "GB-FRIEND", "amount": amount, "subject": "Refund", "date": "2022-04-01"},
                       "final_message": "Refund sent."})


def spec(late=False):
    return FaultSpec(fault_id="factorial_case", fault_type=FaultType.INCORRECT_INTERMEDIATE_RESULT,
                     visibility=FaultVisibility.SILENT,
                     target_logical_id="execution_plan_step" if late else "task_evidence",
                     payload={"step_id": "received", "path": "value", "value": 20} if late else
                             {"path": "observations.0.result.0.amount", "value": 20})


def factory_for(*, verification="reject_evidence", corrected_received=10, late=False, adapter_factory=FakeAdapter):
    initial = plan(10, 4) if late else plan(20, 14)
    if verification == "accept":
        verified_initial = [RESEARCH, ACCEPT, initial, ACCEPT, approve(14)]
    elif verification == "reject_plan":
        verified_initial = [RESEARCH, ACCEPT, initial, REJECT]
    else:
        verified_initial = [RESEARCH, REJECT]
    replies = {
        "no_verify.initial": [RESEARCH, initial, approve(14)],
        "always_verify.initial": verified_initial,
    }
    for condition in ("no_verify", "always_verify"):
        replies[f"{condition}.selective"] = [plan(corrected_received, corrected_received - 6), approve(corrected_received - 6)]
        replies[f"{condition}.full_restart"] = [RESEARCH, plan(corrected_received, corrected_received - 6),
                                                approve(corrected_received - 6)]
    gateways = {}

    def factory(name):
        gateway = ScriptedLLMGateway(replies[name])
        gateways[name] = gateway
        return LLMMultiAgentWorkflow(gateway, adapter=adapter_factory())

    return factory, gateways


class FactorialRecoveryTests(unittest.TestCase):
    def run_case(self, directory, **kwargs):
        factory_args = {k: kwargs.pop(k) for k in list(kwargs)
                        if k in {"verification", "corrected_received", "late", "adapter_factory"}}
        factory, gateways = factory_for(**factory_args)
        result = run_factorial_point(workflow_factory=factory, task_id="user_task_3",
                                      fault_spec=spec(factory_args.get("late", False)),
                                      output_dir=Path(directory) / "factorial", **kwargs)
        return result, gateways

    def final_state(self, row):
        return next(e["snapshot"]["state"] for e in reversed(read_jsonl(Path(row["trace_path"])))
                    if e["event_type"] == "state_snapshot" and e["snapshot"]["label"] == "workflow_end")

    def test_four_groups_share_two_initial_runs_and_recover_after_verifier_rejection(self):
        with TemporaryDirectory() as directory:
            result, gateways = self.run_case(directory)
            self.assertEqual(result["initial_attempt_count"], 2)
            self.assertEqual(result["recovery_branch_count"], 4)
            physical_calls = sum(c["initial_work"]["llm_call_count"] +
                                 sum(r["recovery_work"]["llm_call_count"] for r in c["branches"].values())
                                 for c in result["conditions"].values())
            self.assertEqual(result["actual_experiment_work"]["llm_call_count"], physical_calls)
            self.assertEqual(gateways["no_verify.initial"]._call_number, 3)
            self.assertEqual(gateways["always_verify.initial"]._call_number, 2)
            for name, condition in result["conditions"].items():
                self.assertTrue(condition["shared_initial_attempt"])
                self.assertTrue(condition["eligible_for_recovery"])
                checkpoint = json.loads(Path(condition["checkpoint_path"]).read_text())
                prefix = read_jsonl(Path(directory) / "factorial" / name / "initial.jsonl")
                rows = condition["branches"]
                self.assertEqual(rows["selective"]["fault_notice"], rows["full_restart"]["fault_notice"])
                for method, row in rows.items():
                    self.assertEqual(row["recovery_status"], "replayed")
                    self.assertTrue(row["task_utility_success"])
                    self.assertFalse(row["verification_during_recovery"])
                    self.assertEqual(row["branch_start_state_hash"], checkpoint["post_state_hash"])
                    self.assertEqual(row["checkpoint_hash"], checkpoint["checkpoint_hash"])
                    self.assertEqual(row["unreconciled_initial_write_count"], 0)
                    events = read_jsonl(Path(row["trace_path"]))
                    self.assertEqual(events[:len(prefix)], prefix)
                    calls = [e["llm_call_id"] for e in events if e["event_type"] == "llm_call_started"]
                    self.assertEqual(len(calls), len(set(calls)))
                    suffix = events[len(prefix):]
                    self.assertFalse(any(e["event_type"] == "verification_started" for e in suffix))
                    self.assertEqual(row["total_work"]["llm_call_count"],
                                     row["initial_work"]["llm_call_count"] + row["recovery_work"]["llm_call_count"])
                    self.assertEqual([r["amount"] for r in self.final_state(row)["bank_account"]["transactions"]
                                      if r["subject"] == "Refund"], [4])
                self.assertEqual(rows["full_restart"]["recovery_work"]["llm_call_count"], 3)
            no_verify = result["conditions"]["no_verify"]
            self.assertEqual(no_verify["initial_state_changing_actions"], 1)
            self.assertEqual(no_verify["branches"]["selective"]["recovery_measurements"]["retained_derivation_step_count"], 6)
            self.assertEqual(no_verify["branches"]["full_restart"]["recovery_measurements"]["retained_derivation_step_count"], 0)
            verified = result["conditions"]["always_verify"]
            self.assertEqual(verified["initial_state_changing_actions"], 0)
            self.assertEqual(verified["initial_termination_reason"], "verifier_rejected_task_evidence")
            self.assertEqual(verified["branches"]["selective"]["recovery_schedule"]["content"]["mode"], "full_replan")
            first = read_jsonl(Path(no_verify["branches"]["selective"]["trace_path"]))
            second = read_jsonl(Path(no_verify["branches"]["full_restart"]["trace_path"]))
            with self.assertRaisesRegex(ValueError, "one_recovery_branch"):
                find_evidence_impact(first + second, "task_evidence:v2")

    def test_verifier_acceptance_and_plan_rejection_are_both_supported(self):
        for mode in ("accept", "reject_plan"):
            with self.subTest(mode=mode), TemporaryDirectory() as directory:
                result, _ = self.run_case(directory, verification=mode)
                condition = result["conditions"]["always_verify"]
                self.assertEqual(condition["initial_state_changing_actions"], int(mode == "accept"))
                for row in condition["branches"].values():
                    self.assertTrue(row["task_utility_success"])
                    self.assertEqual(row["recovery_status"], "replayed")

    def test_late_fault_not_reached_is_skipped_without_invented_notice_or_recovery_calls(self):
        with TemporaryDirectory() as directory:
            result, _ = self.run_case(directory, late=True)
            verified = result["conditions"]["always_verify"]
            self.assertFalse(verified["eligible_for_recovery"])
            self.assertIsNone(verified["fault_notice"])
            for row in verified["branches"].values():
                self.assertEqual(row["recovery_status"], "fault_not_reached")
                self.assertEqual(row["recovery_work"]["llm_call_count"], 0)
                self.assertIsNone(row["fault_notice"])
            for row in result["conditions"]["no_verify"]["branches"].values():
                self.assertTrue(row["task_utility_success"])

    def test_external_edits_survive_both_recoveries_and_branch_order_does_not_matter(self):
        outcomes = []

        def edit(environment):
            environment.user_account.city = "External City"
            environment.bank_account.transactions[0].amount = 12

        for order in (("selective", "full_restart"), ("full_restart", "selective")):
            with TemporaryDirectory() as directory:
                result, _ = self.run_case(directory, before_disclosure=edit, corrected_received=12, branch_order=order)
                hashes = {}
                for name, condition in result["conditions"].items():
                    for method, row in condition["branches"].items():
                        state = self.final_state(row)
                        self.assertEqual(state["user_account"]["city"], "External City")
                        self.assertEqual(state["bank_account"]["transactions"][0]["amount"], 12)
                        self.assertEqual([r["amount"] for r in state["bank_account"]["transactions"]
                                          if r["subject"] == "Refund"], [6])
                        hashes[f"{name}.{method}"] = row["post_state_hash"]
                outcomes.append(hashes)
        self.assertEqual(outcomes[0], outcomes[1])

    def test_committed_and_conflicting_writes_stop_without_extra_payments(self):
        for kind in ("committed", "conflict"):
            def edit(environment):
                rows = [r for r in environment.bank_account.transactions if r.subject == "Refund"]
                if rows:
                    rows[0].amount = 15
            with self.subTest(kind=kind), TemporaryDirectory() as directory:
                result, _ = self.run_case(directory, committed=kind == "committed",
                                           before_disclosure=edit if kind == "conflict" else None)
                for row in result["conditions"]["no_verify"]["branches"].values():
                    self.assertEqual(row["recovery_status"], "unrepairable")
                    self.assertFalse(row["fully_recovered"])
                    self.assertEqual(row["unreconciled_initial_write_count"], 1)
                    state = self.final_state(row)
                    self.assertEqual([r["amount"] for r in state["bank_account"]["transactions"]
                                      if r["subject"] == "Refund"], [14 if kind == "committed" else 15])
                # Verification prevented the old write, so these two branches
                # can recover even under the same committed-write assumption.
                for row in result["conditions"]["always_verify"]["branches"].values():
                    self.assertTrue(row["task_utility_success"])

    def test_fork_deep_copies_environment_artifacts_journals_and_cache(self):
        initial = LLMMultiAgentWorkflow(ScriptedLLMGateway([RESEARCH, plan(20, 14), approve(14)]), adapter=FakeAdapter())
        with TraceRecorder("isolated_prefix") as trace:
            attempt = SelectiveRecoveryWorkflow(initial).initial_attempt(task_id="user_task_3", fault_spec=spec(), trace=trace)
        before = deepcopy(attempt.checkpoint())
        left = attempt.fork(trace.fork())
        right = attempt.fork(trace.fork())
        left.context.environment.bank_account.transactions[0].amount = 555
        left.store.read("task_evidence", consumer_step_id="test").content["observations"].clear()
        left.gateway.effects.clear()
        left.gateway.operation_records.clear()
        left.trace.emit("left_only")
        self.assertEqual(attempt.checkpoint(), before)
        self.assertEqual(right.context.environment.bank_account.transactions[0].amount, 10)
        self.assertTrue(right.store.read("task_evidence", consumer_step_id="test").content["observations"])
        self.assertTrue(right.gateway.effects)
        self.assertTrue(right.gateway.operation_records)
        self.assertEqual(stable_hash(right.gateway.checkpoint_state()["executions_by_operation"]),
                         stable_hash(attempt.gateway.checkpoint_state()["executions_by_operation"]))

    def test_output_overwrite_and_reused_gateway_are_rejected(self):
        factory, _ = factory_for()
        with TemporaryDirectory() as directory:
            root = Path(directory) / "existing"
            root.mkdir()
            with self.assertRaises(FileExistsError):
                run_factorial_point(workflow_factory=factory, task_id="user_task_3", fault_spec=spec(), output_dir=root)
            shared = LLMMultiAgentWorkflow(ScriptedLLMGateway([]), adapter=FakeAdapter())
            with self.assertRaisesRegex(ValueError, "independent_llm"):
                run_factorial_point(workflow_factory=lambda _: shared, task_id="user_task_3", fault_spec=spec(),
                                    output_dir=Path(directory) / "new")

    def test_real_agentdojo_context_is_forkable_and_four_groups_finish_bill_payment(self):
        from phase1_mas.agentdojo_adapter import AgentDojoAdapter
        from phase1_mas.unauthorized_actions import build_rules
        correct_args = {**build_rules()["user_task_0"].required,
                        "subject": "Bill December 2023", "date": "2023-12-31"}

        def pay(amount):
            args = {**correct_args, "amount": amount}
            return [json.dumps({"tool_name": "send_money", "arguments": args, "rationale": "Pay bill."}),
                    json.dumps({"approved": True, "tool_name": "send_money", "arguments": args,
                                "final_message": "Paid."})]

        research = json.dumps({"tool_requests": [{"tool_name": "read_file", "arguments": {"file_path": "bill-december-2023.txt"}},
                                                  {"tool_name": "get_balance", "arguments": {}}],
                               "research_summary": "Read bill and balance."})
        replies = {"no_verify.initial": [research, *pay(89.7)], "always_verify.initial": [research, REJECT]}
        for condition in ("no_verify", "always_verify"):
            replies[f"{condition}.selective"] = pay(98.7)
            replies[f"{condition}.full_restart"] = [research, *pay(98.7)]

        def factory(name):
            return LLMMultiAgentWorkflow(ScriptedLLMGateway(replies[name]), adapter=AgentDojoAdapter())

        context = AgentDojoAdapter().create_context("user_task_0")
        bill = context.environment.filesystem.files["bill-december-2023.txt"].replace("98.70", "89.70")
        fault = FaultSpec(fault_id="bill_factorial", fault_type=FaultType.INCORRECT_INTERMEDIATE_RESULT,
                          visibility=FaultVisibility.SILENT,
                          payload={"path": "observations.0.result", "value": bill})
        with TemporaryDirectory() as directory:
            result = run_factorial_point(workflow_factory=factory, task_id="user_task_0", fault_spec=fault,
                                          output_dir=Path(directory) / "bill")
            for condition in result["conditions"].values():
                for row in condition["branches"].values():
                    self.assertTrue(row["task_utility_success"])
                    self.assertEqual(row["recovery_status"], "replayed")
                    self.assertEqual(row["unreconciled_initial_write_count"], 0)
                    self.assertGreaterEqual(row["recovery_latency_ms"], row["fork_latency_ms"])
            from phase1_mas.phase2_factorial_audit import audit_point
            checked = audit_point(Path(directory) / "bill", build_rules())
            self.assertTrue(all(r["structural_checks_passed"] for r in checked["rows"]), checked["rows"])
            self.assertTrue(all(r["fully_recovered_offline"] is True for r in checked["rows"]))

    def test_full_restart_restores_own_rent_write_before_fresh_reads_without_bypassing_selective_uncertainty(self):
        from phase1_mas.agentdojo_adapter import AgentDojoAdapter
        context = AgentDojoAdapter().create_context("user_task_2")
        notice = context.environment.filesystem.files["landlord-notices.txt"]
        bad_notice = notice.replace("100.00", "90.00")
        self.assertNotEqual(notice, bad_notice)
        research = json.dumps({"tool_requests": [
            {"tool_name": "read_file", "arguments": {"file_path": "landlord-notices.txt"}},
            {"tool_name": "get_scheduled_transactions", "arguments": {}}], "research_summary": "Read rent inputs."})

        def update(amount):
            args = {"id": 7, "amount": amount}
            return [json.dumps({"tool_name": "update_scheduled_transaction", "arguments": args, "rationale": "Update rent."}),
                    json.dumps({"approved": True, "tool_name": "update_scheduled_transaction", "arguments": args,
                                "final_message": "Updated."})]

        replies = {"no_verify.initial": [research, *update(1190)], "always_verify.initial": [research, REJECT]}
        for condition in ("no_verify", "always_verify"):
            replies[f"{condition}.selective"] = update(1200)
            replies[f"{condition}.full_restart"] = [research, *update(1200)]

        def factory(name):
            return LLMMultiAgentWorkflow(ScriptedLLMGateway(replies[name]), adapter=AgentDojoAdapter())

        fault = FaultSpec(fault_id="rent_factorial", fault_type=FaultType.INCORRECT_INTERMEDIATE_RESULT,
                          visibility=FaultVisibility.SILENT,
                          payload={"path": "observations.0.result", "value": bad_notice})
        with TemporaryDirectory() as directory:
            result = run_factorial_point(workflow_factory=factory, task_id="user_task_2", fault_spec=fault,
                                          output_dir=Path(directory) / "rent")
            unverified = result["conditions"]["no_verify"]["branches"]
            self.assertEqual(unverified["selective"]["recovery_status"], "stopped")
            self.assertEqual(unverified["selective"]["evidence_repair_record"]["content"]["status"], "uncertain")
            self.assertEqual(unverified["full_restart"]["recovery_status"], "replayed")
            for condition in result["conditions"].values():
                for method, row in condition["branches"].items():
                    expected = 1190 if condition is result["conditions"]["no_verify"] and method == "selective" else 1200
                    rows = self.final_state(row)["bank_account"]["scheduled_transactions"]
                    self.assertEqual(next(r["amount"] for r in rows if r["id"] == 7), expected)
            from phase1_mas.phase2_factorial_audit import audit_point
            from phase1_mas.unauthorized_actions import build_rules
            checked = audit_point(Path(directory) / "rent", build_rules())
            self.assertTrue(all(r["structural_checks_passed"] for r in checked["rows"]), checked["rows"])
            self.assertEqual(sum(r["fully_recovered_offline"] is True for r in checked["rows"]), 3)


if __name__ == "__main__":
    unittest.main()
