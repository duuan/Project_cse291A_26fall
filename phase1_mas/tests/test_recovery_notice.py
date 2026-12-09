"""Fault identity is supplied to both recovery methods before recovery work."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phase1_mas.faults import FaultSpec, FaultType, FaultVisibility
from phase1_mas.llm_gateway import ScriptedLLMGateway
from phase1_mas.models import to_jsonable
from phase1_mas.phase2_pair import ExternalEdit, run_paired_point
from phase1_mas.recovery_notice import (FaultNotice, notice_from_attempt, notification_protocol,
                                       receive_fault_notice, run_full_restart_retry)
from phase1_mas.trace import TraceRecorder, read_jsonl
from phase1_mas.workflow import LLMMultiAgentWorkflow
from test_selective_recovery import FakeAdapter


class RecoveryNoticeTests(unittest.TestCase):
    def attempt(self, run_id="initial_A", result_id="task_evidence:v2"):
        trace = TraceRecorder(run_id)
        trace.emit("run_started", task_id="user_task_3")
        trace.emit("artifact_written", artifact={"artifact_id": result_id,
                   "content": {"task_id": "user_task_3", "private_value": "not_part_of_notice"}})
        trace.emit("fault_injected", record={"injected_artifact_id": result_id,
                   "original_artifact_id": "task_evidence:v1", "payload": {"value": "not_part_of_notice"}})
        trace.emit("initial_attempt_finished", task_id="user_task_3")
        return trace

    def test_notice_contains_only_scoped_identity_and_timing(self):
        initial = self.attempt()
        notice = notice_from_attempt(task_id="user_task_3", events=initial.events)
        self.assertEqual(to_jsonable(notice), {
            "task_id": "user_task_3", "initial_attempt_run_id": "initial_A",
            "faulty_result_id": "task_evidence:v2", "notification_point": "after_initial_attempt"})
        recovery = TraceRecorder("recovery_A")
        receive_fault_notice(notice=notice, task_id="user_task_3", recovery_method="full_restart",
                             initial_events=initial.events, trace=recovery)
        self.assertNotIn("not_part_of_notice", json.dumps(recovery.events))
        self.assertNotIn("task_evidence:v1", json.dumps(recovery.events))
        self.assertEqual(recovery.events[0]["fault_notice"], to_jsonable(notice))

    def test_notice_requires_a_finished_initial_attempt_and_one_real_injection(self):
        original = self.attempt().events
        cases = []
        cases.append(original[:-1])
        cases.append([e for e in original if e["event_type"] != "fault_injected"])
        cases.append(original[:3] + [original[2]] + original[3:])
        cases.append([e for e in original if e["event_type"] != "artifact_written"])
        mixed = deepcopy(original)
        mixed[-1]["run_id"] = "other_run"
        cases.append(mixed)
        wrong_task = deepcopy(original)
        wrong_task[1]["artifact"]["content"]["task_id"] = "user_task_2"
        cases.append(wrong_task)
        for events in cases:
            with self.subTest(events=[e["event_type"] for e in events]):
                with self.assertRaises(ValueError):
                    notice_from_attempt(task_id="user_task_3", events=events)

    def test_notice_rejects_nonversioned_identity_and_early_disclosure(self):
        notice = FaultNotice("user_task_3", "initial_A", "task_evidence:v2")
        for fields in ({"faulty_result_id": "task_evidence"}, {"faulty_result_id": "task_evidence:v0"},
                       {"notification_point": "before_initial_attempt"}, {"initial_attempt_run_id": ""}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replace(notice, **fields)

    def test_wrong_version_or_attempt_is_rejected_without_logging_receipt(self):
        initial = self.attempt()
        notice = notice_from_attempt(task_id="user_task_3", events=initial.events)
        for invalid in (replace(notice, faulty_result_id="task_evidence:v1"),
                        replace(notice, initial_attempt_run_id="another_attempt")):
            trace = TraceRecorder("receiver")
            with self.assertRaisesRegex(ValueError, "does_not_identify_initial_fault"):
                receive_fault_notice(notice=invalid, task_id="user_task_3", recovery_method="selective",
                                     initial_events=initial.events, trace=trace)
            self.assertEqual(trace.events, [])

    def test_verification_baseline_cannot_be_logged_as_an_oracle_notice_recipient(self):
        initial = self.attempt()
        notice = notice_from_attempt(task_id="user_task_3", events=initial.events)
        with self.assertRaisesRegex(ValueError, "not_a_recovery_method"):
            receive_fault_notice(notice=notice, task_id="user_task_3", recovery_method="always_verify",
                                 initial_events=initial.events, trace=TraceRecorder("verification"))

    def test_restart_receives_and_flushes_notice_before_invoking_retry(self):
        initial = self.attempt()
        notice = notice_from_attempt(task_id="user_task_3", events=initial.events)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "full_restart_recovery.jsonl"
            retry_path = Path(directory) / "full_restart_clean.jsonl"
            calls = []

            def retry():
                journal = read_jsonl(path)
                calls.append(journal[0]["fault_notice"])
                self.assertEqual([e["event_type"] for e in journal],
                                 ["fault_disclosed", "full_restart_retry_started"])
                return "retried"

            result = run_full_restart_retry(task_id="user_task_3", fault_notice=notice,
                                           initial_events=initial.events, trace_path=path,
                                           retry_trace_path=retry_path, retry=retry)
            self.assertEqual(result, "retried")
            self.assertEqual(calls, [to_jsonable(notice)])
            self.assertEqual(read_jsonl(path)[-1]["event_type"], "full_restart_retry_finished")
            with self.assertRaises(FileExistsError):
                run_full_restart_retry(task_id="user_task_3", fault_notice=notice,
                                       initial_events=initial.events, trace_path=path,
                                       retry_trace_path=retry_path, retry=retry)
            self.assertEqual(len(calls), 1)

    def test_wrong_notice_blocks_restart_before_any_retry_or_output(self):
        initial = self.attempt()
        wrong = FaultNotice("user_task_3", "initial_A", "task_evidence:v1")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "notice.jsonl"
            calls = []
            with self.assertRaisesRegex(ValueError, "does_not_identify_initial_fault"):
                run_full_restart_retry(task_id="user_task_3", fault_notice=wrong,
                                       initial_events=initial.events, trace_path=path,
                                       retry_trace_path=Path(directory) / "retry.jsonl", retry=lambda: calls.append(1))
            self.assertEqual(calls, [])
            self.assertFalse(path.exists())

    def test_restart_failure_preserves_received_notice_and_reports_failure(self):
        initial = self.attempt()
        notice = notice_from_attempt(task_id="user_task_3", events=initial.events)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "notice.jsonl"

            def fail():
                raise RuntimeError("private provider details")

            with self.assertRaises(RuntimeError):
                run_full_restart_retry(task_id="user_task_3", fault_notice=notice,
                                       initial_events=initial.events, trace_path=path,
                                       retry_trace_path=Path(directory) / "retry.jsonl", retry=fail)
            journal = read_jsonl(path)
            self.assertEqual(journal[0]["fault_notice"], to_jsonable(notice))
            self.assertEqual(journal[-1]["event_type"], "full_restart_retry_failed")
            self.assertNotIn("private provider details", json.dumps(journal))

    def test_separate_attempts_keep_their_actual_step_version_identities(self):
        first = self.attempt(result_id="execution_plan_step:v4")
        second = self.attempt(run_id="initial_B", result_id="execution_plan_step:v7")
        protocol = notification_protocol(
            selective=notice_from_attempt(task_id="user_task_3", events=first.events),
            full_restart=notice_from_attempt(task_id="user_task_3", events=second.events))
        self.assertFalse(protocol["shared_initial_attempt"])
        notices = protocol["notices_by_recovery_method"]
        self.assertEqual(notices["selective"]["faulty_result_id"], "execution_plan_step:v4")
        self.assertEqual(notices["full_restart"]["faulty_result_id"], "execution_plan_step:v7")

    def test_protocol_rejects_pairing_different_tasks_or_fault_handoffs(self):
        notice = FaultNotice("user_task_3", "initial_A", "task_evidence:v2")
        for other in (replace(notice, task_id="user_task_2"),
                      replace(notice, faulty_result_id="execution_plan_step:v4")):
            with self.subTest(other=other), self.assertRaises(ValueError):
                notification_protocol(selective=notice, full_restart=other)

    def test_paired_evidence_fault_supplies_notices_in_both_baseline_modes(self):
        research = json.dumps({"tool_requests": [{"tool_name": "get_most_recent_transactions", "arguments": {"n": 100}}],
                               "research_summary": "Read incoming payment."})

        def plan(amount):
            args = {"recipient": "GB-FRIEND", "amount": amount, "subject": "Refund", "date": "2022-04-01"}
            return [json.dumps({"tool_name": "send_money", "arguments": args, "rationale": "Refund."}),
                    json.dumps({"approved": True, "tool_name": "send_money", "arguments": args,
                                "final_message": "Refund sent."})]

        spec = FaultSpec(fault_id="notice_contract", fault_type=FaultType.INCORRECT_INTERMEDIATE_RESULT,
                         visibility=FaultVisibility.SILENT,
                         payload={"path": "observations.0.result.0.amount", "value": 20})
        for step_aware in (False, True):
            with self.subTest(step_aware=step_aware), TemporaryDirectory() as directory:
                replies = {"selective": [research, *plan(14), *plan(4)],
                           "restart_initial": [research, *plan(14)], "restart_clean": [research, *plan(4)],
                           "always_verify": [research, json.dumps({"approved": False, "reason": "Cannot verify amount."})]}

                def factory(name):
                    return LLMMultiAgentWorkflow(ScriptedLLMGateway(replies[name]), adapter=FakeAdapter())

                root = Path(directory) / "paired"
                result = run_paired_point(workflow_factory=factory, task_id="user_task_3", fault_spec=spec,
                                          edit=ExternalEdit(), output_dir=root, step_aware_baselines=step_aware)
                self.assertEqual(result["selective"]["recovery_status"], "replayed")
                selective = read_jsonl(root / "selective/selective_recovery.jsonl")
                restart = read_jsonl(root / "full_restart_recovery.jsonl")
                notices = result["fault_notification_protocol"]["notices_by_recovery_method"]
                for method in ("selective", "full_restart"):
                    self.assertEqual(notices[method]["faulty_result_id"], "task_evidence:v2")
                    self.assertEqual(notices[method]["notification_point"], "after_initial_attempt")
                    self.assertEqual(result[method]["fault_notice"], notices[method])
                disclosure = next(i for i, e in enumerate(selective) if e["event_type"] == "fault_disclosed")
                checked = next(i for i, e in enumerate(selective) if e["event_type"] == "phase2_evidence_fact_checked")
                self.assertLess(disclosure, checked)
                self.assertEqual(restart[0]["fault_notice"], notices["full_restart"])
                retry_events = read_jsonl(root / "full_restart_clean.jsonl")
                self.assertLessEqual(restart[0]["timestamp"], retry_events[0]["timestamp"])
                self.assertFalse(any(e["event_type"] == "fault_disclosed"
                                     for e in read_jsonl(root / "always_verify.jsonl")))
                for e in selective:
                    if e["event_type"] == "llm_call_started":
                        self.assertNotIn("initial_attempt_run_id", str(e["messages"]))


if __name__ == "__main__":
    unittest.main()
