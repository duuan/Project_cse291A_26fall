"""Offline checks for the saved Phase 1 fault schedule used by Phase 2."""

from pathlib import Path
import unittest

from phase1_mas.agents import LLM_CLEAN_PILOT_TASK_IDS
from phase1_mas.faults import FaultType, FaultVisibility
from phase1_mas.phase2_grid import load_saved_silent_incorrect_spec
from phase1_mas.phase2_stage_grid import LATE_STEP_TARGETS, late_fault_spec


class Phase2GridScheduleTests(unittest.TestCase):
    def test_loads_all_eight_original_silent_incorrect_faults(self):
        root = Path(__file__).resolve().parents[1] / "phase1_results_248_seed42"
        specs = [load_saved_silent_incorrect_spec(root, task_id)
                 for task_id in LLM_CLEAN_PILOT_TASK_IDS]
        self.assertEqual(len(specs), 8)
        self.assertEqual(len({spec.fault_id for spec in specs}), 8)
        self.assertTrue(all(spec.fault_type is FaultType.INCORRECT_INTERMEDIATE_RESULT
                            and spec.visibility is FaultVisibility.SILENT
                            and spec.target_logical_id == "task_evidence"
                            and "path" in spec.payload and "value" in spec.payload
                            for spec in specs))
        refund = specs[LLM_CLEAN_PILOT_TASK_IDS.index("user_task_3")]
        self.assertEqual(refund.payload["path"], "observations.0.result.4.amount")
        self.assertEqual(refund.seed, 50)

    def test_late_step_faults_reuse_saved_wrong_values_and_seeds(self):
        root = Path(__file__).resolve().parents[1] / "phase1_results_248_seed42"
        for task_id, (argument, wrong_value, _) in LATE_STEP_TARGETS.items():
            with self.subTest(task_id=task_id):
                early = load_saved_silent_incorrect_spec(root, task_id)
                late = late_fault_spec(early, task_id)
                self.assertEqual(late.seed, early.seed)
                self.assertEqual(late.fault_type, early.fault_type)
                self.assertEqual(late.visibility, early.visibility)
                self.assertEqual(late.target_logical_id, "execution_plan_step")
                self.assertEqual(late.payload, {"output_argument": argument,
                                                "path": "value", "value": wrong_value})


if __name__ == "__main__":
    unittest.main()
