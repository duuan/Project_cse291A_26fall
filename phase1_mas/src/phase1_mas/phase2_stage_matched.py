"""Run early and late faults on the same tasks with one code/config snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .faults import FaultSpec
from .llm_gateway import LLMRequestError
from .phase2_grid import load_saved_silent_incorrect_spec
from .phase2_pair import ExternalEdit, run_paired_point
from .phase2_stage_grid import LATE_STEP_TARGETS, late_fault_spec
from .recovery import _public_llm_configuration
from .selective_pilot import DEFAULT_REFERENCE_SUMMARY
from .unauthorized_actions import build_rules
from .workflow import LLMMultiAgentWorkflow


def main() -> None:
    parser = argparse.ArgumentParser(description="Run matched early/late Phase 2 fault pairs")
    parser.add_argument("--tasks", nargs="+", choices=tuple(LATE_STEP_TARGETS),
                        default=("user_task_0", "user_task_13"))
    parser.add_argument("--reference-root", type=Path,
                        default=Path("phase1_mas/phase1_results_248_seed42"))
    parser.add_argument("--reference-summary", type=Path, default=DEFAULT_REFERENCE_SUMMARY)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error(f"Refusing to overwrite existing results: {args.output_root}")
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Duplicate tasks are not allowed")
    reference = json.loads(args.reference_summary.read_text(encoding="utf-8"))
    specs: dict[str, tuple[FaultSpec, FaultSpec]] = {}
    for task_id in args.tasks:
        early = load_saved_silent_incorrect_spec(args.reference_root, task_id)
        specs[task_id] = (early, late_fault_spec(early, task_id))

    def factory(_: str) -> LLMMultiAgentWorkflow:
        workflow = LLMMultiAgentWorkflow.from_env()
        if _public_llm_configuration(workflow) != reference["llm_configuration"]:
            raise ValueError("LLM configuration differs from saved Phase 1 reference")
        return workflow

    factory("preflight")
    rules = build_rules()
    args.output_root.mkdir(parents=True, exist_ok=False)
    completed, failures = [], []
    for task_id in args.tasks:
        for stage, spec in zip(("early", "late"), specs[task_id]):
            output_dir = args.output_root / stage / task_id
            try:
                result = run_paired_point(
                    workflow_factory=factory, task_id=task_id,
                    fault_spec=spec, edit=ExternalEdit(), output_dir=output_dir,
                    authorization_rule=rules[task_id], step_aware_baselines=True,
                )
            except LLMRequestError:
                raise
            except (ValueError, RuntimeError) as error:
                row = {"task_id": task_id, "stage": stage,
                       "error_type": type(error).__name__, "reason": str(error),
                       "partial_result_dir": str(output_dir)}
                failures.append(row)
                print(json.dumps({"status": "failed", **row}, ensure_ascii=False), flush=True)
            else:
                row = {"task_id": task_id, "stage": stage,
                       "matched_step_and_sources": (result["step_schedule_check"]["matched_step_and_sources"]
                                                    if stage == "late" else None),
                       "result_path": str(output_dir / "paired_result.json")}
                completed.append(row)
                print(json.dumps({"status": "completed", **row}, ensure_ascii=False), flush=True)
            (args.output_root / "grid_progress.json").write_text(
                json.dumps({"completed": completed, "failed": failures}, indent=2) + "\n",
                encoding="utf-8")


if __name__ == "__main__":
    main()
