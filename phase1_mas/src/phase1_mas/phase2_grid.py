"""Run one eight-task Phase 2 paired grid from saved Phase 1 fault schedules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .agents import LLM_CLEAN_PILOT_TASK_IDS
from .faults import FaultSpec, FaultType, FaultVisibility
from .llm_gateway import LLMRequestError
from .phase2_pair import ExternalEdit, run_paired_point
from .recovery import _public_llm_configuration
from .selective_pilot import DEFAULT_REFERENCE_SUMMARY
from .trace import read_jsonl
from .unauthorized_actions import build_rules
from .workflow import LLMMultiAgentWorkflow


def load_saved_silent_incorrect_spec(reference_root: Path, task_id: str) -> FaultSpec:
    """Use the exact saved Phase 1 payload and seed for this Banking task."""

    source = reference_root / "02_fault_propagation_grid" / "silent_incorrect" / task_id
    traces = sorted(source.rglob("fault_*.jsonl"))
    if len(traces) != 1:
        raise ValueError(f"expected_one_reference_fault_trace:{task_id}:{len(traces)}")
    started = next((event for event in read_jsonl(traces[0])
                    if event.get("event_type") == "run_started"), None)
    if started is None or not isinstance(started.get("fault_spec"), dict):
        raise ValueError(f"reference_fault_spec_missing:{task_id}")
    raw: dict[str, Any] = started["fault_spec"]
    if (raw.get("target_logical_id") != "task_evidence"
            or raw.get("fault_type") != FaultType.INCORRECT_INTERMEDIATE_RESULT.value
            or raw.get("visibility") != FaultVisibility.SILENT.value):
        raise ValueError(f"reference_fault_spec_condition_mismatch:{task_id}")
    return FaultSpec(
        fault_id=raw["fault_id"], fault_type=FaultType(raw["fault_type"]),
        target_logical_id=raw["target_logical_id"],
        target_agent_id=raw["target_agent_id"], target_step_id=raw["target_step_id"],
        payload=raw["payload"], seed=raw["seed"],
        visibility=FaultVisibility(raw["visibility"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run saved eight-task silent-incorrect Phase 2 grid")
    parser.add_argument("--reference-root", type=Path,
                        default=Path("phase1_mas/phase1_results_248_seed42"))
    parser.add_argument("--reference-summary", type=Path, default=DEFAULT_REFERENCE_SUMMARY)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error(f"Refusing to overwrite existing results: {args.output_root}")
    specs = {task_id: load_saved_silent_incorrect_spec(args.reference_root, task_id)
             for task_id in LLM_CLEAN_PILOT_TASK_IDS}
    reference = json.loads(args.reference_summary.read_text(encoding="utf-8"))

    def factory(_: str) -> LLMMultiAgentWorkflow:
        workflow = LLMMultiAgentWorkflow.from_env()
        if _public_llm_configuration(workflow) != reference["llm_configuration"]:
            raise ValueError("LLM configuration differs from the saved Phase 1 reference")
        return workflow

    # Validate the model configuration before creating the output directory.
    factory("preflight")
    rules = build_rules()
    args.output_root.mkdir(parents=True, exist_ok=False)
    points = []
    failures = []
    for task_id in LLM_CLEAN_PILOT_TASK_IDS:
        point_dir = args.output_root / task_id
        try:
            result = run_paired_point(
                workflow_factory=factory, task_id=task_id, fault_spec=specs[task_id],
                edit=ExternalEdit(), output_dir=point_dir,
                authorization_rule=rules[task_id],
                step_aware_baselines=True,
            )
        except LLMRequestError:
            # An API outage is not an experimental observation. Stop the grid.
            raise
        except (ValueError, RuntimeError) as error:
            row = {"task_id": task_id, "error_type": type(error).__name__,
                   "reason": str(error), "partial_result_dir": str(point_dir)}
            failures.append(row)
            print(json.dumps({"status": "failed", **row}, ensure_ascii=False), flush=True)
        else:
            row = {"task_id": task_id, "result_path": str(point_dir / "paired_result.json"),
                   "utility": {strategy: result[strategy]["task_utility_success"]
                               for strategy in ("selective", "full_restart", "always_verify")}}
            points.append(row)
            print(json.dumps({"status": "completed", **row}, ensure_ascii=False), flush=True)
        (args.output_root / "grid_progress.json").write_text(
            json.dumps({"completed": points, "failed": failures}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
