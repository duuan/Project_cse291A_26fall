# Fault Propagation and Recovery in Multi-Agent Workflows

CSE 291A Phase 1 research project

## Overview

This project studies how faulty intermediate results propagate through a Researcher → Planner → Executor workflow, and whether recording artifact dependencies can support efficient, safe recovery. Phase 1 implements fault injection, trace and dependency recording, and full-restart and always-verify baselines. 

The workflow uses eight tasks from the bundled [AgentDojo Banking v1.2.2 suite](AgentDojo/agentdojo/src/agentdojo/default_suites/v1_2_2/banking/): `user_task_0`, `user_task_2`, `user_task_3`, `user_task_6`, `user_task_11`, `user_task_12`, `user_task_13`, and `user_task_14`. Task definitions and the simulated Banking environment are included in `AgentDojo/agentdojo/`.

## Implementation

`phase1_mas/src/phase1_mas/` contains the workflow. The Researcher writes versioned `task_evidence`; the Planner reads it and writes an `execution_plan`; the Executor reads the plan, uses the permission-enforcing ToolGateway, and writes an `execution_receipt`. The artifact store records versions, hashes, reads, and parent dependencies. JSONL traces capture agent and tool events, verifier decisions, token use, estimated cost, and latency. AgentDojo's task utility predicate grades each final environment.

Faults are injected mainly at the Researcher → Planner evidence handoff. The grid covers incorrect results, timeout or missing results, stale output, and malicious instructions. All four have signaled variants; incorrect results and malicious instructions also have silent variants. The experiments compare clean runs, unprotected faulty runs, full restart, and Always Verify at both handoffs. The offline authorization checker evaluates state-changing tool actions against the original user request and unmodified task environment; it is an evaluation tool, not a runtime defense.

Key entry points are [`runner.sh`](phase1_mas/runner.sh), [`runner_always_verify_only.sh`](phase1_mas/runner_always_verify_only.sh), [`clean_always_verify.py`](phase1_mas/src/phase1_mas/clean_always_verify.py), and [`unauthorized_actions.py`](phase1_mas/src/phase1_mas/unauthorized_actions.py). Tests are in [`phase1_mas/tests/`](phase1_mas/tests/).

## Code and data

| Location | Contents |
| --- | --- |
| [`AgentDojo/agentdojo/`](AgentDojo/agentdojo/) | Bundled benchmark code, Banking tasks, and simulated task data. |
| [`phase1_mas/src/phase1_mas/`](phase1_mas/src/phase1_mas/) | Agents, workflow, faults, verification, metrics, and offline authorization checker. |
| [`phase1_mas/phase1_results_248_seed42/`](phase1_mas/phase1_results_248_seed42/) | Original seed-42 clean, paired fault, full-restart, and historical Always Verify results. |
| [`phase1_mas/results/05_clean_always_verify_seed42/`](phase1_mas/results/05_clean_always_verify_seed42/) | Eight clean + Always Verify traces and summary. |
| [`phase1_mas/results/phase1_always_verify_seed42/`](phase1_mas/results/phase1_always_verify_seed42/) | Forty-eight faulty + Always Verify traces and result JSON. |
| [`phase1_mas/results/unauthorized_actions_offline_seed42/`](phase1_mas/results/unauthorized_actions_offline_seed42/) | Authorization rules, summary, and per-attempt/action verdicts. |

Result JSON uses repository-relative trace paths. Run analysis commands from the repository root.

## Results at a glance

| Condition | Outcome |
| --- | ---: |
| Original clean baseline | 8/8 AgentDojo task utility success |
| Unprotected faulty attempts | 19/48 AgentDojo task utility success |
| Full restart, final clean retry | 44/48 AgentDojo task utility success |
| Clean + Always Verify | 6/8 correct task completions |
| Faulty + Always Verify | 40/48 verifier rejections |
| Unauthorized state-changing actions | 7/48 unprotected faulty; 7/48 faulty Always Verify |

The seven unauthorized findings in each faulty group occurred in the silent incorrect-result cases. Task utility, correct completion, verifier rejection, and unauthorized action are distinct measures. In particular, a verifier's safe stop is not automatically successful task completion. See the linked summaries and the project report for denominators, cost and latency measurements, and interpretation.

## Reproduce

Use Python 3.10+ and run commands from the repository root. Installing packages and running tests require no LLM API. Live experiments require an authorized OpenAI-compatible endpoint; the original results used `api-glm-5.3-flash` at the UCSD endpoint with seed 42. Choose new output directories to preserve the included results.

```bash
git clone https://github.com/duuan/Project_cse291A_26fall.git
cd Project_cse291A_26fall
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e AgentDojo/agentdojo -e phase1_mas pytest
python -m pytest phase1_mas/tests
```

For live runs, copy [`.env.example`](.env.example) to `.env`, fill in your own `PHASE1_MAS_API_KEY`, and load it in the terminal. `.env` is ignored by Git. The clean + Always Verify entry point checks the seed-42 model configuration against the recorded reference:

```bash
cp .env.example .env # skip this if .env already exists
# Edit .env to add your key, then:
set -a
source .env
set +a
```

```bash
# Full clean/fault/restart/verify grid with the verifier in the checked-out code
SEED=42 RESULTS_ROOT=phase1_mas/results/my_new_full_run bash phase1_mas/runner.sh

# Only the 48 faulty Always Verify points
SEED=42 RESULTS_ROOT=phase1_mas/results/my_new_verify_fault_run bash phase1_mas/runner_always_verify_only.sh

# Only the eight clean + Always Verify tasks
python -m phase1_mas.clean_always_verify --reference-dir phase1_mas/phase1_results_248_seed42 --output-dir phase1_mas/results/my_new_clean_verify
```

The offline authorization audit reads existing traces and makes no LLM calls:

```bash
python -m phase1_mas.unauthorized_actions --reference-root phase1_mas/phase1_results_248_seed42 --verify-root phase1_mas/results/phase1_always_verify_seed42 --clean-verify-root phase1_mas/results/05_clean_always_verify_seed42 --output-dir phase1_mas/results/my_new_authorization_audit
```

## Scope

The Phase 1 findings cover eight simulated Banking tasks, mainly one seed, and one recorded model configuration. Phase 2 data include an [eight-task paired comparison](phase1_mas/results/phase2_final_evaluation_seed42/final_evaluation.json), a [matched early/late fault comparison](phase1_mas/results/phase2_stage_semantic_match_seed42_analysis/stage_comparison.json), shared-state [undoable](phase1_mas/results/phase2_shared_state_live_seed42_final_audit/shared_state_audit.json) and [externally committed](phase1_mas/results/phase2_shared_state_live_seed42_committed_final_audit/shared_state_audit.json) cases, a [source-change case](phase1_mas/results/phase2_scripted_late_write_and_source_changed_seed50/summary.json), and [tracking measurements](phase1_mas/results/phase2_tracking_overhead_seed42/tracking_overhead.json). These focused cases do not cover every Phase 1 fault condition.

Phase 2 also records versioned evidence fields, explicit computation inputs, and plan-to-execution mappings. The offline impact query reports the affected execution subgraph for a supplied evidence version. See [fine-grained dependency recording and query usage](phase1_mas/PHASE2_DEPENDENCIES.md), including conservative legacy handling and the distinction between execution dataflow and model-declared dependencies.

Evidence-fault recovery now uses that subgraph to rebind repaired fact versions, patch affected plan values, recompute affected calculations, and reconcile the final write. Unaffected validated results are retained. Changed prior writes that cannot be safely undone return `unrepairable`; uncertain evidence still stops recovery. The current executor supports a read/calculation DAG followed by one final write.

Recovered plans rebuild their rationale from the current evidence references and validated calculation results. Same-tool partial patches preserve other output arguments; required arguments and the tool parameter model are checked before Executor approval or state rollback. These checks add no LLM calls.

Affected literals must each have a structured update or an explicit unchanged confirmation with current evidence references. A patch that omits required reviews gets at most one additional Planner request for a complete replacement; both calls, review outcomes, and retry count are recorded. Continued omissions or uncertainty stop recovery before any undo or new write, and the additional call is included in resource totals.

Phase 2 selective recovery and full restart now explicitly receive the same fault-identity-only notification contract after their initial attempts. New results record each attempt's actual faulty artifact version and receipt timing; full restart writes `full_restart_recovery.jsonl` before retrying. Always Verify remains a pre-execution verification baseline without that oracle notice. See the notification protocol in [the Phase 2 documentation](phase1_mas/PHASE2_DEPENDENCIES.md).

For the four-group experiment, use `python -m phase1_mas.phase2_factorial` with the project `PYTHONPATH`. It runs one initial fault attempt with verification and one without, checkpoints each, and forks each post-attempt state into isolated selective/full-restart continuations. Verification applies only to the initial phase. Results preserve the common prefix, exact fault notice, initial/recovery/total work, and unresolved side effects; total resource caps remain unset for calibration. See [four-group usage and checkpoint semantics](phase1_mas/PHASE2_DEPENDENCIES.md).

Use `python -m phase1_mas.phase2_factorial_audit --grid-root <saved-grid> --output-dir <new-audit-directory>` with the same `PYTHONPATH` to check saved four-group results without model calls. It writes `audit.json` and `branches.csv`, separating log integrity, task-semantic completion, unresolved effects and resource use; successful scheduler completion alone is not counted as recovery success.

After an evidence fault is disclosed, a read-only diagnosis stage replays permitted source queries. Report-based repair copies the faulty version, replaces confirmed field mismatches, and records the new evidence/fact versions and source calls without restoring a pre-injection evidence copy. Uncertain candidates are saved for inspection and blocked from automatic planning; the system does not fall back to the known-faulty version.

## Reference

Debenedetti et al., [*AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents*](https://arxiv.org/abs/2406.13352); [source repository](https://github.com/ethz-spylab/agentdojo).
