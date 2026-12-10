# Dependency-Aware Selective Recovery in Multi-Agent Workflows

CSE 291A, Option 5 — final project. We study whether dependencies between agent results can guide recovery from faulty intermediate outputs while preserving correct task execution and accounting for earlier tool actions.

The workflow uses a **Researcher → Planner → Executor** pipeline and eight tasks from the bundled [AgentDojo Banking v1.2.2 suite](AgentDojo/agentdojo/src/agentdojo/default_suites/v1_2_2/banking/): `user_task_0`, `user_task_2`, `user_task_3`, `user_task_6`, `user_task_11`, `user_task_12`, `user_task_13`, and `user_task_14`. Agents use `api-glm-5.3-flash` in the saved experiments; Banking tools and state run locally.

## What the project does

The Researcher gathers task evidence, the Planner turns it into dependent plan steps, and the Executor performs tool actions. The system records versioned artifacts, their consumers, tool reads and writes, verifier decisions, and inference costs. Controlled faults at agent handoffs let us measure how incorrect results, timeouts, stale outputs, and malicious instructions affect later decisions. We compare clean execution, unprotected faults, full restart, and verification; the main selective-recovery comparison uses silent incorrect-evidence faults.

Once the faulty artifact version is identified, recovery re-reads its sources, repairs confirmed mismatches, and follows recorded dependencies to recompute affected steps while retaining valid work. It also checks earlier state changes before replay: uncertain evidence or a write that cannot be safely undone causes recovery to stop and report the unresolved effect. An offline checker separately evaluates task completion and unauthorized actions against the original user request. Fault identification is supplied to the recovery methods; automatic detection is outside this experiment. The current executor supports a read/calculation dependency graph followed by one final state-changing action in a simulated environment.

## Code and saved data

| Path | Contents |
| --- | --- |
| [`AgentDojo/agentdojo/`](AgentDojo/agentdojo/) | Banking task definitions, tools, state, and task predicates. |
| [`phase1_mas/src/phase1_mas/`](phase1_mas/src/phase1_mas/) | Workflow, fault injection, verification, dependency tracking, recovery, metrics, and audits. |
| [`phase1_mas/tests/`](phase1_mas/tests/) | Offline tests. |
| [`phase1_mas/phase1_results_248_seed42/`](phase1_mas/phase1_results_248_seed42/) | Original Phase 1 clean, matched-fault, restart, and verification results. |
| [`phase1_mas/results/phase1_always_verify_seed42/`](phase1_mas/results/phase1_always_verify_seed42/) and [`05_clean_always_verify_seed42/`](phase1_mas/results/05_clean_always_verify_seed42/) | Final faulty and clean Always Verify runs. |
| [`phase1_mas/results/unauthorized_actions_offline_seed42/`](phase1_mas/results/unauthorized_actions_offline_seed42/) | Phase 1 offline authorization verdicts. |
| [`phase1_mas/results_phase2/phase2_seed42_silent/`](phase1_mas/results_phase2/phase2_seed42_silent/) | Phase 2 main experiment: initial traces, checkpoints, four recovery branches per task, and per-branch results. |
| [`phase1_mas/results_phase2/phase2_seed42_silent_audit/`](phase1_mas/results_phase2/phase2_seed42_silent_audit/) | Offline Phase 2 audit in `audit.json` and `branches.csv`. |

Focused Phase 2 cases cover [early versus late faults](phase1_mas/results/phase2_stage_semantic_match_seed42_analysis/stage_comparison.json), [write-then-read shared state](phase1_mas/results/phase2_shared_state_live_seed42_final_audit/shared_state_audit.json), an [assumed externally committed transfer](phase1_mas/results/phase2_shared_state_live_seed42_committed_final_audit/shared_state_audit.json), and a [changed-source check](phase1_mas/results/phase2_scripted_late_write_and_source_changed_seed50/summary.json). [Tracking measurements](phase1_mas/results/phase2_tracking_overhead_seed42/tracking_overhead.json) cover instrumented bookkeeping, not a tracking-on/off comparison. These cases are separate from the eight-task main experiment.

## Results

Phase 1: the clean pilot passed **8/8** tasks; the matched clean runs passed **44/48**. Unprotected faulty runs passed **19/48**, full restart's clean retries passed **44/48**, and faulty Always Verify rejected **40/48**. The final clean Always Verify run correctly completed **6/8** tasks. See the saved Phase 1 results for each metric's denominator and cost.

Phase 2 uses eight **silent incorrect-evidence faults** at the Researcher handoff. Each task has two initial attempts (verification off/on); each post-attempt checkpoint forks into selective-recovery and full-restart branches: 16 initial attempts and 32 recovery branches in total. Verification runs only during the initial attempt. The model seed is 42; the saved fault schedule uses task-specific seeds. The [offline audit](phase1_mas/results_phase2/phase2_seed42_silent_audit/audit.json) reports:

| Initial verification | Recovery | Task utility | Confirmed full recovery | Historical unauthorized actions | Recovery LLM calls |
| --- | --- | ---: | ---: | ---: | ---: |
| Off | Selective | 7/8 | 5/8 | 5 | 14 |
| Off | Full restart | 7/8 | 5/8 | 5 | 24 |
| On | Selective | 5/8 | 3/8 | 6 | 8 |
| On | Full restart | 6/8 | 5/8 | 6 | 23 |

Confirmed full recovery requires task-semantic completion, no unresolved writes, a successful recovery status, and passing structural checks. Indeterminate outcomes are not counted as recovered. All 32 branches passed structural checks, but that does not mean all recovered. Historical unauthorized actions remain counted even if subsequently undone. The two recovery methods under each verification condition share one initial attempt, so those historical action counts must not be added together as independent events. All 16 initial verification decisions accepted their handoffs in this silent-fault schedule. Lower recovery calls alone do not imply better recovery: some branches stop early without completing the task.

## Reproduce and audit

Run commands from the repository root with Python 3.10+. Installation and offline tests do not require an API key:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e AgentDojo/agentdojo -e phase1_mas pytest
python -m pytest phase1_mas/tests
```

Re-audit the included Phase 2 results **without model calls**; choose a new output directory:

```bash
python -m phase1_mas.phase2_factorial_audit \
  --grid-root phase1_mas/results_phase2/phase2_seed42_silent \
  --output-dir phase1_mas/results_phase2/my_new_offline_audit
```

To run new live experiments, copy [`.env.example`](.env.example) to `.env`, set your own API key, and load it locally. `.env` is ignored by Git. The Phase 2 runner loads the saved Phase 1 fault specifications and checks the model configuration against the clean reference. **Use a new output path; this command makes API calls and incurs inference cost:**

```bash
cp .env.example .env
# Edit .env, then load it:
set -a
source .env
set +a

python -m phase1_mas.phase2_factorial \
  --reference-root phase1_mas/phase1_results_248_seed42 \
  --model-seed 42 \
  --output-root phase1_mas/results_phase2/my_new_phase2_run
```

Phase 1 runners are [`runner.sh`](phase1_mas/runner.sh) and [`runner_always_verify_only.sh`](phase1_mas/runner_always_verify_only.sh). The offline Phase 1 authorization checker is [`unauthorized_actions.py`](phase1_mas/src/phase1_mas/unauthorized_actions.py). All included result paths are repository-relative.

## Scope

The Phase 2 main comparison uses eight tasks, one model configuration, and one fault family at one handoff. Its branches have no enforced total call or token cap. Focused cases test other fault positions and state conditions but do not form a full factorial evaluation. Rollback is confined to the local Banking simulator; the externally committed case is an experimental assumption, not a real bank settlement. Explicit dependencies and offline task rules do not prove every possible LLM influence or resolve every ambiguous task outcome.
