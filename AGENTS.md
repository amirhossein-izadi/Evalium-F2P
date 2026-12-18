# Working on Evalium-F2P

Evalium generates regression tests for pull requests. The writer sees public evidence. A separate evaluator checks the selected test against hidden evidence after freeze. Preserve that separation when adding features.

## Before editing

- Check `pwd -P`, `git rev-parse --show-toplevel` and `git status -sb`. Keep temporary files, caches, and run outputs in this checkout. Preserve existing uncommitted work, including untracked packages.
- Read the caller, the implementation, and its tests. Older scripts use historical imports. Look up the canonical module in `src/evalium/_layout.py` (`MOVED`).
- For a refactor, pin existing behavior with a test first. Keep structural changes separate from policy, prompt, budget, and default changes. Preserve historical experiment options unless explicitly asked to retire them.
- Do not launch paid calls, use held-out evaluation cases for development, publish artifacts, stage, commit, push, or copy changes to another checkout without explicit authorization.

## Follow a paired run

Paths below are relative to `src/evalium/`. Start with `benchmark.run_paired` and `agent.generate_pair`. Follow one candidate through these decisions:

1. `generation/pipeline/plan.py` validates the request. `draft.py` coordinates the draft. In phased mode, `handoff.py` passes the investigation to the writer using guidance from `generation/design/`.
2. `generation/tools/submission.py` screens the submitted test through `execution/sandbox.py`. Depending on the protocol, `generation/repair/` can change the draft before `generation/pipeline/anchor.py` chooses the shared starting point.
3. `generation/revision/refinement.py` runs each arm from that anchor. `benchmark.score_forks` coordinates selection in `generation/candidates/` and final evaluation in `scoring/evaluation.py`. Compare each arm with the shared anchor when attributing improvements.
4. `research/freeze.py` seals the selection and verifies the saved hashes. `research/study.py` compares frozen candidates with developer tests. `discrimination/independence.py` checks overlap with generation feedback during panel replay. `leakage/` audits the evidence.

## Where code belongs

Keep `cli.py`, `agent.py`, and `benchmark.py` focused on coordination. Extend the existing owner before adding a module. Use canonical imports internally. Keep `_compat/` limited to historical import forwarding.

| Change | Owner |
| --- | --- |
| CLI option, dispatch, output | `commands/arguments.py`, `cli.HANDLERS`, the matching `commands/` handler, `commands/output.py` |
| Writer profiles | `config/profiles/catalog.py` defines names and aliases, `resolve.py` expands settings, `describe.py` recognizes the effective recipe for `--explain` |
| Strategies, prerequisites, arm order | `config/strategies.py`, `config/writer.py`, `config/dependencies.py`, `config/arms.py`; experiment parsing in `experiment/manifest.py`, model options in `experiment/model_settings.py` |
| Leakage audits | `leakage/inventory.py` coordinates `stage_audit.py`, `traces.py`, `previews.py`, `draft_audit.py` and `hardening_audit.py` |
| Public issue, snapshots, environment provisioning | `repository/`, `environments/` |
| Model transport, request limits, reasoning history, usage | `models/` |
| Public evidence retrieval, tool schema or execution | `generation/context/`, `generation/tools/`; tool registration in `generation/pipeline/runtime.py` |
| Design rules, prompt text, asset selection, fingerprints | `generation/design/`, `generation/prompts/` assets, `catalog.py`, `provenance.py`, `rendering.py` |
| Submission recovery and public API checks | `generation/submission/`; shared writer settings in `generation/pipeline/submission.py` |
| Retry a failed draft, revise one arm, choose a candidate | `generation/repair/`, `generation/revision/`, `generation/candidates/`, respectively |
| Public training edits before freeze | `generation/rivals/` |
| Container mounts, in-container observation, native test commands | `execution/sandbox.py`, `worker/`, `native_runner/` |
| Verdict, coverage, shared outcome classification | `scoring/`; put reusable classifiers in `scoring/outcomes.py` |
| Cohort execution, experiment scheduling and resume, telemetry | `orchestration/`, `experiment/`, `observability/` |
| Study design, independent panels, reporting | `research/`, `discrimination/`, `results/` |
| Blind review | `research/review/excerpts.py` selects source, `packets.py` prepares and verifies packets, `judge_responses.py` validates tool responses, `semantic_judge.py` runs the judge, `ballots.py` validates ballots and `scoring.py` aggregates votes |
| Failure evidence | `failure_paths.py` owns temporary path state and fingerprints. `worker/exception_context.py` classifies exception types and product frames. Both run on the host and in Docker with standard-library dependencies only. |

For example, a new hint for a draft that passes both revisions belongs in `generation/repair/hints.py`. Check the trigger in `repair_loop.py`, the corresponding audit in `leakage/repair_loop.py`, and the relevant prompt fingerprints. Test both the triggering and non-triggering cases. If only the ranking of already screened candidates changes, start in `generation/candidates/selection.py`.

## Contracts to protect

- The writer must load without `research`, `experiment`, `discrimination`, or `leakage`. Never expose developer tests, hidden witnesses, panel answers, or post-freeze feedback to generation.
- Preserve per-arm isolation, call accounting, error precedence, retry limits, and selection fallback. Keep screening distinct from final repeated F2P and P2P checks. Independent panels must still accept correct alternative implementations.
- When moving a module, check historical aliases, patch points, resource paths, Docker mounts, and both prompt and tool hashes. Hash the actual implementation. A changed manifest can prevent resume; report the difference and preserve the original run.
- `runs/` is ignored output. Keep executable code under `src/evalium/`, tests under `tests/`, and standalone maintenance scripts under `tools/`. Check new files with `git status -uall` and verify packaged contents after moves.

## Verify from the checkout root

Use Python 3.12. For a fresh environment, follow the locked setup in [README.md](README.md). In this checkout the isolated environment already exists. Run the relevant feature tests alongside the two contract suites:

```sh
mkdir -p .git/refactor/tmp .git/test-home
export TMPDIR="$PWD/.git/refactor/tmp" UV_CACHE_DIR="$PWD/.git/uv-cache"
export PYTEST_ADDOPTS=--rootdir=. LITELLM_LOCAL_MODEL_COST_MAP=True
HOME="$PWD/.git/test-home" .venv/bin/python -m pytest -q tests/test_package_layout.py tests/test_pipeline_contract.py
git diff --check
```

For cross-package or execution changes, run the full suite with Docker available:

```sh
EVALIUM_DOCKER_TESTS=1 .venv/bin/python -m pytest -q -rs
```

For behavior-preserving changes, compare the same fixed responses on the baseline and working tree using `tools/compare_pipeline.py` and `tools/compare_refinement.py`. Use separate output paths. For scoring or execution changes, also compare public Docker controls with `tools/compare_panels.py` and `tools/verify_refactor.py`. Never overwrite baseline evidence. Fixed synthetic responses cover only the replayed cases.

Report the affected modules, tests passed/skipped/failed, fingerprint changes, and any unverified behavior. Distinguish local verification from publication.
