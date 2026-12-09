# Evalium-F2P

An OpenHands harness for generating regression tests for pull requests in SWE-bench Verified. A generated test qualifies as a fail-to-pass (F2P) candidate when it reproducibly fails on the base revision, passes on the production fix, and preserves previously passing tests. A separate experiment asks whether it can also reject an incomplete fix while accepting a different correct implementation.

## How it works

1. Give the writer the public issue, production diff, and access to selected repository files. Keep the developer's PR tests hidden during generation.
2. Run the submitted test on both revisions in Docker. Fork a shared draft to compare ordinary refinement with changed-line and branch coverage feedback. An optional reviewer can identify a missing behavior before the writer's final revision.
3. Freeze the selected tests. Replay them against both revisions, compare with the developer tests, and evaluate them against independently calibrated partial fixes.

## Results included here

| Question | Observation | Evidence |
| --- | --- | --- |
| Does the official worker reproduce a known failure? | On Requests #2931 the control failed three times with `UnicodeDecodeError` before the fix and passed three times after it. The pre-existing panel passed. | [Official image control](results/official-requests-2931-control.json) |
| Can coverage feedback improve a generated test? | In a development-image run on Requests #2931, both tests reproduced the bug. The baseline reached 2 of 3 executable changed lines and the guided test reached all 3. | [Paired run](results/requests-2931-coverage.json) |
| Which lines do developer and generated tests cover? | The comparison records shared lines and lines unique to each test source for three Requests PRs. | [Per-instance comparison](results/developer-comparison.json) |
| Does adding a reviewer catch more incomplete fixes? | No gain on preselected faults in the eligible new-PR pairs. On SymPy #22914 the reviewed test caught a three-argument fault selected after inspecting the tests. The study reports this separately. | [Protocol, frozen tests and results](experiments/behavior-judge/README.md) |

The [official-image study](experiments/behavior-judge/official-study.md) records a further paired comparison on two SymPy PRs and a witness-corroborated rescore of Requests #2931.

These are selected case studies. A benchmark-wide F2P success rate and a full multi-model comparison remain unmeasured.

## Quick start

Use Python 3.12, uv and Docker. The following commands install the locked dependencies and inspect the experiment configuration without calling a model.

```sh
uv sync --locked --extra verified --extra test
uv run evalium experiment experiments/verified.toml
```

[Django/SymPy writer calibration](experiments/writer-calibration/README.md) · [Verified study policies and worker runbook](docs/verified-study.md) · [Reproduce a run](docs/reproduce.md) · [Provider configuration template](.env.example) · [Official multi-model manifest](experiments/opencode-go.toml)

The [calibrated reviewer study](experiments/reviewer-calibration/README.md) gives the reviewer and coverage-guided writer the same dispatch allowance. Its [scoring definitions](experiments/reviewer-calibration/measurement.md) cover attributable failures, correct controls, missing evidence and paired differences.

The [matched pilot and executable-review protocol](experiments/coverage-pilot/README.md) explain the baseline, run the two-arm development cohort, and exercise the independent reviewer with a measured partial fix.
