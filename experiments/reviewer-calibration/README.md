# A fixed-budget behavioral reviewer for SWE-bench Verified

The writer first submits one draft from the public issue and production patch. OpenHands forks that conversation. The guided writer receives uncovered changed lines and branches. The judge fork also spends one of its revision requests on a separate, single-tool review of the issue, patch and draft. The reviewer identifies one concrete missing assertion grounded in a line of the issue, or abstains. It has no access to the reference tests, held-out variants or the writer's identity. The writer can check, correct or discard the suggestion. Both forks use the same candidate selection policy and deterministic replay.

## Reproduce

The following commands assume the locked environment, a configured OpenCode Go provider for generation, the pinned Verified dataset and cached official images. The experiment registers two fresh PRs and the hashes of their panels. Each has two deliberately incomplete implementations and one alternative valid implementation. The panel files and developer tests are outside the writer's tools.

```sh
export EVALIUM_MAX_INPUT_TOKENS=32768 EVALIUM_MAX_OUTPUT_TOKENS=1800
uv run python experiments/reviewer-calibration/calibrate.py --cache /data/cache --output /data/calibration
uv run python experiments/reviewer-calibration/retention.py --cache /data/cache --calibration /data/calibration
uv run evalium --cache /data/cache --output /data/study experiment experiments/reviewer-calibration/verified.toml --execute
uv run python experiments/reviewer-calibration/compare.py /data/study
```

To replay already frozen candidates with a newer evaluator, use a fresh sibling destination. Both scoring commands below work without a provider key.

```sh
uv run python experiments/reviewer-calibration/replay.py /data/study --cache /data/cache --output /data/replay
uv run python experiments/reviewer-calibration/compare.py /data/replay
```

In the calibration case alone, the experiment supplies a deliberately incomplete draft for each missing operation and a complete draft as a negative control. On the fresh PRs, the model writes the shared draft. Each revision has up to six dispatches, including review, with a separate six-dispatch allowance for the shared draft. The DeepSeek reviewer requests disabled thinking for the single structured tool call under the 1,800-token response limit. The writer uses its original reasoning setting. Rates in the artifacts are estimates before cache discounts.

## Development and scoring controls

On SymPy #15809, the calibrated reviewer identified both missing expectations and abstained on the complete draft. Both selected judge tests rejected the newly targeted wrong result three times, and retained detection for the original requirement. The coverage-guided writer achieved the same two conversions. All six selected tests caught both independent value substitutions in the retention replay. [Development evidence](results/calibration.json)

A fresh official-image replay of Requests #2931 qualifies the original developer test under the same base/head, preexisting-test and correct-control gates as generated tests. The developer test and baseline each rejected one of two partial fixes. The coverage-guided and contrast tests each rejected both. These are historical frozen generations from a separate experiment. [Shared scoring evidence](results/requests-2931.json)

See the [measurement protocol and papers](measurement.md) for outcome definitions and interpretation.

## Evidence at the handoff

On both fresh PRs, baseline, guided and judge produced a behavioral F2P candidate that also preserved the preexisting regression checks. In #15345 both compared arms covered 1/1 changed executable line across the process and 0/1 during the test body. In #24661 the counts were 8/9 and 6/9, respectively. Both human selectors passed the same reference and compatibility checks. [Coverage overlap](results/coverage.json)

The first attempt on #24661 stopped when the SDK generated an error observation for a second terminal tool call. The archived draft was already screened and no revision had been billed. The [recovery](recover_draft.py) consumes that original response once and verifies the candidate digest. The study keeps the [first-attempt analysis](results/first-attempt.json) alongside the recovered run. A separate [sensitivity replay](rescreen.py) measures whether support for parameterized unittest subtests changes selection among the exact returned candidates. It spends zero model calls. At this checkpoint, the complete two-PR discrimination comparison is pending.
