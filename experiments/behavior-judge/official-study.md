# Official-image paired study

## Question and assignment

Does spending one of a writer's six revision calls on issue-grounded review help the selected test reject independently specified incomplete fixes? The comparison assigns one shared draft and two revisions to each PR. Both writers see the same coverage feedback and use the same checkpoint, token caps and selection rule. The reviewer shares the judge arm's model and call ledger. The post-freeze semantic grader is a separate measurement. Its votes cannot increase the fault score.

The held-out cases are SymPy #15809 (empty minimum and maximum) and #23262 (the runtime type of a singleton lambdify result). They are purposively selected, previously unused project instances with small public changes. There is one shared draft per PR per run. Familiarity from model training is unknown. Two partial fixes and a behaviorally correct alternative for the tested contract were fixed per PR before model generation. Hashes bind the public patch, independent witness, variants and design. Both arms freeze before either sees panel results. The two PRs are the units of comparison.

## What the measurements mean

- The F2P and preexisting-panel checks are prerequisites. Coverage is an independent descriptive outcome. The issue-reproduction and PR-aware papers ground the base/head experiment. ChaCo motivates feeding uncovered changes back to the writer. [BLAST](https://arxiv.org/abs/2509.01616) · [PR-aware unit test generation](https://arxiv.org/abs/2605.25285) · [ChaCo](https://arxiv.org/abs/2601.10942)
- The witness must reject each faulty variant and accept the correct control. A candidate must also accept the control. These cases measure sensitivity to our specific faults. The distinction between useful mutants and equivalent behavior informed the use of an alternative implementation. [Google Testing Blog on mutation testing](https://testing.googleblog.com/2021/04/mutation-testing.html)
- The primary outcome uses repeatable in-test assertion failures. An uncaught product error also qualifies when an independently authored witness catches the same exception type on the same product file, line and function in every replay and reports assertion failure. Candidate frames must agree with the worker's recorded traceback. Setup errors, different throw sites and mixed outcomes stay inconclusive. The earlier assertion-only classification is stored per variant for sensitivity analysis. The stricter evidence rule was developed using Requests #2931; that case is retrospective. A shared generic throw site can still be ambiguous on another project.
- The model rating sees a normalized method, base exception type, public issue and diff, and an issue-only checklist. The host validates packet, frozen-report digests and instance attribution. Panel outcomes, trajectories, owner counts, paths and revision-arm names stay with the operator. Test style can still suggest authorship. One DeepSeek rating does not establish human agreement or eliminate same-model bias. [MT-Bench judge evaluation](https://arxiv.org/abs/2306.05685) · [Anthropic on deterministic and calibrated model graders](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)
- The leakage check searches for literal evaluator markers in generator artifacts. It checks assigned stages and persisted SDK events against their independent turn counts, conversation identities and final event. Findings and evidence gaps are reported separately. A passing audit covers these recorded channels only.

## Reproduce

Use the locked dependencies with the verified extra, an amd64 Docker host, two published instance images and the pinned Verified dataset. Supply OPENCODE_API_KEY using the existing provider configuration. This study used a 32,768-token input cap, 1,800-token output cap per call and six dispatches per stage. The catalog-based reservation for the pair of PRs was USD 0.4316544 per run.

```sh
study=experiments/behavior-judge
export EVALIUM_REPLAY_TOKEN_CAPS=1 EVALIUM_MAX_INPUT_TOKENS=32768 EVALIUM_MAX_OUTPUT_TOKENS=1800
docker pull swebench/sweb.eval.x86_64.sympy_1776_sympy-15809:latest
docker pull swebench/sweb.eval.x86_64.sympy_1776_sympy-23262:latest
python "$study/run.py" --design "$study/heldout-official.json" --output runs/official-default
EVALIUM_REASONING_EFFORT=low EVALIUM_REASONING_BY_MODEL='{}' python "$study/run.py" --design "$study/heldout-official.json" --output runs/official-low
evalium leakage-audit runs/official-default
```

Use a fresh destination for each run. Results record the runtime caps and immutable image IDs. The lower-effort run is a sensitivity check introduced after observing that both default-effort review calls reached the output limit. The original observations remain part of the report. Neither PR was changed between runs.

For the retrospective Requests #2931 check, the compact evidence contains the panel inputs consumed by the scorer and the digest of the full original report. The per-variant pair in the result summary is ordered as assertion-only and witness-corroborated. These historical arms were baseline, coverage and contrast. The contrast arm provided examples of disagreements. It did not run the issue-grounded draft reviewer studied on the two new PRs.

```sh
gzip -dc results/requests-2931-replay/deepseek-p6.json.gz > /tmp/requests-panel.json
evalium rescore-panel /tmp/requests-panel.json
```

## Observed outcomes

| PR | Default coverage | Default with reviewer | Low effort coverage | Low effort with reviewer |
| --- | --- | --- | --- | --- |
| SymPy #15809 | 2/2 | 2/2 | 2/2 | 2/2 |
| SymPy #23262 | Failed on the fixed revision | Failed on the fixed revision | 1/2 | 1/2 |

The denominators count the two calibrated partial fixes for each eligible test. Every scored candidate accepted the alternative correct implementation. On #15809 both methods distinguished the empty Min and empty Max cases. On #23262 both default candidates required the exact source substring `return (1, 2)`. The fixed version prints `return (1, 2,)`, which yields the same runtime tuple. Both low-effort candidates rejected the symbolic-only fix and passed the literal-only fix.

The review call ended with `finish_reason=length` in all four case/run combinations. No gap reached the writer. The measured pipeline produced zero incremental detections. These observations cannot estimate the benefit of a successfully delivered review. Low effort is an exploratory repetition on the original two cases, not a new held-out cohort.

| Run | PRs assigned | Eligible pairs | Dispatches including shared drafts | Input / completion tokens | Uncached catalog estimate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 2 | 1 | 8 | 36,921 / 7,560 | USD 0.01007415 |
| Low effort | 2 | 2 | 8 | 36,773 / 6,406 | USD 0.00935955 |

Each full trace audit scanned 66 generator artifacts with zero literal marker hits and no inventory gaps. The first two infrastructure preflights made zero model calls. They exposed a missing pytest dependency, a published checkout with executable-bit changes only, and a native test-runner summary of the form `tests finished: 1 passed`. Both final runs used the native SymPy runner and archived the dataset base commit with its original modes. The final scorer reproduced the recorded arm outcomes from saved observations for both runs.

The result exports include frozen tests, model usage, reviewer termination, immutable image IDs, panel calibration and reference replays. In the repository root, the same inputs support an independent replay with the pinned image cached on the worker. [Default result](official-default-results.json) · [Low-effort result](official-low-results.json) · [Retrospective Requests results](../../results/requests-2931-rescore.json)

```sh
study=experiments/behavior-judge
python "$study/replay.py" "$study/official-low-results.json" "$study/sympy__sympy-23262/panel.json" \
  --design "$study/heldout-official.json" --output runs/official-low-23262-replay
```
