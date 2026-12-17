# A fixed-budget behavioral reviewer for SWE-bench Verified

The writer first submits one draft from the public issue and production patch. OpenHands forks that conversation. The guided writer receives uncovered changed lines and branches. The judge fork also spends one of its revision requests on a separate, single-tool review of the issue, patch and draft. The reviewer identifies one concrete missing assertion grounded in a line of the issue, or abstains. It has no access to the reference tests, held-out variants or the writer's identity. The writer can check, correct or discard the suggestion. Both forks use the same candidate selection policy and deterministic replay.

## Reproduce

The following commands assume the locked environment, a configured OpenCode Go provider for generation, the pinned Verified dataset and cached official images. The experiment registers two fresh PRs and the hashes of their panels. Each has two deliberately incomplete implementations and one alternative valid implementation. The panel files and developer tests are outside the writer's tools.

```sh
export EVALIUM_REPLAY_TOKEN_CAPS=1 EVALIUM_MAX_INPUT_TOKENS=32768 EVALIUM_MAX_OUTPUT_TOKENS=1800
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

The first attempt on #24661 stopped when the SDK generated an error observation for a second terminal tool call. The archived draft was already screened and no revision had been billed. The [recovery](recover_draft.py) consumes that original response once and verifies the candidate digest. The study keeps the [first-attempt analysis](results/first-attempt.json) alongside the recovered run. A separate [sensitivity replay](rescreen.py) measures whether support for parameterized unittest subtests changes selection among the exact returned candidates. It spends zero model calls.

## Completed two-PR comparison

The recovered freeze was replayed and scored with the shared-origin-witness rule for human and generated tests alike ([paired](results/paired.json), [#15345](results/sympy__sympy-15345.json), [#24661](results/sympy__sympy-24661.json)). Both panels are complete and fully observed; the executed sandbox was network-off, read-only, 256 MiB RAM, 1 CPU and a 60-second timeout per run, and protocol revision 7 with a 32,768-token input cap and 1,800-token output cap applied to every model call.

| PR | Human test | Baseline | Coverage-guided | Judge | Accepted control |
|---|---|---|---|---|---|
| SymPy #15345 (`Max`/`Min` printing) | `test_Function` 2/2 | 2/2 | 2/2 | 2/2 | `delegate` accepted by all |
| SymPy #24661 (`parse_expr(..., evaluate=False)`) | `test_issue_24288` 2/2 | 1/2 | 1/2 | 1/2 | `membership` accepted by all |

On #24661 every generated test rejected `equality_only` and accepted (missed) `order_only`; the human test rejected both. The paired judge-minus-guided difference is therefore a tie on both PRs (equal weight per PR: bounds [0, 0]), so **no judge advantage was observed on these two PRs**. Costs are catalogue estimates, not invoices. Stage dispatches (shared draft counted once per PR; the judge stage includes its one reviewer call) were: #15345 draft 1, baseline 3, guided 2, judge 5 — undiscounted estimates $0.0016/$0.0053/$0.0029/$0.0068; #24661 draft 1, baseline 1, guided 2, judge 4 — $0.0014/$0.0016/$0.0044/$0.0054. The study total was $0.0294 undiscounted ($0.0166 after the cache discount), and usage was complete for every stage.

The three analyses must not be merged. *First attempt:* #15345 already tied at 2/2, while #24661 was `uncertain` after the double-submit error, with macro bounds [-0.5, 0.5]. *Recovery:* the recorded draft response was reused once, its digest matched the archived draft, and it added zero paid draft dispatches; only the revisions were newly billed. *subTest sensitivity:* re-screening the exact returned candidates with subTest-aware scoring selected revised candidates for both compared arms ([sensitivity](results/subtest-sensitivity.json)), after which guided and judge each rejected 2/2 while baseline stayed at 1/2. That panel contains no human score, and the reviewer abstained on #24661, so the change is a worker/selection effect in both arms, not evidence for the reviewer. On #15345 the reviewer did identify the missing exact-output assertion, but the final judge test asserts the canonical `'Max[2, x]'` rather than the suggested `'Max[x, 2]'` — and coverage-guided reached the same assertions without a reviewer.

The qualified leakage audit scanned 132 generator-visible files against 19 evaluator-only tokens, found no evidence gaps, and still reports `findings` (10 hits), which is why the machine stage is `complete_with_gaps`. Manual inspection shows both hit classes are false positives: eight `delegate` hits are the substring of "delegated" in the SDK system prompt (`event-00000`), and two `test_Function` hits are the pre-PR test file the writer legitimately read from the base tree. The status is deliberately not relabelled `clean`. Two deliberately selected PRs from one repository cannot establish an advantage across SWE-bench Verified; a larger preregistered cohort would be needed for that claim.

## Related work and what this study measures

Three comparisons answer different questions. The **baseline** is the OpenHands writer with the issue, production diff and executable base/head feedback. The **coverage-guided** arm adds missing changed lines and branch arcs. This is the comparator for the **judge** arm, which spends part of the same revision allowance on a reviewer. A shared draft controls for initial test quality. For new experiments, the [matched protocol](../coverage-pilot/README.md) also fixes the coverage-based candidate selector across baseline and guided. Equal allowances can produce different actual costs.

BLAST motivates the base/head check and ChaCo motivates directing the writer to untested changes. A test can pass both checks while accepting a plausible wrong implementation. SWEPatchTest and TestPrism evaluate against families of candidate fixes, and CoHarden studies iterative test hardening. Our narrower question is whether spending one existing writer call on review improves discrimination after holding the draft, model and allowance fixed. The primary outcomes are paired partial-fix detections and acceptance of valid controls. Each PR also gets a strict endpoint requiring *every* partial to be rejected and *every* control to be accepted. [BLAST](https://arxiv.org/abs/2509.01616) · [ChaCo](https://arxiv.org/abs/2601.10942) · [SWEPatchTest](https://arxiv.org/abs/2610.18004) · [TestPrism](https://testprism.github.io/) · [CoHarden](https://www.microsoft.com/en-us/research/publication/beyond-fail-to-pass-iterative-hardening-of-co-generated-bug-reproduction-tests-and-fixes/)

STCG asks the complementary question of whether a reasonable fix could fail a test because its oracle expects something the issue leaves open. Its Verified denominator is **500 tasks**, of which 117 were flagged. Its public, per-task votes concern the **original human test patches**. We retrieved those votes at a pinned revision and inspected our generated assertions separately on the paper's 1–4 scale. These retrospective ratings come from one assistant inspection of the frozen tests against the issue. Independent model agreement and blinding were unavailable for those ratings. [STCG](https://arxiv.org/abs/2611.31839) · [Published votes](https://github.com/ObviAvi/Spec-Test-Coverage-Gap/blob/2d6a299cc24271e725b0bcc125254759b8c02974/results/judge_v1/judgments_verified.jsonl)

### Two frozen PRs seen through both evaluations

| Qualified recovery | Baseline | Coverage-guided | Judge |
|---|---:|---:|---:|
| Behavioral F2P plus preexisting checks | 2/2 PRs | 2/2 PRs | 2/2 PRs |
| Rejects every registered partial and accepts every control | 1/2 PRs | 1/2 PRs | 1/2 PRs |
| Issue-only review finds an overspecified assertion (rating ≥3) | 1/2 PRs | 1/2 PRs | 1/2 PRs |

* **SymPy #15345.** All three generated tests assert exactly `Max[2, x]`. A literal equality check against the reporter's `Max[x,2]` returns false. Both spellings use the requested bracket syntax. This illustrates an assertion-level counterexample. Whether a full alternative implementation should preserve the printer's canonical order is a separate compatibility question. We assign rating 3 for that exact string. All three tests also require `Min`. STCG's original human-test votes of 2 and 4 give an uncertain final 2. One judge considered `Min` a natural extension and the other judged it a separate unrequested path. The existing panel explicitly treats `max_only` as incomplete. Under a sensitivity analysis that excludes that disputed partial, both guided and judge detect **2/3** remaining partials across both PRs (registered result **3/4**). The paired difference stays zero.
* **SymPy #24661.** All generated tests check the type and arguments of the unevaluated less-than expression. Baseline also pins its displayed string, while guided and judge require it to differ from eager `True`. The issue supplies the type, operands and displayed result. We assign rating 2 to each. STCG's two human-test votes were both 2. The generated tests still miss the implementation that fixes ordering and leaves equality broken. The original test detects it.
* The six arm observations come from **two PRs and four distinct source hashes**. The local F2P row uses the recovered freeze. The [first-attempt report](results/first-attempt.json) retains the interrupted PR. The [audit JSON](results/spec-audit/audit.json) binds reviews and outcomes to issue, source, report and exported patch digests.

### Replay with the SWT-Bench evaluator

SWT-Bench reports success from newly introduced suite transitions and incremental changed-line coverage from execution counts on both revisions. Its grader uses six runs per prediction (existing suite, suite with human tests, suite with generated tests, each pre/post). Our archived reports have repeated candidate outcomes, selected compatibility checks and changed-line hit sets. Those support the local figures above. The official replay is complete: all six arm–instance cases are `resolved` with `added_f2p=1` ([recorded fields and deviations](results/spec-audit/swt-replay.json)). Both PRs belong to the pinned Verified filter's evaluation set. Our writer saw the production patch, so comparisons to an issue-only generator must label that input advantage. [SWT-Bench paper](https://arxiv.org/abs/2406.12952) · [Pinned grader](https://github.com/logic-star-ai/SWT-Bench/blob/be12d4c8e7a5315a6bd60b0cad72736e96a4af3e/src/grading.py) · [Verified exclusion list](https://github.com/logic-star-ai/SWT-Bench/blob/be12d4c8e7a5315a6bd60b0cad72736e96a4af3e/dataset/filter_cases_verified.txt)

The committed prediction files can be used directly on the worker. Each patch appends a single native SymPy test function to an existing base test module, wrapping its frozen unittest class so SymPy discovers the same assertion body. From an installed SWT-Bench checkout at commit `be12d4c8e7a5315a6bd60b0cad72736e96a4af3e`, with `EVALIUM_REPO` set to the absolute path of this repository:

```sh
for arm in baseline guided judge; do
  python -m src.main --dataset_name princeton-nlp/SWE-bench_Verified --filter_swt \
    --predictions_path "$EVALIUM_REPO/experiments/reviewer-calibration/results/spec-audit/$arm.jsonl" \
    --instance_ids sympy__sympy-15345 sympy__sympy-24661 \
    --run_id "evalium-frozen-v1-$arm" --compute_coverage true --max_workers 1 || exit 1
done
```

Retain the six per-instance reports and raw logs. Check that the added selector ran on each revision and that coverage counts were emitted before recording an upstream score. The procedure needs Docker and the upstream dataset/build dependencies. It uses zero model calls.

Replay outcome (official SWT-Bench grader, pinned commit above): every case's added `test_evalium_frozen_regression` shows FAIL in the pre-PR log and OK in the post-PR log; `resolved=true`, `added_f2p=1`, and `coverage_delta_pred` is 0.667 on #15345 and 0.55 on #24661 — identical across arms, as expected for these frozen tests. The host could not reach Docker Hub or `repo.anaconda.com` (HTTP 403), so the base image was built from the harness Dockerfile with registry/conda mirrors; the recorded fields and every deviation are in [swt-replay.json](results/spec-audit/swt-replay.json). SWT-Bench `resolved` measures reference F2P success only; partial-fix discrimination remains the panel result above. Rebuild the audit and predictions from the qualified archive from this project's root:

```sh
uv run python experiments/reviewer-calibration/audit_frozen.py /data/qualified/frozen \
  --cache /data/evalium-cache --output /tmp/evalium-spec-audit
diff -ru experiments/reviewer-calibration/results/spec-audit /tmp/evalium-spec-audit
```

A broader evaluation can apply existing ADAPT predictions to a shared PR intersection after confirming provenance, then calibrate automatically generated partial fixes with independent witnesses. An advisory CI deployment would additionally measure whether maintainers accept suggested tests, with its own PR denominator. The current study measures frozen-candidate behavior and contains no deployment or acceptance-rate evidence. [ADAPT](https://arxiv.org/abs/2611.16114)
