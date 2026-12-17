# Baseline, coverage feedback and executable review

Wave 1 compares two OpenHands writers on Django #11477 and Sphinx #8721. The issue, production patch, model, shared draft, allowed repository tools, test execution, budget and final selector are the same. The baseline writer sees base/head verdicts and failure details and can revise once. Only the guided writer receives up to three missing changed lines and two missing branch arcs from a behavioral draft's stable coverage. The selector in **both** arms measures coverage. It requires a behavioral flip and prefers a revision with comparable, nondecreasing observed coverage, including an exact tie in this protocol. A submitted candidate still needs independent reference and preexisting-test checks. An empty target list can mean that both writers receive identical feedback.

Run the pilot from this checkout on the official worker. Use the existing provider credentials and shared cache. Each model has a maximum of six dispatches for the direct shared draft and six for each revision fork. The per-call token settings below are also required to reproduce the pilot budget.

```sh
export EVALIUM_REPLAY_TOKEN_CAPS=1 EVALIUM_MAX_INPUT_TOKENS=32768 EVALIUM_MAX_OUTPUT_TOKENS=1800
uv run evalium experiment experiments/coverage-pilot/wave1.toml
uv run evalium --cache /srv/evalium/cache --output runs/wave1-matched experiment experiments/coverage-pilot/wave1.toml --execute --secrets-file ~/.config/evalium/providers.env
```

Report F2P/P2P, test-body changed line and branch coverage, actual targets shown and reached, dispatches, elapsed time and estimated cost on every assigned PR. With no eligible branches, report a zero denominator. Inspect `models/deepseek/<instance>/pair.json`, per-arm `protocol.json` and `report.json`. Developer comparisons occur after freeze. Keep any already running legacy pilot under its original protocol and output directory.

## Experimental reviewer

The separate [development manifest](probe-dev.toml) enables `judge = true` and `refinement_protocol = "probe"` on a previously inspected PR. The existing text reviewer is available with `judge = true` and `refinement_protocol = "matched"`. Both use the same shared-draft policy, tie rule and total dispatch allowance as wave 1. The text and executable conditions can use the same PRs in a later preregistered comparison. Legacy manifests keep their original behavior.

For a behavioral draft, the harness offers up to eight candidate partial fixes derived solely from changed Python source. Current edits omit a single changed mapping entry or restore an individual changed block to its base form. One reviewer request chooses an edit and supplies an issue-grounded hypothesis and a runnable unittest. A suggestion reaches the writer only when the probe shows a behavioral base/head flip twice, a preexisting test passes on the variant, the shared draft passes twice on it, and the probe fails by a repeatable assertion in its body twice. Lack of an applicable edit, reviewer abstention, and failed checks are distinct outcomes. Docker work consumes time even when no additional model call is needed.

The judge arm records the experiment in `behavior-review.json`. After common candidate selection, `report.json:review_conversion` records which screened tests killed the feedback variant and whether the selected one did. Count attempted PRs, applicable edits, confirmed proposals, tests written and selected, held-out kills, and extra worker time separately. Matching the executable probe supplies evidence for a suggested assertion, but semantic relevance still needs independent review.

Held-out panel replays flag a variant that matches the path and complete changed-file bytes of an edit offered during generation. Both arms lose that variant as an independent observation. Independently design the evaluation panel before generating tests and inspect semantic overlap too. Different edits can express the same fault despite different bytes.

## Evidence and research basis

The [local replay on SymPy #24661](probe-smoke-24661.json) used its public patch, an archived model-written draft and revision, and a **handwritten** equality probe. Deleting the equality entry still let the draft pass twice. The probe failed twice on base, passed twice on head and rejected the partial fix twice. The archived revision also rejected it. This exercises the execution and attribution path. The frequency with which a live reviewer finds such a gap remains unmeasured. Reproduce with [replay_probe.py](replay_probe.py), the indicated base commit exported using `git archive --format=tar.gz`, the pinned Verified cache, the archived case directory, and the local development image.

ChaCo motivates using coverage of PR-modified code as writer feedback. Just et al. motivate measuring fault detection separately after accounting for coverage. Here the feedback variants are synthetic opportunities to challenge an assertion. The primary comparison uses independently held-out behavioral faults and reports correct-control acceptance. [Change And Cover](https://arxiv.org/abs/2601.10942) · [Are Mutants a Valid Substitute for Real Faults?](https://www.cs.ubc.ca/~rtholmes/papers/fse_2014_just.pdf)

### Django writer development run

Use `django-roomy.toml` for a fresh delivery check on Django #11477. It gives the writer 16,384 output tokens per call, including reasoning, and a 300-second request timeout. The input allowance is 98,304 tokens. The shared draft, baseline and coverage-guided revision each have twelve dispatches. All three stages share the model's $2 experiment budget. The verified runner recalculates its conservative reservation from the catalog before starting generation. Choose a fresh output directory. This case was used during development and is ineligible for a new-PR performance claim.

```sh
uv run evalium experiment experiments/coverage-pilot/django-roomy.toml
```

The command above validates and prints the manifest. On the prepared worker, put `--cache` and `--output` before `experiment` and add `--execute` after the manifest to run it.
