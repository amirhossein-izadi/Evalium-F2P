# Context, repair, and historical bug mechanisms

Two exploratory Verified instances test overlapping permutation cycles (#12481) and signed Diophantine solutions under reordered symbols (#18189). Selection used their public issues and production diffs. Each panel preregisters two incomplete implementations and one equivalent control on the reference head. The evaluator qualifies them by independent witness, native compatibility checks and repeated runs. An unqualified variant remains unknown. Both cases come from SymPy, and neither establishes cross-repository transfer.

All five arms fork the same model-written draft with identical model settings and a six-dispatch revision allowance. The separate shared draft has six dispatches. A reviewer call consumes one of the six revision dispatches. Actual usage may differ. Compare these arms within a PR:

| Left | Right | Intervention added on the right |
|---|---|---|
| baseline | guided | Missing changed lines and branches |
| guided | repair | Diagnosis and automatic retrieval of cited pre-PR test usage at revision |
| repair | review | One issue-grounded contract reviewer |
| review | judge | Historical bug hypotheses supplied to that same reviewer |
| guided | judge | Full treatment compared with coverage guidance |

The ordinary repository tools remain available in each arm. Automatic context searches up to three phrases extracted from the submitted source and observed import failure and returns at most two excerpts. It prioritizes base tests for changed modules. Syntax and infrastructure failures take different repair paths. The OpenHands writer revises the candidate, which goes through ordinary screening, common selection and independent scoring. A draft that already passes on both versions needs a stronger reproducer. Missing evidence and repeated lookup failure are observable in the recorded revision prompt.

The historical catalog contains three abstract mechanisms drawn from public reports: retained mutable state ([SymPy #20154](https://github.com/sympy/sympy/issues/20154)), a flag omitted on a related execution path ([SymPy #24661](https://github.com/sympy/sympy/issues/24661)), and order reversal ([SymPy #23824](https://github.com/sympy/sympy/issues/23824)). Matching requires both issue and diff signals, excludes the source instance and returns at most two challenges. These are retrospective examples; they may postdate the target. The model can abstain. A match by itself earns no detection credit. Grounding in base usage, repair of near-miss tests and retrieval of defect mechanisms are motivated by [ChaCo](https://arxiv.org/abs/2601.10942), [YATE](https://arxiv.org/abs/2507.18316) and [Knowledge-Guided Synthetic Bug Feedback](https://arxiv.org/abs/2607.11573).

## Run on the official worker

From this checkout on the worker, use the existing locked Python environment and provider settings. Set RUN to a fresh private output directory. Check earlier runs of these IDs before labeling the cohort fresh. Preserve interrupted jobs with their original identifiers.

```bash
set -eu
export PYTHONPATH="$PWD/src" EVALIUM_REPLAY_TOKEN_CAPS=1 EVALIUM_MAX_INPUT_TOKENS=32768 EVALIUM_MAX_OUTPUT_TOKENS=1800
export OPENHANDS_SUPPRESS_BANNER=1 LITELLM_LOCAL_MODEL_COST_MAP=True
: "${RUN:?Set RUN to a fresh private output path}"
py=/srv/evalium/workspace/.venv/bin/python
plan=experiments/historical-review/verified.toml
"$py" -m evalium.cli --cache /srv/evalium/cache --output "$RUN" experiment "$plan" --execute --secrets-file "$HOME/.config/evalium/providers.env"
for pair in baseline:guided guided:repair repair:review review:judge guided:judge; do
  "$py" experiments/reviewer-calibration/compare.py "$RUN" --plan "$plan" \
    --arms "${pair%:*}" "${pair#*:}" > "$RUN/comparison-${pair%:*}-${pair#*:}.json"
done
```

Return the code revision, cohort/model settings, all assigned PRs including failures, calibration status, per-arm F2P and correct-control outcomes, partial detections, patch coverage and per-stage usage. For repair, compare the draft diagnosis, retrieved snippet, selected source and failure before/after. Report how many drafts actually needed mechanical repair. For historical hints compare the two reviewer records, the selected assertions and independent panel outcomes. When neither historical pattern fires or a reviewer abstains, keep that PR in the denominator. Record the leakage-audit status. Keep credentials outside returned artifacts.
