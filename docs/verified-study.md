# Running and interpreting the Verified study

The experiment asks whether issue-grounded review helps a generated regression test reject an incomplete fix while continuing to accept a correct alternative. Compare `guided` with `judge` for the complete intervention and `review` with `judge` for the contribution of historical defect examples. All five arms fork one submitted draft per PR/model and share the same per-arm dispatch ceiling. The reviewer consumes one of its arm's calls.

## Capability audit

| Design question | Implemented behavior | Remaining scope |
|---|---|---|
| What does generation see? | Public issue and production diff, an allowlisted reader, base-test search and fixed Python test submission. The developer-test columns are read by the post-freeze evaluator. The leakage audit reports missing evidence. | Issues can contain public reproductions. Review flagged cases when interpreting results. |
| How is a behavioral F2P established? | Same submitted bytes on independently provisioned base and head observations. Two screens per side and three independent final replays per side. Classification uses test identity, location, exception and production frames. A selected, pre-existing compatibility check must stay green. | A stable behavioral flip still needs semantic review for relevance. A missing public API on base can deserve case review. The compatibility gate covers selected tests. |
| Are generated tests integrated with repository conventions? | The historical writer gets one cited base-test call, when found, before the shared first submission. The retrieval record and its digest identify the context inherited by each arm. Retrieved examples can expose related imports and statically identified fixtures. The submission boundary accepts one unittest test method. | Native fixture injection, automatic multi-file pytest patching and transitive plugin fixture resolution are outside this protocol. |
| Which coverage is fed back? | Executable changed lines and outgoing branches, using the candidate test body when available. Revision 8 ranks draft gaps missed by the selected old test first when the old observation has the same scope and denominator. All arms have the same targets for scoring. The blind baseline receives no target list in its prompt. | An old test is a sample of the repository suite. Command-only test runners may expose no comparable coverage. In that case targets use the draft only. |
| How strong is the oracle? | Repeated F2P, assertion neutralization where supported, blinded semantic review packets, equivalent controls and preregistered partial fixes. The panel is checked by an independent witness and compatibility tests. | Fault detection measures performance on the registered, qualified panel. Dynamic readability/maintainability and developer acceptance remain separate research questions. |
| How do human tests compare? | Both origins use shared scoring rules. The review packet also has a source-level sidecar with the same recognized assertion forms and excerpt line references for either origin. Compare changed-line/branch overlap and detector outcomes for the same PR. The behavioral overlap file assigns each registered fault to both, generated only, developer only, neither or unknown. | Human detection here means the union of the reference-qualified developer selectors in the benchmark. It does not estimate all behaviors covered by every test in the repository. |
| How are PRs selected? | Fixed manifests remain runnable. For new work, the sampler allocates a quota per repository, records the seed and exclusions, and only reads ID and repository columns of the pinned dataset. | Freshness depends on the prior-assignment inventory. A repo-balanced cohort answers a different question from a sample proportional to the benchmark. |
| What does a run cost? | Pinned images, cache, resume, per-stage dispatch and usage ledgers, cost reservation, operation journal and failure records. | Provider cost is estimated. Use actual pilot telemetry to plan a larger run. A final benchmark, report and demonstration require measured results. |

A text match on an error message, a high assertion count, or 100% patch coverage is insufficient to infer that a test rejects an incomplete fix. Existing evidence includes a reference F2P success that missed the equality case in [SymPy #24661](../experiments/reviewer-calibration/README.md).

Failure stability uses a fingerprint of the full normalized exception message.
The traceback excerpt is retained for display. Frozen observations without the
fingerprint keep their historical interpretation. For a new score, replay the
frozen test on both revisions with the current worker. New experiments and
cohorts record their evidence schema and use a fresh output directory when the
schema changes.

The harness uses the test command from the pinned SWE-bench recipe. Native
function runners use the shared selector resolver and outcome collector. The
compatibility registry describes the module entry point, test layout, and flags
for runners that expose file callbacks. Frozen records keep their original
selector labels, including bare function names. Exact file and function
identity is resolved inside the testbed before attributing failures.

## Worker runbook

Run in Bash in an isolated checkout of the assigned commit on the existing Linux Docker worker. Keep the existing provider file private. The following commands use the configured OpenCode Go DeepSeek model and the approved pilot settings. Run a single two-PR generation cohort under the manifest's estimated USD 2 ceiling. Starting another cohort needs its own budget decision.

```bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD/src" OPENHANDS_SUPPRESS_BANNER=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export EVALIUM_REPLAY_TOKEN_CAPS=1 EVALIUM_MAX_INPUT_TOKENS=32768 EVALIUM_MAX_OUTPUT_TOKENS=1800
py=/srv/evalium/workspace/.venv/bin/python
cache=/srv/evalium/cache
job=$(mktemp -d "/srv/evalium/verified-study-XXXXXXXX")
run="$job/run"
git rev-parse HEAD > "$job/commit.txt"
plan="$PWD/experiments/historical-review/verified.toml"
```

**Choose the cohort before generation.** The supplied historical-review manifest already contains two SymPy PRs and registered panels. Use it for a matched reproduction and label previous exposure after checking the worker ledger. For a fresh cross-repository experiment, create a new selection and plan as follows.

```bash
# Read all earlier assignments, including failed instances. Add prior external study
# manifests and explicit --exclude-id entries for any earlier unmanifested pilots.
mapfile -d '' priors < <(find /srv/evalium -type f -name cohort.json -print0)
"$py" -m evalium.cli --cache "$cache" --output "$job/selection.json" sample \
  --seed verified-policy-v8-wave1 --quota django/django=1 --quota sympy/sympy=1 \
  --prior experiments/*.toml experiments/*/*.toml "${priors[@]}"
```

Inspect the selected IDs and the eligible population counts in `selection.json`. Keep those IDs even if an environment or calibration fails. Prepare one panel per selected PR using only its public issue, production patch and base examples. Follow the [registered panel format](../experiments/historical-review/sympy__sympy-12481/panel.json): two independently justified partial fixes, one equivalent control, a behavioral witness, base commit and patch digests. Save each panel and its companion files at `$job/panels/<instance>/`. Keep these files outside the writer's visible workspace. If a defensible panel cannot be authored for a selected case, report that limitation separately. A panel-less run can measure F2P and coverage but cannot answer the partial-fix question for that PR.

For the fresh two-panel run, create the plan once the panels are registered:

```bash
"$py" - "$job" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
ids = json.loads((root / "selection.json").read_text())["instances"]
panels = [f"panels/{i}/panel.json" for i in ids]
for i, name in zip(ids, panels, strict=True):
    panel = json.loads((root / name).read_bytes())
    if panel["instance"] != i:
        raise ValueError(f"Incorrect panel for {i}")
with (root / "fresh.toml").open("x") as stream:
    stream.write("version = 1\ninstances = " + json.dumps(ids) + "\npanels = " + json.dumps(panels))
    stream.write('\nrefinement_protocol = "historical"\njudge = true\ncontrast = "off"\n')
    stream.write('compare_originals = true\nimage_source = "published"\nimage_policy = "missing"\n')
    stream.write('[[models]]\nlabel = "deepseek"\nmodel = "opencode-go/deepseek-v4.1-flash"\nbudget_usd = 2.0\n')
PY
plan="$job/fresh.toml"
```

Validate and execute the chosen plan once. An incomplete machine stage can still contain valuable measured pairs. Preserve its exit status, output directory and any qualification failures. Use the original plan and `--resume` for an interrupted run after diagnosing the issue.

```bash
"$py" -m evalium.cli experiment "$plan" > "$job/validated-plan.json"
rc=0
"$py" -m evalium.cli --cache "$cache" --output "$run" experiment "$plan" --execute \
  --secrets-file "$HOME/.config/evalium/providers.env" || rc=$?
echo "$rc" > "$job/exit-code.txt"
if test -f "$run/frozen/freeze.json"; then
  for pair in baseline:guided guided:repair repair:review review:judge guided:judge; do
    "$py" experiments/reviewer-calibration/compare.py "$run" --plan "$plan" \
      --arms "${pair%:*}" "${pair#*:}" > "$job/comparison-${pair%:*}-${pair#*:}.json"
  done
fi
```

Return the commit, review/assertion-profiles.json (descriptive, including unsupported excerpts), assignment manifest or selection and seed, image IDs, per-PR status, F2P and changed-body lines/branches, detected faults and accepted controls, overlap with human selectors, unknown counts, model calls/tokens/cost and leakage-audit status. For a claimed judge-only win, include the baseline and guided assertions, reviewer suggestion, selected revised assertion, and corresponding independent partial/control observations. Report any review still awaiting a ballot. Raw trajectories and provider configuration stay on the worker.
