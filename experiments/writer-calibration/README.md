# Writer delivery and shared repair calibration

This registration covers three development assignments on two previously seen PRs. The primary Django endpoint is delivery of a screened first submission. The primary SymPy endpoints are eligibility of the common anchor and activation of the executable reviewer. Keep failed submissions, missing observations and reviewer abstentions in the assignment denominator.

| Manifest | PR | DeepSeek writer thinking request | Output allowance per call | Estimated spending ceiling |
|---|---|---|---:|---:|
| django-off.toml | Django #11477 | disabled | 1,800 | USD 0.55 |
| django-wide.toml | Django #11477 | provider default | 4,096 | USD 0.65 |
| sympy.toml | SymPy #24661 | disabled | 1,800 | USD 0.80 |

Use the same OpenCode Go DeepSeek V4.1 Flash writer, 32,768 input allowance and published cached instance images. Each condition runs once. The three independent reservations sum to at most USD 2.00 for this assignment; the worker checks current catalog rates before generation. Its reservations use the most expensive published input bucket, output allowance, published multipliers and possible dispatch count. Provider billing and realized usage estimates are separate quantities. A later plan can set either token allowance to `"catalog"` and let the price reservation use the provider maximum; unknown prices or an unaffordable reservation stop that run. The two numeric output allowances here define the two transport treatments. The manifests override inherited model caps and reasoning settings.

**Django.** Both conditions use six dispatches for the common draft and up to six each for baseline and guided revision. Compare delivery on matching base commit, production patch and image ID. Separate a model returning the tool name from a valid submission producing a screened file. Record requested thinking, reported reasoning tokens and finish reason; missing provider telemetry stays unknown. A single observation per configuration cannot isolate the effect of thinking from the effect of a larger allowance. The earlier default/1800 run is a historical reference.

**SymPy.** The first submission has up to five dispatches. If it produces an ineligible draft, the same writer gets one shared repair dispatch using the public task and observed screening feedback. If there is no submitted draft, record the failed assignment. If the first draft is already eligible, skip repair. Each arm forks the same screened anchor after this decision. A still-ineligible anchor remains in the run, and the reviewer records its reason for skipping. The baseline, guided and judge arms each get up to six additional dispatches. One reviewer dispatch, when used, consumes the judge arm's allowance. Evaluate the frozen candidates on the previously registered development panel. Report confirmed feedback on a training rival separately from rejection of a qualified independent variant; overlapping or unqualified cases remain unmeasured. An unchanged false-positive rate cannot be inferred from a single correct control.

**Decision after the run.** On Django, report which configuration delivered a screened draft, how much it cost, and whether the resulting test was F2P. When both deliver, compare cost and outcomes; when neither delivers, inspect the finish reasons before authorizing another study. On SymPy, distinguish initial eligibility, repair success, reviewer dispatch, confirmed gap, final assertion and independent control/partial outcomes. A repaired draft or a successful judge-arm F2P alone cannot establish reviewer benefit. Use these cases for calibration only.

## Worker instructions

Use Bash in a clean, detached checkout of the assigned commit. Retain existing jobs. The official Python environments and cached images used for the previous Django and SymPy runs are required. A missing cache or provider configuration is a recorded blocker; do not substitute a different image, model, price ceiling or test instance.

```bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD/src" OPENHANDS_SUPPRESS_BANNER=1 LITELLM_LOCAL_MODEL_COST_MAP=True
py=/srv/evalium/workspace/.venv/bin/python
cache=/srv/evalium/cache
plans=experiments/writer-calibration
job=$(mktemp -d /srv/evalium/writer-calibration-XXXXXXXX)
git rev-parse HEAD > "$job/commit.txt"
echo "$job"
for id in django-off django-wide sympy; do
  "$py" -m evalium.cli experiment "$plans/$id.toml" > "$job/$id.plan.json"
done
for id in django-off django-wide sympy; do
  rc=0
  "$py" -m evalium.cli --cache "$cache" --output "$job/$id" experiment "$plans/$id.toml" \
    --execute --secrets-file "$HOME/.config/evalium/providers.env" > "$job/$id.log" 2>&1 || rc=$?
  echo "$rc" > "$job/$id.exit"
done
"$py" "$plans/report.py" --django-off "$job/django-off" --django-wide "$job/django-wide" \
  --sympy "$job/sympy" > "$job/calibration.json"
```

Return the commit, job directory, exit codes, `calibration.json`, Django first-submit/usage evidence, SymPy common-repair ledger, reviewer status plus independent panel results and any coverage, control or leakage-audit gaps. Include only the minimum relevant excerpts from the selected tests. Keep raw trajectories and provider secrets on the worker. Preserve a partial job for diagnosis rather than launching another paid copy.
