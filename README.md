# Evalium-F2P

**Contributing code?** Read [AGENTS.md](AGENTS.md) for the package map, examples of where to put changes, and verification commands.

An OpenHands harness for generating regression tests for pull requests in SWE-bench Verified. A generated test qualifies as a fail-to-pass (F2P) candidate when it reproducibly fails on the base revision, passes on the production fix, and preserves previously passing tests. A separate experiment asks whether it can also reject an incomplete fix while accepting a different correct implementation.

## How it works

1. Give the writer the public issue, production diff, and access to selected repository files. Keep the developer's PR tests hidden during generation.
2. Run the submitted test on both revisions in Docker. Fork a shared draft to compare ordinary refinement with changed-line and branch coverage feedback. An optional reviewer can identify a missing behavior before the writer's final revision.
3. Freeze the selected tests. Replay them against both revisions, compare with the developer tests, and evaluate them against independently calibrated partial fixes.

### Writer profiles

Start with [Plan then write](examples/profiles/plan-then-write.toml).
Compare [Primary case first](examples/profiles/design/primary-case-first.toml)
and [Contract pair](examples/profiles/design/contract-pair.toml) on the same two cases.
`evalium experiment examples/profiles/plan-then-write.toml --explain` shows the resolved
settings without calling a model. See the [Persian configuration guide](examples/profiles/README.fa.md).

### Experimental: preserve a verified scenario

To try additive refinement, set these top-level fields in a copy of an
experiment manifest (use explicit settings instead of `writer_profile`):

```toml
refinement_protocol = "matched"
contrast = "off"
judge = false
draft_access_context = "grounded_v3"
feedback_policy = "structured"
writer_interventions = ["scenario_extension"]
```

For a behavioral draft with one plain `unittest.TestCase` method, both arms
ask the writer for a separate example. The harness keeps the original check
first and puts the new example in a second local function within the same
test. Local variables are separate; process state and the test instance are
shared. An early return from the first example continues to the second; a
failure stops the test. The additional example does not earn separate F2P
credit. Unsupported drafts use ordinary refinement.

The combined file must pass the usual screening and coverage selection.
Inspect `screening.json` for the draft and submission hashes, and compare
the selected file against the original draft. For an ablation, remove only
`scenario_extension` in a second run with the same model and budget. This is
an opt-in generation policy, not a claim of improved fault detection.

Alternatively, use `writer_interventions = ["preserve_on_gain"]` with the
same settings. This leaves the revision prompt alone. Only when a screened
revision strictly improves changed-line or branch coverage without losing
prior hits does the harness try to combine it with the original. A compatible
pair costs one extra screen (two executions per revision) and no additional
model request. The ordinary revision stays in the selection pool if the
combined test fails screening or loses coverage. The `preserved_from` field
records the two source hashes. The two policies are mutually exclusive.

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

### Getting a runnable test before tuning cost

For Savant 1.4 Free, start with [Fixed Joint with Savant](experiments/fixed-joint-savant.toml).
It pins `low` for reproducibility, uses the provider's token
limits, and keeps a 900-second request watchdog. The three-call stage budget
and Docker test deadline are independent of this timeout.

In a draft-only development check on six previously studied PRs, this
configuration produced six drafts in each order. Four passed F2P and P2P
in the first round and five in reverse order. Both previously successful
controls passed twice. This checks draft delivery, not the effect of
coverage feedback or of changing reasoning effort alone.

For another model, use the following inside its `[[models]]` block:

```toml
writer_settings = { effort = "default", compact_at_percent = 85 }
```

`default` leaves reasoning to the provider. Pin its own effort name (for
example `low`, `high`, `xhigh`, `max`, `xmax`) per model. Declared levels
are checked before sending. Without a published list, a requested level is
not a guarantee of support. `lowest_supported` requires a declared `minimal`
or `low`, in that order. Only explicit `none`/`off` or legacy disabled
settings request thinking off. Without a writer table, use
`EVALIUM_REASONING_BY_MODEL` (JSON keyed by full model ID) or
`EVALIUM_REASONING_EFFORT`.

### Context, cache and cost

Free and paid runs use the model's capacity. No local token estimate gates
ordinary requests. OpenHands uses the smaller of published input/context
limits, falling back to SDK metadata. At over 85% of a 100k window, for
example, the SDK can summarize older turns before the next action. This is
a trigger, not a rejection threshold. The SDK measures the working history
locally; only provider usage is used for consumption. Set `compact_at_percent`
from 1 to 100 or `EVALIUM_COMPACT_AT_PERCENT` for unpinned runs.
If capacity is unknown, SDK event pressure and overflow requests still apply.

Summaries use the same model, fork and call allowance. The initial task and
system prefix are protected and original events remain in the trajectory.
The last call is reserved for action. Empty automatic summaries retain the
original view. Transport failures and unresolved explicit overflow surface
as errors. A single oversized initial task cannot be solved by summarizing history.

Use `usage.json` → `usage_profile` for effective capacity, peak reported
input, summary calls, system/tool hash changes, measured cache-read share
and reported cost when available. A stable schema does not prove a cache
hit. `calls` and `reported_token_totals` include reasoning within output.
Check `usage_complete` before comparing stages. Missing reported cost is
`null`; rate-based estimates are separate. Each dispatch spends one slot,
including a timeout. Start a fresh run for transport policy 6. Both Chat and
Responses use the SDK's async deadline per attempt (`request_timeout_seconds`,
300 by default). This is not a deadline for the entire stage or PR.

```sh
evalium status runs/my-experiment
evalium status runs/my-experiment --instance django__django-11885 --timeline
```

`model_usage` groups measured totals and reporting counts by full model ID.
Compare `reported_cost_calls` and `estimated_cost_calls` separately with
`dispatches` to recognize partial costs. Compare
cache shares only on measured calls. SDK counters can contain default zeros;
the separate `cache_breakdown_complete` flag requires both read and write
measurements before deriving uncached tokens or cache-adjusted cost.

Local recording works offline. For optional Langfuse integration configure
`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` (full trace URL),
`OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf` and
`OTEL_EXPORTER_OTLP_TRACES_HEADERS` with the receiver's credentials, then run
`evalium trace-export runs/my-experiment --backend otlp`. Only reported cost
is mapped to Langfuse cost details; estimates remain separate metadata.

Only explicit numeric `input_cap` and `output_cap` settings in a study
manifest impose local token limits.

### Comparing selection policies

For a completed matched baseline/guided experiment, compare the official
coverage-based selection with the last behavioral submission from each
fork (the last attempt if none passed behavioral screening). The command
uses the saved screening histories, so it isolates the
choice of candidate from the feedback shown to the writer:

```sh
uv run python -m evalium.experiment.selection_replay path/to/experiment \
  --cache .evalium-cache --output path/to/selection-comparison --replay-draft
```

A different selection is scored in the original pinned Docker environment.
`--replay-draft` also scores each shared draft independently. The output
keeps missing arms visible and records coverage overlap for valid pairs
with the same measured scope. No model calls are made.

The [calibrated reviewer study](experiments/reviewer-calibration/README.md) gives the reviewer and coverage-guided writer the same dispatch allowance. Its [scoring definitions](experiments/reviewer-calibration/measurement.md) cover attributable failures, correct controls, missing evidence and paired differences.

The [matched pilot and executable-review protocol](experiments/coverage-pilot/README.md) explain the baseline, run the two-arm development cohort, and exercise the independent reviewer with a measured partial fix.

## Writer routes and budgets

The model ID selects the endpoint and credential. Native and gateway routes can be mixed in one experiment.

| Model ID in the manifest | Route | Key |
| --- | --- | --- |
| `opencode-go/<id>` | OpenCode Go, using its catalog's recommended API | `OPENCODE_API_KEY` |
| `openrouter/<vendor>/<id>` | OpenRouter Chat Completions | `OPENROUTER_API_KEY` |
| `direct/openai/<id>` | OpenAI Responses | `OPENAI_API_KEY` |
| `direct/anthropic/<id>` | Anthropic Messages through LiteLLM | `ANTHROPIC_API_KEY` |
| Existing vendor/model IDs such as `deepseek/<id>` | Hormouz Chat Completions | `HORMOUS_API_KEY` |

A `[models.writer_settings]` table with `effort = "default"` pins provider-default reasoning and overrides ambient settings. Omit both token fields to use the provider's limits. Set an explicit effort only when the selected model supports it. A reviewer using the same model inherits the same setting. Claude Messages requires a maximum output size on the wire. LiteLLM supplies that value for an uncapped request. OpenCode session headers are scoped to Go.

For a matched experiment, the optional top-level integer `calls_per_stage` sets a common allowance for the shared draft and each refinement arm. The historical default is six. A probe or reviewer spends calls from its arm. For example, `calls_per_stage = 12` with three arms reserves 48 calls per PR. Set the field before the first TOML table. Changing this setting defines a new cohort.

`budget_usd` is a pre-run admission check based on a conservative estimated reservation. Leaving token caps unset can increase the reservation because it uses catalog limits. Standard text token rates for native OpenAI and Anthropic come from the pinned LiteLLM pricing snapshot. Gateways use their catalogs. Estimates may differ from the invoice. Start a fresh output directory when changing transport policy or effort.
