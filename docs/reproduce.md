# Reproducing the experiments

## Run the official control without a model key

Use Linux x86_64 with a working Docker daemon, Git, uv and Python 3.12. From the repository root:

```sh
uv sync --locked --extra verified --extra test
uv run evalium doctor
uv run evalium --output runs/official-control verified psf__requests-2931 \
  --control examples/requests-2931/test_binary_body.py
```

The first run needs network access for benchmark data and the instance image. Subsequent runs can reuse the cache. Supply a fresh output directory for each run. Inspect `verified.json` for the base and head observations, image ID and pre-existing test panel.

### Official image registry mirror

Set both variables in the worker's process environment to use a mirror for published images. Use a registry host with an optional port and path prefix.

```sh
export EVALIUM_IMAGE_MIRROR=mirror.example.org
export EVALIUM_IMAGE_DIGESTS_FILE=/srv/evalium/config/official-image-digests.json
```

The JSON object maps each original tagged SWE-bench reference to its trusted **registry manifest digest**, obtained from Docker Hub or a release operator who verified the original. For example, the key for Requests #2931 is `swebench/sweb.eval.x86_64.psf_1776_requests-2931:latest`, and its value must be `sha256:` followed by 64 lowercase hex characters. Take the digest from the official registry reference or its trusted `RepoDigests` record.

The worker pulls `mirror/official-repository@sha256:…` for linux/amd64 and verifies the exact repository digest reported by Docker before using the image. A missing lock entry or a mismatch stops provisioning. `cached` permits an existing mirror reference or an upstream tag with the trusted digest and performs no pulls. When a pinned image is missing, a worker with network image policy and a configured mirror can pull the registry digest recorded alongside the image ID. It verifies both identities and ignores newer lock-file entries for that pin. Older ID-only pins still require the recorded image in the Docker cache. Source-built images use their existing path.

The official worker requires the pinned SWE-bench release and its harness interfaces. `evalium doctor` shows the compatibility result. An incompatible installation can be restored with `uv sync --locked --extra verified`.

### Resume after a provisioning failure

Use the same manifest and output directory with `--resume`. Before generation, recorded preparation errors and transient runner failures can be retried, with the old checkpoint preserved under the instance's `restarts/` directory. A slot that reached generation keeps its previous outcome or resumes from an already completed pair report.

While retries are pending, `results.json` can point to a provisional freeze and developer comparison for completed candidates under `partial/`. Those artifacts preserve the original assigned PR count and the pending list. The main freeze and semantic review advance after retries finish. An already sealed experiment resumes its post-freeze evaluation only.

### Compiled packages in official images

The scikit-learn and Matplotlib adapters restore native extension files from the pinned image when its tracked bytes match the base revision. Matplotlib can also use the image's generated version module. For eligible Python-only changes, the head snapshot reuses the same build archive. Changes to build inputs trigger a separate, network-disabled build in the image. The provisioner records the artifact archive checksums and how each snapshot obtained them. A missing output or failed rebuild is an environment failure.

Python 3.8 testbeds use a compatible coverage wheel. Coverage traces the changed production files and uses the native tracer when the wheel provides one. If the coverage library cannot load, base/head execution continues and coverage is marked unmeasured. Replay stability ignores random Python tempfile directory names in exception messages while preserving file names, line numbers and assertion contents.

### Draft access context

To compare access context with the current writer, copy the same matched experiment manifest into two files in the same directory. Set `draft_access_context = true` in the top-level table of one copy. Keep `base_examples = true` in both. Use the same PRs, model settings, call allowance and image IDs, and use a fresh output directory for each run. Compare each arm with the same arm in the other run. A draft-context intervention happens before the first draft, so each condition generates its own draft and shares it across its refinement arms.

The context uses added lines to locate changed definitions on head and cites matching base signatures, possible local callers and one base-test example. The AST lookup covers direct same-module functions and direct `self` calls. Missing or unsupported cases fall back to the bounded lexical search. The writer receives setup hints, with expected behavior still grounded in the public issue. Inspect `draft/base-usage.json` and the evidence hash in each arm's `protocol.json`. Compare draft delivery, behavioral F2P, compatibility, held-out panel outcomes when available, and usage including the input tokens spent on context.

`draft_access_context = "routes"` extends this control with bounded static reverse call paths across explicit Python imports in the base tree. It prefers distinct public entry points and can report a second route through shared helpers. Its prompt fingerprint distinguishes this search from earlier runs. `draft_access_context = "observables"` adds categories derived from the changed AST, such as public state, return value or exception behavior. It emits no expected literals. Compare each setting separately with `draft_access_context = true`.

`feedback_policy = "structured"` is an independent top-level experiment setting. It replaces raw failure details shown to both writer phases with statuses, known exception names, test line numbers and repair guidance. Full execution details stay in the screening records. Compare it with the same manifest with this field omitted.

Each treatment changes what the writer sees. Use the same models, PRs, image IDs and dispatch allowance, and account for independent drafts across treatments. Model comparisons within one experiment require the same treatments. On a cohort with panel evidence, report matched variant outcomes alongside draft delivery, behavioral F2P with pre-existing suite compatibility, and usage.

### Runtime context, hardening and automatic panels

`draft_access_context = "dynamic"` adds observed paths to the static `routes` treatment. The sandbox traces the selected pre-existing test on the base checkout. Only repository-relative paths, definition lines and symbol names reach the writer. pytest and in-process Django and SymPy scripts are supported. A failed or unsupported trace or a test that does not reach the focal function leaves the static evidence available. Inspect `draft/base-usage.json` for the traced target, status and paths. To isolate the tracing effect, compare `dynamic` with `routes` using the same refinement protocol and call allowance.

Set `judge = true` and `refinement_protocol = "hardening"` to compare the hardening fork with coverage-guided refinement on the same draft. The review and subsequent revisions draw from the same per-fork dispatch allowance. The hardening fork evaluates the incumbent against public-patch training edits whose pre-existing tests pass. Revisions must preserve repeated F2P and head compatibility, retain all repeatable incumbent detections and turn at least one previously accepted rival into a repeatable rejection. A first eligible revision can rescue an ineligible draft. Read `judge/hardening.json` for the raw attempts, controls and promotion decisions. Run the held-out evaluation independently. The replayer marks exact training-edit overlap and excludes those observations from held-out scoring.

Run automatic panel validation after freezing the candidates. Both panels use the same independent witness, pre-existing test, candidate bytes and pinned image. The manual panel supplies the witness in validation mode. The automatic generator proposes partial changes through patch reverts and guard edits. Its controls use AST-equivalent syntax changes. These controls probe sensitivity to representation and cannot substitute for independently authored correct implementations.

```sh
uv run evalium --output runs/panel-check-2931 validate-auto-panel \
  runs/frozen src/evalium/audit_panels/psf__requests-2931/panel.json --official
uv run evalium --output runs/auto-2931 auto-panel \
  runs/frozen psf__requests-2931 path/to/independent-witness.py --official
```

Use `--image` and omit `--official` for candidates frozen in a development image. Automatic generation excludes exact matches to training edits before filling its proposal slots and records the excluded edit IDs. The replayer independently checks for overlap and preserves failed calibration and unresolved observations. When both roles calibrate, `automatic/calibrated-panel.json` contains the qualifying subset for a later replay. `comparison.json` pairs the candidate outcomes and includes the partial-detection and control-acceptance bounds. Agreement over a small set of sealed panels measures transfer on those cases only. An external witness is still required for new instances.

### Diagnostics on existing runs

`uv run evalium summarize <cohort-directory>` includes a reproduction funnel and SDK action census. The conditional executability rate is diagnostic and uses only candidates observed to execute on both revisions. A repeated behavioral pass-on-base/fail-on-head result is a reverse flip and requires review of the intended behavior. Missing observations remain visible in the counts.

If the pinned coverage wheel cannot be provisioned or imported, observations still record base/head and P2P outcomes. Coverage is marked unmeasured, and the observation carries a `coverage_error`. An unsupported native test runner is reported as an environment error with the repository, release and detected command.

Panel reports separate rejection of incomplete fixes from acceptance of correct alternatives and retain bounds for unresolved variants. When both tests meet the same reference and compatibility gates, each generated/developer test pair reports shared and unique rejections on the calibrated variants. Developer-rejection recall uses only jointly conclusive comparisons.

`joint_validation_status` distinguishes `validated`, `failed_panel`, `incomplete_panel`, `ineligible_reference` and `unknown_reference`. The boolean `joint_validation` is set only for eligible tests with a conclusive joint result. Keep the full assigned denominator for delivery rates and use the status to interpret the panel result. Run `evalium rescore-panel <report.json>` to apply this schema to recorded observations.

The leakage audit checks explicit evaluator markers, including qualified test selectors and contextual panel IDs. A clean inventory means the recorded evidence passed those checks. Semantic paraphrases require separate review.

## Generate and compare tests

Copy [.env.example](../.env.example) to `~/.config/evalium/providers.env` with mode 600 and supply the relevant key. Process environment variables are also supported. OpenCode Go and Hormouz can supply writers. The behavior-review study supports a separate reviewer model. JEV evidence routing and embeddings are optional auxiliary services.

```sh
uv run evalium experiment experiments/opencode-go.toml
```

Adding `--execute` and a new `--output` directory runs the official multi-model experiment. Review the per-model spending ceilings first. With uncapped requests, the conservative reservation can exceed the example budgets and stop generation before it starts. The original DeepSeek development study used 32,768 input and 1,800 output tokens per call. Only for that historical protocol, set `EVALIUM_REPLAY_TOKEN_CAPS=1`, `EVALIUM_MAX_INPUT_TOKENS=32768` and `EVALIUM_MAX_OUTPUT_TOKENS=1800` in the reproduction process. The [study guide](../experiments/behavior-judge/README.md) includes commands for development images and keyless replay of exported tests.

## Verify or package a checkout

```sh
uv run python -m unittest discover -s tests -q
EVALIUM_DOCKER_TESTS=1 uv run python -m unittest discover -s tests -q
python3 tools/build_release.py dist/evalium-worker.tar.gz
```

Docker-enabled tests require the local development image built by the study guide. The archive contains worker source, the lockfile, public configuration and selected results. Supply credentials separately on the worker.

### Writer tool pilot

Set `draft_access_context = "grounded"` to enable the expanded writer tools. The
shared draft gets the static routes and up to one cited AST call from the base
test suite. That citation includes relevant imports, simple local input
assignments, or pytest fixtures when identified statically.

| Tool | Grounded capability |
| --- | --- |
| `read_source` | Inspect a qualified Python symbol or a numbered source range. Use `revision = "base"` for old production code, tests, or documentation, or `"head"` for an allowlisted production path. |
| `find_base_examples` | Search literal text or find Python calls with import, fixture, and setup citations from base. Results distinguish resolved import bindings from name matches. |
| `find_entry_points` | Follow bounded reverse static routes from a base definition to potential public callers. |
| `submit_test` | Screen both revisions as usual and cite failure type, candidate line, available production frames and base definitions for unresolved names. |

Qualified lookup follows explicit Python import aliases. Dynamic dispatch and
runtime import resolution are outside the static analysis. Source pages show
complete numbered lines within the page budget. Use `next_start` and, for a
single oversized line, `next_column` with the same path and revision. A symbol
or base-example response can cite a location when a complete excerpt does not
fit. An empty path lists permitted paths.

Line reads stop once they have enough text for a page. A continuation can report
a null `line_chars` or `elided_lines` when the remaining text has yet to be read.
If an AST lookup skips a large source file, the response cites the path and
revision to use for line reading.

Each search has a
bounded scope and returns its status. The expected behavior comes from the issue
and public contract. Old calls and declarations are evidence for constructing
test inputs. The submission response omits raw assertion diffs and exception
values.

Run `routes` and `grounded` with the same model settings, protocol, PRs and image
IDs. Use `feedback_policy = "structured"` on both sides. The `legacy` protocol
allows tool calls during drafting and refinement and uses the same stage budgets
for both conditions. With `matched`, the first draft sees the precomputed evidence
and can only submit, with general tools available during refinement. Compare
screened draft delivery, final behavioral F2P with P2P, changed line and branch
coverage, and dispatches and tokens. Review actual tool actions in the
trajectories. Compare each refinement arm with its counterpart. The treatment
changes multiple tools together, so a difference estimates the package effect.

The `grounded_v3` setting tests three writer changes against `grounded`.
Class lookup includes constructor source and a summary of other methods.
If a member exceeds the byte budget, the response gives a numbered line to
continue reading. Repair feedback can cite the types in a repeatable
`unittest.assertEqual` failure on head. In guided refinement, it also
distinguishes a passing test that misses the change from one that reaches it.
Unavailable coverage stays unknown. Failed-test coverage is diagnostic only and
the baseline receives no coverage counts. Once the shared draft has a behavioral
flip, refinement can ask for another issue-supported case that preserves the
original check. The existing verifier and selection rules apply.

Compare these modes with identical manifests except for `draft_access_context`.
Inspect `writer_triage_shown` in each refinement protocol and distinguish draft
delivery, rescue of a failed draft, and a stronger revision of a working draft.
Use the same frozen draft in a diagnostic replay to isolate repair feedback
from differences in what the first writer submitted.

This design uses [CoverUp's scoped symbol lookup](https://github.com/plasma-umass/coverup),
[DiffTestGen's caller analysis](https://github.com/sola-st/DiffTestGen),
[ChaCo's recovery of caller tests](https://github.com/UCLA-SEAL/Change-Cover),
and [ChatUniTest's generation, validation and repair loop](https://arxiv.org/abs/2305.04764)
as starting points. The Evalium adaptation attaches revision-specific
execution evidence and keeps developer PR tests in the post-freeze pipeline.


### Writer interventions after the ten-PR replay

The experiment manifest accepts an optional top-level list. Enable one setting
per comparison to isolate its effect. Historical manifests keep their existing
writer behavior and protocol.

| Setting | What changes | Primary check |
| --- | --- | --- |
| `check_test` | The writer can request one provisional execution on each revision before submitting. The preview returns structured status and avoids raw exception values. Runs use the same sandbox and tool-call accounting. A repeated identical preview reuses the stage-local result. Infrastructure failures can be retried. Preview attempts are recorded in `previews.json`. | Compare first submitted draft qualification and final behavioral F2P with P2P. Include dispatches, sandbox work, and wall time that previews add. |
| `focused_refinement` | Each refinement arm starts an independent conversation with the issue, patch, shared draft, structured screening and digest-checked base usage when available. The arm still receives its assigned feedback. | Compare first refinement prompt size, billed and cached tokens, and final F2P with P2P. Report paired gains and losses and the number of sandbox executions. |
| `qualified_fallback` | If a preferred revision fails final F2P attribution or P2P, an earlier screened behavioral candidate can be restored only after fresh final qualification. The hardening arm retains its own promotion ledger. | Replay final failures using the same screened bytes. Count restored F2P+P2P tests and the extra independent executions. See `selection_replays` in `report.json`. |
| `api_change_diagnostics` | The writer sees corroborating evidence when a base failure calls an issue-named public keyword added by the patch. The evaluator can record this evidence even with the writer option omitted. | Manually check issue relevance, bindings and assertion strength on a frozen sample. Score the cohort under the same F2P rule. The evidence alone gives zero F2P credit. |

Run a paired comparison with the same frozen PR selection, model settings,
images, stage budgets, and base-context mode. To test the v3 writer directly,
use `draft_access_context = "grounded_v3"` with `refinement_protocol = "legacy"`
on both sides. Direct-draft protocols restrict initial submission, so compare
preview availability during refinement separately when using those protocols.

For example, add the following to one copy of a verified experiment manifest.

```toml
writer_interventions = ["focused_refinement"]
```

Use separate output directories for the two manifests and keep the cohorts
immutable. Report results by arm, plus the per-PR union as a secondary number.
Incomplete runs and missing measurements should stay visible in the denominator.

The preview adapts the execution-and-repair loop from
[CoverUp](https://alphaxiv.org/abs/2403.16218).
The incumbent fallback adapts the promotion gate from
[KITE](https://alphaxiv.org/abs/2607.11573) to independent qualification of the
prior test artifact. Fault detection for the hardening arm remains separately measured.
