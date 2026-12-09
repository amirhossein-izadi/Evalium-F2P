# Pre-freeze behavior review versus coverage guidance

The writer and reviewer use the same Hormouz DeepSeek model. The question is whether feedback about one overlooked public behavior helps a coverage-guided writer reject an independently specified partial fix. Requests #1921 is for development. SymPy #19346 and #22914 are a purposive sample of two previously unused SWE-bench Verified printer changes with distinguishable behaviors. One generated pair per PR gives three case studies and no population-level estimate.

## Protocol

The study pins the public benchmark source, production patch, old smoke tests, witness and all three variant patches per PR before generation. The model receives the public issue and production patch. A shared draft forks into a coverage-guided writer and a writer receiving the same coverage feedback plus a separate review. When draft verification fails, both arms receive its execution diagnostics. All generator-side tools are bounded to their own PR. The judge receives the public issue, production patch and actual draft. A returned gap must cite a numbered public issue line, a distinguishing input, the expected public result, and an explanation of what the draft could miss. The host resolves the citation to the original text. A valid citation does not establish semantic correctness. The writer decides whether to act on the suggestion. An abstention or unusable review returns no suggestion.

In the final protocol the first draft must use the SDK submission tool. During revision both writers have normal tool access. The judge's single structured response uses the judge arm's existing SDK model instance and dispatch ledger. The input/output and six-call ceilings apply identically to each arm, including retries and reviewer calls. A shared draft is charged once. Both arms use the same selector, preferring an eligible revision on a coverage tie. Equal budget means equal caps. Actual token usage and estimated spending are measured separately.

The runner freezes both selections before evaluating either on variants. Both valid test identities must reproduce a behavioral base failure, pass on the production fix and preserve an old passing panel. For each variant an independent witness and the pre-existing panel calibrate its role. Three reproducible in-test assertion failures count as rejection; execution/setup errors are inconclusive. A scored candidate must accept the alternative correct implementation. Each main and extension PR has two partial fixes and one accepted control. The supplementary arity panel has one partial fix and one control. Review outputs and evaluator-only patches never cross into each other's inputs.

## Reproduce on a development worker

Use the repository's Python 3.12 environment and Docker. These runs use pinned public SWE-bench source snapshots in development images. To build the SymPy worker, build the existing Requests development image first, then add the verified pure-Python mpmath wheel.

```sh
uv sync --locked --extra verified
docker build -f docker/requests.Dockerfile -t evalium-dev:py39-pytest835 docker
mkdir -p .evalium-cache/judge-image
python3 -m pip download --no-deps --dest .evalium-cache/judge-image mpmath==1.2.1
docker build --pull=false --network=none -f docker/judge-sympy.Dockerfile -t evalium-judge:sympy39 .evalium-cache/judge-image
uv run --locked --extra verified python experiments/behavior-judge/run.py --output runs/new-behavior-judge
```

Set HORMOUS_API_KEY via the environment or pass --secrets-file. The runner reads only the public columns of the pinned Verified dataset. It fetches source archives and the coverage wheel on cache miss. Each invocation uses a fresh output directory and checks the estimated reservation before starting. The local design specifies the spending ceiling. The pinned dependency hash is checked during the image build and each evaluated candidate records the immutable runtime image ID.

## Measured outcomes

| PR and role | Coverage guidance | Coverage plus behavior review | Observed behavior |
| --- | --- | --- | --- |
| Requests #1921, development | 0/2 | 0/2 | Both reproduced the original bug in all three runs. The review raised the per-request override; the selected revision still exercised only the session-level header. Both accepted both incomplete implementations. |
| SymPy #19346, original comparison | Ineligible | Ineligible | Both tests asserted a specific rendering order for a Python set. On the production fix, the baseline passed two of three replays and the judge arm passed one. The judge response was unusable. |
| SymPy #22914, original comparison | 2/2 | 2/2 | Both tests caught a patch implementing only Min and a patch implementing only Max. Both accepted the equivalent implementation. Only the judge revision tested three operands. |
| SymPy #15017, supplementary comparison | 0/2 | 0/2 | Both froze the same test and accepted both faulty implementations. The judge identified zero-length axes; the writer exhausted its six calls without submitting a revision. The independent panel included an empty axis and a zero-valued scalar before generation. |

Each fraction counts independently calibrated incomplete implementations rejected. Ineligibility stays in the PR denominator. Both scored arms accepted the correct alternative. The final primary study used 15 model requests and an estimated $0.00574082 at uncached catalog rates; the shared drafts are counted once. These are estimated model costs, without Docker costs or provider invoices. Setup iterations used these two comparison PRs before the final transport protocol worked; the primary comparison is exploratory. The supplementary PR was added after observing the primary outcomes and was new to this judge study.

On #22914 the shared draft left no uncovered changed lines or arcs to show. After seeing the frozen tests we created a patch that silently drops arguments after the second. The independent witness calibrated the patch, the coverage-guided test accepted it, and the judge test rejected it. Both accepted the correct alternative. The evaluator selected this fault after inspecting the candidates, so it has no weight in the primary comparison.

The supplementary study used eight requests and an estimated $0.00364779. Across three new PRs, two yielded eligible pairs and neither pair showed a gain on its preselected faults. One generation per arm and limited, authored panels bound this conclusion.

[Primary results and frozen tests](results.json) · [Supplementary study and frozen tests](extension-results.json) · [Per-prototype results and costs](engineering-runs.json) · [Arity replay evidence](sympy__sympy-22914/exploratory-arity/results.json)

## Reproduce a result without model access

With the original immutable worker image installed, the exported file can reconstruct both frozen sources and their generation reports. The replay verifies their original digests, runs the reference revisions, calibrates each supplied variant, and scores both arms without a model key.

```sh
study=experiments/behavior-judge
uv run --locked --extra verified python "$study/replay.py" "$study/results.json" \
  "$study/sympy__sympy-22914/exploratory-arity/panel.json" \
  --design "$study/design.json" --output runs/replay-arity
```

To generate a new pair for the supplementary study, pass `--design experiments/behavior-judge/extension.json` and a fresh output directory to `run.py`. To export any completed run, call `export.py RUN_DIRECTORY DESTINATION.json`. A different generated test from a fresh model call is a new observation.
