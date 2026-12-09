# Measuring the reviewer's contribution

The development challenge measures whether one charged reviewer call identifies a specific public result and whether the final test asserts it. The fresh PR experiment measures the effect of giving a writer that reviewer under a shared dispatch allowance. These are two different populations. Report development challenge and fresh PR counts separately.

## Development calibration

For an intentionally incomplete draft, record the missing requirement in advance, with its observable expected result. A suggestion earns diagnosis credit only when the identified operation and expected value match the specification and its cited issue evidence. For a complete draft, score abstention separately. Report numerators and assigned denominators for both. With two positive drafts and one negative control, a single wrong answer changes the estimated sensitivity by 50 percentage points or the estimated specificity by 100 points.

For conversion credit, require that the draft survives an implementation returning a specific wrong value, the selected revision is a valid fail-to-pass test, and the revision repeatedly rejects that implementation through a test-body assertion. Keep the shared draft and the equivalent result from the coverage-guided fork. A textual suggestion, a new assertion in the source, and a newly detected behavioral failure are independently observable steps. A writer might discover the same assertion without a reviewer.

## Fresh-PR comparison

Reproduce the matched comparison from a completed experiment directory:

```sh
python experiments/reviewer-calibration/compare.py /path/to/experiment > paired-results.json
```

* **Assignment.** Include every PR named in the frozen study plan, even if generation, native execution or calibration failed. The unit of assignment is a PR. The two forks share a model, token settings, initial draft and per-arm dispatch allowance. Account for the shared draft once. Report actual requests, prompt/completion tokens and estimated spend per stage separately from the configured allowance.
* **Measurement.** Each candidate must show a behavioral base failure, pass on the reference head and pass the preexisting regression checks. Each reference-valid candidate must also accept every calibrated equivalent control before it earns discrimination credit. For each preregistered partial fix, score repeated, attributable rejection as detected and a stable pass as undetected. A failure in test setup, an uncalibrated variant, an unavailable candidate or a rejected equivalent control leaves its discrimination score unknown. List failed controls and failed references explicitly.
* **Primary outcome.** For each PR, subtract the coverage-guided fraction of partial fixes detected from the judge fraction on the same variants. Average these differences with one vote per PR. Report judge-only, guided-only, both, neither and unknown counts within each PR. With missing outcomes, allow each unknown detection indicator to range from zero to one while retaining observations from the other arm. Report the minimum and maximum possible paired difference. These are missing-data bounds, not statistical confidence intervals.
* **Secondary outcomes.** Report behavioral F2P and preexisting regression validity, acceptance of equivalent controls, changed-line coverage, native test performance, and stage usage alongside discrimination. Coverage has a different denominator from partial-fix detection. Three repetitions establish replay stability and do not supply three independent observations of one PR.
* **Interpretation.** The protocol validates empirical identity through artifact hashes, immutable image IDs, model ID and the shared draft hash. Inspect leakage status and completeness of cost and dispatch telemetry before interpreting differences. Two deliberately selected PRs in one project cannot establish superiority across SWE-bench Verified. Report negative and unresolved results with the assigned denominator.

## Research basis

Kitsios, Castelluccio and Bacchelli evaluate executable issue reproduction from an issue and production patch in BLAST. That motivates retaining the base/head validity criterion even when a test kills a synthetic variant. Their reported benchmark rate belongs to their curated population. [BLAST, ASE 2025](https://arxiv.org/abs/2509.01616)

Zhou and colleagues target uncovered PR-modified code and retrieve contextual tests in ChaCo. The comparison here retains targeted coverage feedback in the guided condition. Report the achieved patch coverage beside behavioral outcomes so a detection advantage can be inspected even when both arms reach the same lines. [Change And Cover](https://arxiv.org/abs/2601.10942)

Just and colleagues report an association between mutant detection and real-fault detection after accounting for coverage in their studied programs. This motivates measuring responses to plausible incomplete fixes in addition to coverage. The hand-selected Python variants in this study measure sensitivity to those specific mistakes. Use a new sample of actual faulty fixes to estimate field performance. [Are Mutants a Valid Substitute for Real Faults in Software Testing?, FSE 2014](https://www.cs.ubc.ca/~rtholmes/papers/fse_2014_just.pdf)

Haratian and colleagues measure whether a PR receives an executable fail-to-pass test and identify compilation failures as a major source of lost coverage of the PR population. We retain all assigned PRs in the paired denominator, record execution failures separately, and expose the original machine outcome when a harness error requires recovery. [PR-Aware Automated Unit Test Generation](https://arxiv.org/abs/2605.25285)
