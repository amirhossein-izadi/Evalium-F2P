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

## Generate and compare tests

Copy [.env.example](../.env.example) to `~/.config/evalium/providers.env` with mode 600 and supply the relevant key. Process environment variables are also supported. OpenCode Go and Hormouz can supply writers. The behavior-review study supports a separate reviewer model. JEV evidence routing and embeddings are optional auxiliary services.

```sh
uv run evalium experiment experiments/opencode-go.toml
```

Adding `--execute` and a new `--output` directory runs the official multi-model experiment. Review the per-model spending ceilings first. With uncapped requests, the conservative reservation can exceed the example budgets and stop generation before it starts. The original DeepSeek development study used 32,768 input and 1,800 output tokens per call. Set `EVALIUM_MAX_INPUT_TOKENS` and `EVALIUM_MAX_OUTPUT_TOKENS` to those values to reproduce that protocol. The [study guide](../experiments/behavior-judge/README.md) includes commands for development images and keyless replay of exported tests.

## Verify or package a checkout

```sh
uv run python -m unittest discover -s tests -q
EVALIUM_DOCKER_TESTS=1 uv run python -m unittest discover -s tests -q
python3 tools/build_release.py dist/evalium-worker.tar.gz
```

Docker-enabled tests require the local development image built by the study guide. The archive contains worker source, the lockfile, public configuration and selected results. Supply credentials separately on the worker.
