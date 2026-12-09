# Replaying the bodyless GET regression

In `psf__requests-1142`, a caller preparing a GET request without a body observed an automatically inserted Content-Length header. The public request-preparation API exposes the outgoing headers without sending a network request. Our reviewed calibration test asserts that the header is absent. Only the instance ID, issue, production patch, and base revision were needed. [Pinned SWE-bench Verified dataset](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/tree/c104f840cc67f8b6eec6f759ebc8b2693d585d4a) · [Requests base revision](https://github.com/psf/requests/tree/22623bd8c265b78b161542663ee980738441c307)

From the project root use CPython 3.9 and Git. On the development Mac the system interpreter is 3.9.

```sh
/usr/bin/python3 tools/replay_requests.py > /tmp/evalium-requests.json
```

On another machine with uv, use `uv run --python 3.9 tools/replay_requests.py`. The runner downloads one checksum-pinned public archive. For offline replay pass `--archive /path/to/base.tar.gz`. The historical Requests release includes its dependencies.

Each observation uses a fresh copy and a fresh interpreter. The JSON contains both artifact hashes, individual outcomes, elapsed time, and failure details. A [recorded run](replay.json) includes all 18 observations. The repeated assertion flip field is specific to this assertion calibration. The command exits successfully when all three controls match their expected results.

| Control | Before ×3 | After ×3 | Interpretation |
| --- | --- | --- | --- |
| Known issue, exact same test bytes | Assertion fails on unexpected header | Pass | Public observable agrees with the issue on head |
| Two clean copies of head | Pass | Pass | Identical revisions produce no transition |
| Artificial fixture available only on the primed head | Import fails during test loading | Pass | An apparent F2P flip produced by a mechanical failure |

The third control deliberately adds an empty fixture module to an extra copy of head. Only the first control describes the real PR. This host-side program accepts the three reviewed controls only. Generated code belongs in the isolated evaluator in the next implementation stage. The frozen developer test, OpenHands, model usage, and coverage are outside this calibration run.
