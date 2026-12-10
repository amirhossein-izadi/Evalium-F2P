"""Turn observed candidate failures into bounded source citations."""

import re
from pathlib import Path

from .symbols import production_path

REPAIRABLE_NAMES = {
    "ImportError": re.compile(r"ImportError: cannot import name ['\"]([A-Za-z_]\w*)['\"]"),
    "NameError": re.compile(r"NameError: name ['\"]([A-Za-z_]\w*)['\"] is not defined"),
}


def diagnostic(observation, index):
    if observation["status"] == "passed":
        return None
    result = {key: observation[key] for key in ("status", "test_line", "exception") if key in observation}
    frames = []
    for frame in observation.get("production_frames", ())[-3:]:
        path = Path(frame["path"])
        if production_path(path) and (observation["revision"] == "base" or path in index.allowed):
            frames.append({key: frame[key] for key in ("path", "line", "function")})
    if frames:
        result["source_frames"] = frames
    pattern = REPAIRABLE_NAMES.get(observation.get("exception"))
    match = pattern.search(observation.get("detail") or "") if pattern else None
    if match and len(match[1]) <= 120:
        result["unresolved_name"] = match[1]
        result["base_definitions"] = index.lookup(match[1], include_body=False)
    return result
