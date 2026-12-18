"""Match changed Python conditions to issue vocabulary in the initial writer message."""

import ast
import re

_HEADER = re.compile(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_GENERIC = set("self cls model models state value values field fields args kwargs name names "
               "base data defaulted true false none this that old new changed result object "
               "return test from with when have were then else should".split())


def _words(text):
    split = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return {word.rstrip("s") for word in re.findall(r"[a-zA-Z]{4,}", split.lower())
            if word not in _GENERIC}


def _patch_lines(patch):
    path, remaining = None, 0
    for raw in patch.split("\n"):
        if raw.startswith("diff --git "):
            path, remaining = None, 0
        elif not remaining and raw.startswith("+++ b/"):
            path = raw[6:]
        elif path and (header := _HEADER.match(raw)):
            pos = int(header[1])
            remaining = int(header[2] or "1")
        elif path and remaining and raw.startswith((" ", "+", "-")):
            yield path, pos, raw[0], raw[1:]
            if raw[0] != "-":
                remaining -= 1
                pos += 1


def _parameters(lines):
    """Exclude guidance predicated on a parameter introduced by the patch."""
    params = set()
    for header in re.findall(r"^\s*(?:async\s+)?def\s+\w+\s*\(([^)]*)", "\n".join(lines), re.M):
        params.update(re.findall(r"(?:^|,)\s*\**(\w+)", header))
    return params


def _guard(lines, pos):
    text = lines[pos].lstrip()
    if not text.startswith(("if ", "elif ", "while ")):
        return None
    text = text.removeprefix("el") if text.startswith("elif ") else text
    for offset in range(12):
        if offset:
            if pos + offset not in lines:
                return None
            text += "\n" + lines[pos + offset]
        if text.rstrip().endswith(":"):
            try:
                return ast.parse(text + "\n    pass").body[0].test
            except (SyntaxError, ValueError, RecursionError):
                return None
    return None


def _rank(issue, patch, candidates):
    issue_terms = _words(issue)
    files = {}
    for path, pos, op, text in _patch_lines(patch):
        head, added, removed = files.setdefault(path, ({}, set(), []))
        if op == "-":
            removed.append(text)
        else:
            head[pos] = text
            if op == "+":
                added.add(pos)
    matches = {}
    for key in candidates:
        path, pos = key
        head, added, removed = files.get(path, ({}, set(), []))
        if pos not in added or head[pos].strip() in {line.strip() for line in removed}:
            continue
        node = _guard(head, pos)
        if node is None:
            continue
        names = {part.id for part in ast.walk(node) if isinstance(part, ast.Name)}
        attrs = {part.attr for part in ast.walk(node) if isinstance(part, ast.Attribute)}
        if (names | attrs) & (_parameters(head.values()) - _parameters(removed)):
            continue
        terms = issue_terms & _words(" ".join(names | attrs))
        if terms:
            matches[key] = sorted(terms)
    best = max(map(len, matches.values()), default=0)
    winners = [key for key, terms in matches.items() if len(terms) == best]
    if len(winners) == 1:
        return winners[0], matches[winners[0]]


def choose_branch(events, candidates):
    """Use only the initial public request. Never use subsequent tool/repair text."""
    for event in events:
        message = event.get("llm_message") if isinstance(event, dict) else getattr(event, "llm_message", None)
        if not message:
            continue
        if not isinstance(message, dict):
            message = message.model_dump(mode="json")
        if message.get("role") != "user":
            continue
        content = message.get("content", [])
        if len(content) != 1:
            return None
        text = content[0].get("text", "")
        if text.count("\nProduction diff:\n") != 1 or text.count("\nIssue: ") != 1:
            return None
        issue, patch = text.split("\nIssue: ", 1)[1].partition("\nProduction diff:\n")[::2]
        patch = patch.partition("\nSource and old tests are readable")[0]
        return _rank(issue, patch, candidates)
    return None
