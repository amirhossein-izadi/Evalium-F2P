"""Collect base-only call paths without serializing runtime values."""

import contextlib
import io
import os
import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch


def run_native(command, env, *, root=Path("/repo"), split_streams=False):
    """Run the selected native Python script inside the instrumented worker."""
    script = Path(command[1]).resolve()
    if not script.is_file() or root.resolve() not in script.parents:
        return subprocess.CompletedProcess(command, 1, '')
    previous_argv, previous_path = sys.argv, sys.path[:]
    status = 0
    buffer = io.BytesIO()
    errors = io.BytesIO()
    with contextlib.ExitStack() as stack:
        stdout = stack.enter_context(io.TextIOWrapper(buffer, encoding="utf-8", errors="replace"))
        stderr = stdout
        if split_streams:
            stderr = stack.enter_context(io.TextIOWrapper(errors, encoding="utf-8", errors="replace"))
        try:
            sys.argv = [str(script), *command[2:]]
            sys.path.insert(0, str(script.parent))
            with patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                runpy.run_path(str(script), run_name='__main__')
        except SystemExit as exc:
            status = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
        finally:
            sys.argv = previous_argv
            sys.path[:] = previous_path
        stdout.flush()
        stderr.flush()
        return subprocess.CompletedProcess(command, status, buffer.getvalue().decode("utf-8"),
                                           errors.getvalue().decode("utf-8") if split_streams else None)


def collect(run_panel, panel, focus, roots):
    targets = {(item['path'], item['first_line']): item['symbol'] for item in focus}
    path_cache = {}
    paths = {}

    def frame_path(frame):
        filename = frame.f_code.co_filename
        if filename not in path_cache:
            relative = None
            for root in roots:
                prefix = str(root) + '/'
                if filename.startswith(prefix):
                    relative = filename[len(prefix):]
                    break
            if len(path_cache) < 4096:
                path_cache[filename] = relative
            return relative
        return path_cache[filename]

    def record(frame, event, _):
        if event != 'call' or len(paths) >= 8:
            return
        focal = targets.get((frame_path(frame), frame.f_code.co_firstlineno))
        if focal is None:
            return
        route = []
        for _ in range(48):
            if frame is None:
                break
            path, code = frame_path(frame), frame.f_code
            if path and code.co_name.isidentifier():
                route.append((path, code.co_firstlineno, focal if not route else code.co_name))
                is_test = code.co_name.startswith('test_') and (
                    path.startswith('tests/') or '/tests/' in path or path.rsplit('/', 1)[-1].startswith('test_'))
                if len(route) >= 8 or is_test:
                    break
            frame = frame.f_back
        route = tuple(reversed(route))
        if len(route) > 1:
            paths[route] = None

    previous = sys.getprofile()
    try:
        sys.setprofile(record)
        result = run_panel(panel, inline=True)
    finally:
        sys.setprofile(previous)
    if result['status'] != 'passed':
        return {'status': 'panel_failed', 'routes': []}
    routes = [[{'path': path, 'line': line, 'symbol': name} for path, line, name in route]
              for route in sorted(paths)]
    return {'status': 'found' if routes else 'no_observed_path', 'routes': routes}
