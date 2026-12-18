"""Schedule whole PRs in isolated processes under one experiment budget."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

from ..cache import digest, file_lock
from ..orchestration.cohort import recovery_record
from ..observability.journal import attach_trace, capture_trace
from ..orchestration.verified import evaluate_row


def _worker(args, row, output, provider, control, arms, checkpoint, context):
    instance = row["instance_id"]
    with file_lock(output / ".case-locks" / instance), attach_trace(context):
        state = output / instance / "result.json"
        if state.exists() and digest(state) != checkpoint:
            recovered = recovery_record(output / instance, arms)
            if recovered is not None:
                return recovered
        return evaluate_row(args, row, output, provider, control)


def parallel_rows(args, rows, output, provider, control, arms, checkpoints, *, jobs):
    if not rows:
        return
    with ProcessPoolExecutor(max_workers=min(jobs, len(rows)), mp_context=get_context("spawn")) as workers:
        context = capture_trace()
        futures = [workers.submit(_worker, args, row, output, provider, control, arms,
                                  checkpoints.get(row["instance_id"]), context) for row in rows]
        for future in as_completed(futures):
            yield future.result()
