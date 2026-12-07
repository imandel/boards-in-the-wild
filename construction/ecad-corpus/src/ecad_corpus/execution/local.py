"""Small bounded local executor utilities using the same work-plan contract."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace

from .plan import (
    Checkpoint,
    ItemStatus,
    PlanValidationError,
    WorkItem,
    WorkPlan,
    WorkResult,
    validate_checkpoint,
)

LocalWorker = Callable[[WorkItem], WorkResult]


def run_bounded(
    items: Iterable[WorkItem], worker: LocalWorker, *, max_workers: int = 1
) -> tuple[WorkResult, ...]:
    """Run independent items with a strict worker bound and stable result ordering.

    Threads are intentionally the only built-in local parallelism: this is suitable for
    bounded I/O or callers whose worker releases the GIL. CPU process orchestration is
    executor policy and can consume ``plan.items_for_shard`` directly.
    """

    if max_workers < 1:
        raise ValueError("max_workers must be at least one")
    planned = tuple(sorted(items))
    if len({item.canonical_id for item in planned}) != len(planned):
        raise PlanValidationError("local execution received duplicate canonical IDs")

    if max_workers == 1:
        results = [_run_one(item, worker) for item in planned]
    else:
        results_by_id: dict[str, WorkResult] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_run_one, item, worker): item.canonical_id for item in planned}
            for future in as_completed(futures):
                result = future.result()  # _run_one converts worker exceptions to failure rows.
                results_by_id[result.canonical_id] = result
        results = [results_by_id[item.canonical_id] for item in planned]
    return tuple(results)


def run_local_shard(
    plan: WorkPlan,
    shard_index: int,
    worker: LocalWorker,
    *,
    max_workers: int = 1,
    checkpoint: Checkpoint | None = None,
) -> Checkpoint:
    """Execute the unrecorded items of one externally assignable plan shard.

    Existing checkpoint records are retained exactly, including failures, so a caller
    can inspect/retry failure policy explicitly rather than silently discarding it.
    """

    existing: tuple[WorkResult, ...] = ()
    if checkpoint is not None:
        if checkpoint.shard_index != shard_index:
            raise PlanValidationError("checkpoint shard does not match requested local shard")
        validate_checkpoint(plan, checkpoint)
        existing = checkpoint.results
    recorded_ids = {result.canonical_id for result in existing}
    pending = tuple(
        item for item in plan.items_for_shard(shard_index) if item.canonical_id not in recorded_ids
    )
    new_results = run_bounded(pending, worker, max_workers=max_workers)
    return Checkpoint(
        plan_fingerprint=plan.plan_fingerprint,
        shard_index=shard_index,
        results=existing + new_results,
        runtime_provenance=checkpoint.runtime_provenance
        if checkpoint
        else plan_runtime_provenance(),
    )


def plan_runtime_provenance():
    """Avoid implicit host collection; executors should attach audit facts explicitly."""

    from .plan import RuntimeProvenance

    return RuntimeProvenance(executor="local")


def _run_one(item: WorkItem, worker: LocalWorker) -> WorkResult:
    started = time.monotonic()
    try:
        result = worker(item)
        if not isinstance(result, WorkResult):
            raise TypeError("local worker must return WorkResult")
        if result.canonical_id != item.canonical_id:
            raise PlanValidationError(
                f"worker returned {result.canonical_id!r} for planned item {item.canonical_id!r}"
            )
        if result.runtime_seconds is None:
            result = replace(result, runtime_seconds=time.monotonic() - started)
        return result
    except Exception as exc:  # Failure records are part of the contract, not dropped work.
        return WorkResult(
            canonical_id=item.canonical_id,
            status=ItemStatus.FAILED,
            reason_code="worker_exception",
            error_type=type(exc).__name__,
            error_message=str(exc),
            runtime_seconds=time.monotonic() - started,
        )
