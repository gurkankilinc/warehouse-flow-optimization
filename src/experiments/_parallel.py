"""Lightweight Windows-safe ProcessPoolExecutor helper for experiment studies."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Iterable, TypeVar

from src.simulation.generate import load_dataset

__all__ = ["get_worker_tables", "init_worker_tables", "run_tasks"]

_T = TypeVar("_T")
_R = TypeVar("_R")

_WORKER_TABLES: dict | None = None


def init_worker_tables() -> None:
    """Load dataset tables once per worker process and cap OpenMP threads."""
    global _WORKER_TABLES
    os.environ["OMP_NUM_THREADS"] = "1"
    _WORKER_TABLES = load_dataset()


def get_worker_tables() -> dict:
    """Return cached dataset tables inside a worker (loading lazily if needed)."""
    global _WORKER_TABLES
    if _WORKER_TABLES is None:
        _WORKER_TABLES = load_dataset()
    return _WORKER_TABLES


def run_tasks(
    worker_fn: Callable[[_T], _R],
    tasks: Iterable[_T],
    *,
    max_workers: int = 8,
    init_fn: Callable[..., None] | None = None,
    init_args: tuple = (),
) -> list[_R]:
    """Execute ``worker_fn`` over ``tasks`` in parallel or sequentially when ``max_workers <= 1``."""
    task_list = list(tasks)
    if not task_list:
        return []

    n_workers = min(max(int(max_workers), 1), len(task_list), os.cpu_count() or 1)
    if n_workers <= 1:
        if init_fn is not None:
            init_fn(*init_args)
        return [worker_fn(t) for t in task_list]

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=init_fn,
        initargs=init_args,
    ) as executor:
        return list(executor.map(worker_fn, task_list))
