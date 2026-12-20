"""Analytic model of decode step time.

Two resources work on each step: the disk (reading uncached blocks) and the
CPU (computing all blocks). With a single I/O thread:

* no prefetch: they take turns, so  t = t_compute + t_io
* prefetch:    they overlap, so the slower one sets the pace,
               t ~= max(t_compute, t_io)

where t_io = streamed_bytes / disk_bandwidth and t_compute is measured from a
fully resident run. The gap between this and the measurement is reported in
the benchmark so the model's blind spots are visible.

The max() model assumes the I/O thread can always run ahead. It cannot: the
prefetch window holds at most ``depth`` blocks. While the CPU computes a run of
cached blocks, the I/O thread fills the window and then idles. That is what
:func:`pipeline_step_s` captures: a discrete-event replay of the engine's own
acquire / top-up logic with one disk server and one compute server.
"""
from __future__ import annotations

from typing import Iterable


def predict_step_s(n_layer: int, cache_blocks: int, block_bytes: int, disk_gbps: float,
                   compute_step_s: float, prefetch: bool) -> float:
    streamed = (n_layer - cache_blocks) * block_bytes
    t_io = streamed / (disk_gbps * 1e9)
    return max(compute_step_s, t_io) if prefetch else compute_step_s + t_io


def min_cache_for_compute_bound(n_layer: int, block_bytes: int, disk_gbps: float, compute_step_s: float) -> int:
    """Smallest cache (in blocks) at which prefetched streaming stops being I/O bound."""
    for c in range(n_layer + 1):
        if (n_layer - c) * block_bytes / (disk_gbps * 1e9) <= compute_step_s:
            return c
    return n_layer


def pipeline_step_s(cached: Iterable[int], n_layer: int, compute_block_s: float, read_block_s: float,
                    depth: int, steps: int = 6) -> float:
    """Steady-state step time from replaying the engine's prefetch logic.

    Mirrors ``OffloadEngine``: at each block access the main thread waits for the
    block (prefetched or read synchronously), tops the window up to ``depth``
    outstanding reads of upcoming uncached blocks (looking at most one cycle
    ahead), then computes for ``compute_block_s``. Reads are served FIFO by one
    disk at ``read_block_s`` per block. Returns the mean of the last half of
    ``steps`` simulated steps.
    """
    cached = set(cached)
    t = 0.0            # main-thread clock
    io_free = 0.0      # when the disk finishes its queue
    done_at: dict[int, float] = {}  # access position -> read completion time
    last_sched = -1
    step_end = []
    total = steps * n_layer
    for pos in range(total):
        b = pos % n_layer
        if b not in cached:
            if pos in done_at:
                t = max(t, done_at.pop(pos))
            else:  # synchronous read
                start = max(t, io_free)
                io_free = start + read_block_s
                t = io_free
        if depth:
            last_sched = max(last_sched, pos)
            while len(done_at) < depth and last_sched + 1 < pos + n_layer and last_sched + 1 < total:
                last_sched += 1
                if last_sched % n_layer in cached:
                    continue
                start = max(t, io_free)
                io_free = start + read_block_s
                done_at[last_sched] = io_free
        t += compute_block_s
        if b == n_layer - 1:
            step_end.append(t)
    diffs = [b - a for a, b in zip(step_end, step_end[1:])]
    tail = diffs[len(diffs) // 2:]
    return sum(tail) / len(tail)
