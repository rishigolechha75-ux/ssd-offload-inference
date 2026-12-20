"""Analytic model of decode step time.

Two resources work on each step: the disk (reading uncached blocks) and the
CPU (computing all blocks). With a single I/O thread:

* no prefetch: they take turns, so  t = t_compute + t_io
* prefetch:    they overlap, so the slower one sets the pace,
               t ~= max(t_compute, t_io)

where t_io = streamed_bytes / disk_bandwidth and t_compute is measured from a
fully resident run. The gap between this and the measurement is reported in
the benchmark so the model's blind spots (startup bubbles, compute slowdown on
freshly-read cold memory, memory-bandwidth contention) are visible.
"""
from __future__ import annotations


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
