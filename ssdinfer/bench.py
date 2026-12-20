"""Run one engine configuration in a fresh process and print a JSON result.

A fresh process per configuration gives a clean peak-RSS number and keeps one
run's warm CPU caches from flattering the next.

Usage: python -m ssdinfer.bench '{"model_dir": "...", "cache_blocks": 0, ...}'
"""
from __future__ import annotations

import json
import resource
import statistics
import sys

import torch


def peak_rss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


def run(cfg: dict) -> dict:
    from pathlib import Path

    from .engine import OffloadEngine
    from .storage import evict_from_page_cache, page_cache_fraction

    weights = str(Path(cfg["model_dir"]) / "weights.bin")
    evict_from_page_cache(weights)
    cached_before = page_cache_fraction(weights)

    torch.manual_seed(cfg.get("seed", 0))
    batch, prompt_len, new = cfg.get("batch", 1), cfg.get("prompt_len", 64), cfg.get("new_tokens", 17)
    if "prompt_ids" in cfg:
        ids = torch.tensor(cfg["prompt_ids"])[:batch, :prompt_len]
    else:
        ids = torch.randint(0, 50257, (batch, prompt_len))
    with OffloadEngine(cfg["model_dir"], cache_blocks=cfg.get("cache_blocks", 0), policy=cfg.get("policy", "pin"),
                       prefetch_depth=cfg.get("prefetch_depth", 2), bandwidth_gbps=cfg.get("bandwidth_gbps")) as eng:
        eng.generate(ids[:, :8], 3)  # warm-up: page in buffers, spin up threads and clocks
        reps = []
        for _ in range(cfg.get("repeats", 3)):
            eng.stats.step_seconds.clear()
            tokens, t = eng.generate(ids, new)
            t["decode_step_ms_median_step"] = 1000 * statistics.median(eng.stats.step_seconds[1:])
            reps.append(t)
        reps.sort(key=lambda t: t["decode_step_ms"])
        timing = dict(reps[len(reps) // 2])  # median repeat
        timing["repeat_step_ms"] = [t["decode_step_ms"] for t in reps]
        timing["block_bytes"] = eng.block_bytes
        timing["memory_plan"] = eng.memory_bytes()
        timing["n_layer"] = eng.n
    timing["page_cache_fraction_before"] = cached_before
    timing["page_cache_fraction_after"] = page_cache_fraction(weights)
    timing["peak_rss_bytes"] = peak_rss_bytes()
    timing["tokens"] = tokens.tolist()
    timing["config"] = cfg
    return timing


if __name__ == "__main__":
    print(json.dumps(run(json.loads(sys.argv[1]))))
