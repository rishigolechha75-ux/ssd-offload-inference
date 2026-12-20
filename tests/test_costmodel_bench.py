import json
import subprocess
import sys

import pytest

from ssdinfer.costmodel import min_cache_for_compute_bound, predict_step_s


def test_prefetch_takes_max_and_sync_takes_sum():
    a = predict_step_s(10, 0, 10**9, 1.0, 2.0, prefetch=True)
    b = predict_step_s(10, 0, 10**9, 1.0, 2.0, prefetch=False)
    assert a == pytest.approx(10.0) and b == pytest.approx(12.0)
    assert predict_step_s(10, 10, 10**9, 1.0, 2.0, prefetch=True) == pytest.approx(2.0)


def test_min_cache_for_compute_bound():
    # 10 blocks of 1 GB at 1 GB/s; compute 3 s -> need at most 3 streamed blocks
    assert min_cache_for_compute_bound(10, 10**9, 1.0, 3.0) == 7
    assert min_cache_for_compute_bound(10, 10**9, 1.0, 100.0) == 0


def test_bench_subprocess(tiny_dirs):
    cfg = {"model_dir": str(tiny_dirs["float32"]), "cache_blocks": 2, "prefetch_depth": 1,
           "batch": 2, "prompt_len": 5, "new_tokens": 4, "prompt_ids": [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]}
    out = subprocess.run([sys.executable, "-m", "ssdinfer.bench", json.dumps(cfg)],
                         capture_output=True, text=True, check=True)
    r = json.loads(out.stdout)
    assert r["decode_steps"] == 3 and r["peak_rss_bytes"] > 0 and len(r["tokens"]) == 2
