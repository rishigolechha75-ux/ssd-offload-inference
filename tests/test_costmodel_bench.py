import json
import subprocess
import sys

import pytest

from ssdinfer.costmodel import min_cache_for_compute_bound, pipeline_step_s, predict_step_s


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


def test_pipeline_model_limits():
    # no cache, no prefetch: compute and io take turns
    assert pipeline_step_s([], 10, 1.0, 2.0, depth=0) == pytest.approx(30.0)
    # everything cached: compute only
    assert pipeline_step_s(range(10), 10, 1.0, 2.0, depth=2) == pytest.approx(10.0)
    # no cache, prefetch: disk is the bottleneck
    assert pipeline_step_s([], 10, 1.0, 2.0, depth=2) == pytest.approx(20.0)


def test_pipeline_model_prefers_spread_placement():
    from ssdinfer.cache import spread_blocks
    prefix = pipeline_step_s(range(12), 36, 1.0, 1.4, depth=2)
    spread = pipeline_step_s(spread_blocks(12, 36), 36, 1.0, 1.4, depth=2)
    lower = max(36 * 1.0, 24 * 1.4)
    assert spread < prefix and spread == pytest.approx(lower, rel=0.05)
    assert prefix >= lower


def test_pipeline_model_never_beats_max_bound():
    for k in range(0, 37, 6):
        got = pipeline_step_s(range(k), 36, 0.7, 1.3, depth=2)
        assert got >= predict_step_s(36, k, 1.3e9, 1.0, 36 * 0.7, prefetch=True) - 1e-9
