import itertools

import pytest
import torch

from ssdinfer.engine import OffloadEngine


def hf_greedy(model, ids, n):
    out = model.generate(ids, max_new_tokens=n, do_sample=False, pad_token_id=0,
                         attention_mask=torch.ones_like(ids))
    return out[:, ids.shape[1]:]


def test_logits_match_transformers(tiny_hf, tiny_dirs, ids):
    _, model = tiny_hf
    with torch.no_grad():
        ref = model(ids).logits
    with OffloadEngine(tiny_dirs["float32"], cache_blocks=0, prefetch_depth=2) as eng:
        got = eng.logits(ids)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("cache,policy,depth", list(itertools.product([0, 2, 6], ["pin", "spread", "lru", "belady"], [0, 1, 3])))
def test_greedy_matches_transformers_for_every_config(tiny_hf, tiny_dirs, ids, cache, policy, depth):
    _, model = tiny_hf
    ref = hf_greedy(model, ids, 8)
    with OffloadEngine(tiny_dirs["float32"], cache_blocks=cache, policy=policy, prefetch_depth=depth) as eng:
        got, timing = eng.generate(ids, 8)
    assert torch.equal(got, ref)
    assert timing["decode_steps"] == 7


def test_slot_accounting_is_conserved(tiny_dirs, ids):
    with OffloadEngine(tiny_dirs["float32"], cache_blocks=2, policy="lru", prefetch_depth=2) as eng:
        eng.generate(ids, 5)
        total = len(eng._free) + len(eng._cached) + len(eng._inflight)
        assert total == len(eng._slots) == 2 + 2 + 1
        assert len(eng._cached) <= 2


def test_bytes_read_follow_cache_size(tiny_dirs, ids):
    """Decode reads exactly the uncached blocks every step under the pin policy."""
    with OffloadEngine(tiny_dirs["float32"], cache_blocks=0, prefetch_depth=0) as eng:
        _, t0 = eng.generate(ids, 4)
        block = eng.block_bytes
    with OffloadEngine(tiny_dirs["float32"], cache_blocks=4, policy="pin", prefetch_depth=0) as eng:
        _, t4 = eng.generate(ids, 4)
    assert t0["decode_bytes_read"] == 3 * 6 * block
    assert t4["decode_bytes_read"] == 3 * 2 * block
    assert t4["decode_hits"] == 3 * 4


def test_full_cache_reads_nothing_after_first_pass(tiny_dirs, ids):
    with OffloadEngine(tiny_dirs["float32"], cache_blocks=6, policy="lru", prefetch_depth=2) as eng:
        _, t = eng.generate(ids, 4)
    assert t["decode_bytes_read"] == 0
    assert t["decode_sync_misses"] == 0


def test_lru_thrashes_on_cyclic_access(tiny_dirs, ids):
    with OffloadEngine(tiny_dirs["float32"], cache_blocks=5, policy="lru", prefetch_depth=0) as eng:
        _, t = eng.generate(ids, 4)
    assert t["decode_hits"] == 0


def test_prefetch_removes_sync_misses(tiny_dirs, ids):
    with OffloadEngine(tiny_dirs["float32"], cache_blocks=2, policy="pin", prefetch_depth=2) as eng:
        _, t = eng.generate(ids, 4)
    assert t["decode_sync_misses"] == 0
    assert t["decode_prefetched"] == 3 * 4


def test_bandwidth_cap_slows_streaming(tiny_dirs, ids):
    with OffloadEngine(tiny_dirs["float32"], cache_blocks=0, prefetch_depth=0, bandwidth_gbps=0.05) as eng:
        _, t = eng.generate(ids, 3)
        need = t["decode_bytes_read"] / 0.05e9
    assert t["decode_io_wait_s"] >= 0.95 * need


@pytest.mark.parametrize("dtype,tol", [("float16", 2e-2), ("int8", 0.15)])
def test_low_precision_storage_stays_close(tiny_dirs, ids, dtype, tol):
    with OffloadEngine(tiny_dirs["float32"]) as e:
        ref = torch.log_softmax(e.logits(ids), -1)
    with OffloadEngine(tiny_dirs[dtype]) as e:
        got = torch.log_softmax(e.logits(ids), -1)
    assert (got - ref).abs().max().item() < tol * ref.abs().max().item()


def test_int8_file_is_smaller(tiny_dirs):
    with OffloadEngine(tiny_dirs["float32"]) as a, OffloadEngine(tiny_dirs["int8"]) as b:
        assert b.block_bytes < a.block_bytes


@pytest.mark.parametrize("kwargs", [{"cache_blocks": -1}, {"cache_blocks": 7}, {"prefetch_depth": -1}, {"policy": "fifo"}])
def test_invalid_arguments(tiny_dirs, kwargs):
    with pytest.raises(ValueError):
        OffloadEngine(tiny_dirs["float32"], **kwargs)


def test_generate_rejects_bad_inputs(tiny_dirs):
    with OffloadEngine(tiny_dirs["float32"]) as eng:
        with pytest.raises(ValueError):
            eng.generate(torch.zeros(2, 0, dtype=torch.long), 3)
        with pytest.raises(ValueError):
            eng.generate(torch.zeros(1, 4, dtype=torch.long), 0)
        with pytest.raises(ValueError):
            eng.generate(torch.zeros(1, 120, dtype=torch.long), 20)  # exceeds n_positions=128


def test_single_token_prompt(tiny_hf, tiny_dirs):
    _, model = tiny_hf
    ids = torch.tensor([[5], [7]])
    with OffloadEngine(tiny_dirs["float32"], cache_blocks=1, prefetch_depth=1) as eng:
        got, _ = eng.generate(ids, 4)
    assert torch.equal(got, hf_greedy(model, ids, 4))


def test_spread_caches_evenly_spaced_blocks(tiny_dirs, ids):
    with OffloadEngine(tiny_dirs["float32"], cache_blocks=3, policy="spread", prefetch_depth=1) as eng:
        _, t = eng.generate(ids, 4)
        assert sorted(eng._cached) == [0, 2, 4]
    assert t["decode_hits"] == 3 * 3
