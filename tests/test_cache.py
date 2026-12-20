import pytest

from ssdinfer.cache import (BeladyPolicy, LRUPolicy, PinPolicy, cyclic_next_use, make_policy,
                            simulate_cyclic, spread_blocks)


def test_lru_gets_zero_hits_on_a_cycle_larger_than_the_cache():
    assert simulate_cyclic("lru", 35, 36, 10) == 0.0


def test_pin_reaches_c_over_n_in_steady_state():
    # 10 passes: the first pass is all cold misses
    hr = simulate_cyclic("pin", 9, 36, 10)
    assert hr == pytest.approx(9 * 9 / 360)


@pytest.mark.parametrize("c", [0, 1, 5, 18, 35])
def test_belady_is_never_worse_than_pin_or_lru(c):
    b = simulate_cyclic("belady", c, 36, 6)
    assert b >= simulate_cyclic("pin", c, 36, 6) - 1e-12
    assert b >= simulate_cyclic("lru", c, 36, 6) - 1e-12


def test_full_cache_hits_everything_after_warmup():
    for name in ("lru", "pin", "belady"):
        assert simulate_cyclic(name, 8, 8, 5) == pytest.approx(4 / 5)


def test_zero_capacity_never_caches():
    for p in (LRUPolicy(0), PinPolicy(0), BeladyPolicy(0, cyclic_next_use(4))):
        for k in [0, 1, 2, 3, 0, 1]:
            hit, admitted, evicted = p.access(k)
            assert not hit and not admitted and evicted is None


def test_lru_evicts_least_recent():
    p = LRUPolicy(2)
    p.access(1); p.access(2); p.access(1)
    _, _, ev = p.access(3)
    assert ev == 2


def test_belady_on_a_non_cyclic_sequence():
    seq = [1, 2, 3, 1, 2, 4, 1, 2, 3]
    future = {i: k for i, k in enumerate(seq)}

    def next_use(key, now):
        for t in range(now + 1, len(seq)):
            if future[t] == key:
                return t - now
        return 10 ** 9

    p = BeladyPolicy(2, next_use)
    hits = sum(p.access(k)[0] for k in seq)
    assert hits == 4  # 1 and 2 stay cached after the first two misses


def test_cyclic_next_use():
    f = cyclic_next_use(5)
    assert f(3, 0) == 3 and f(0, 0) == 5 and f(0, 4) == 1


def test_unknown_policy_and_negative_capacity():
    with pytest.raises(ValueError):
        make_policy("mru", 1, 4)
    with pytest.raises(ValueError):
        LRUPolicy(-1)


@pytest.mark.parametrize("c", [1, 7, 18, 30])
def test_spread_has_the_same_hit_rate_as_pin(c):
    assert simulate_cyclic("spread", c, 36, 8) == pytest.approx(simulate_cyclic("pin", c, 36, 8))


def test_spread_blocks():
    assert spread_blocks(0, 10) == set()
    assert spread_blocks(4, 36) == {0, 9, 18, 27}
    assert spread_blocks(36, 36) == set(range(36))
    assert spread_blocks(50, 36) == set(range(36))
    assert len(spread_blocks(35, 36)) == 35
