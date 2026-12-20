"""Which transformer blocks to keep in RAM.

Decoding touches blocks in a fixed cyclic order 0, 1, ..., N-1, 0, 1, ...
That order is the worst case for LRU: when the cache holds C < N blocks, the
block evicted is always the one needed soonest, so the hit rate is exactly 0.
Because the future is known, we can do better:

* ``pin``    - keep the first C blocks forever and stream the rest. For a cyclic
  scan this achieves the optimal hit rate C / N.
* ``spread`` - also a fixed set of C blocks (same optimal hit rate), but evenly
  spaced through the model. Hit rate is identical; latency is not, because the
  prefetcher always has an uncached block coming up to read (see engine.py).
* ``belady`` - Belady's MIN: on a miss with a full cache, evict the block whose
  next use is farthest in the future (or skip caching the new one if *it* is
  the farthest). Optimal for any known sequence; included as the reference.
* ``lru``    - the textbook default, included to show why it fails here.

Policies only decide; buffer ownership is handled by the engine.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Callable, Optional

POLICIES = ("lru", "pin", "spread", "belady")


class CachePolicy:
    """Base class. ``capacity`` is in blocks."""

    def __init__(self, capacity: int):
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        self.capacity = capacity
        self.hits = 0
        self.misses = 0

    def contains(self, key: int) -> bool:
        raise NotImplementedError

    def touch(self, key: int) -> None:
        """Record an access that hit."""

    def admit(self, key: int) -> tuple[bool, Optional[int]]:
        """After a miss on ``key``: returns (cache_it, evicted_key_or_None)."""
        raise NotImplementedError

    def access(self, key: int) -> tuple[bool, bool, Optional[int]]:
        """Convenience for simulation: (hit, admitted, evicted)."""
        if self.contains(key):
            self.hits += 1
            self.touch(key)
            return True, False, None
        self.misses += 1
        admitted, evicted = self.admit(key)
        return False, admitted, evicted

    @property
    def hit_rate(self) -> float:
        n = self.hits + self.misses
        return self.hits / n if n else 0.0


class LRUPolicy(CachePolicy):
    def __init__(self, capacity: int):
        super().__init__(capacity)
        self._od: OrderedDict[int, None] = OrderedDict()

    def contains(self, key):
        return key in self._od

    def touch(self, key):
        self._od.move_to_end(key)

    def admit(self, key):
        if self.capacity == 0:
            return False, None
        evicted = None
        if len(self._od) >= self.capacity:
            evicted, _ = self._od.popitem(last=False)
        self._od[key] = None
        return True, evicted


class PinPolicy(CachePolicy):
    """Admit until full, never evict. With ``allowed`` set, only those keys are admitted."""

    def __init__(self, capacity: int, allowed: Optional[set] = None):
        super().__init__(capacity)
        self._set: set[int] = set()
        self.allowed = allowed

    def contains(self, key):
        return key in self._set

    def admit(self, key):
        if len(self._set) < self.capacity and (self.allowed is None or key in self.allowed):
            self._set.add(key)
            return True, None
        return False, None


def spread_blocks(capacity: int, n_blocks: int) -> set[int]:
    """``capacity`` block indices spaced as evenly as possible over ``range(n_blocks)``."""
    if capacity <= 0:
        return set()
    if capacity >= n_blocks:
        return set(range(n_blocks))
    return {int(i * n_blocks / capacity) for i in range(capacity)}


class BeladyPolicy(CachePolicy):
    """Belady's MIN given ``next_use(key, now) -> distance`` to the next access.

    ``now`` is advanced by the caller via :meth:`tick` once per access.
    """

    def __init__(self, capacity: int, next_use: Callable[[int, int], int]):
        super().__init__(capacity)
        self._set: set[int] = set()
        self.next_use = next_use
        self.now = 0

    def tick(self) -> None:
        self.now += 1

    def contains(self, key):
        return key in self._set

    def admit(self, key):
        if self.capacity == 0:
            return False, None
        if len(self._set) < self.capacity:
            self._set.add(key)
            return True, None
        far = max(self._set, key=lambda k: (self.next_use(k, self.now), k))
        if self.next_use(key, self.now) >= self.next_use(far, self.now):
            return False, None
        self._set.remove(far)
        self._set.add(key)
        return True, far

    def access(self, key):
        out = super().access(key)
        self.tick()
        return out


def cyclic_next_use(n: int) -> Callable[[int, int], int]:
    """Next-use distance for the access sequence 0..n-1 repeated.

    At time ``now`` the block just accessed is ``now % n``; a block k is next
    needed ``(k - now) % n`` steps later, or n steps if it is the current one.
    """
    def f(key: int, now: int) -> int:
        d = (key - now) % n
        return d if d else n
    return f


def make_policy(name: str, capacity: int, n_blocks: int) -> CachePolicy:
    if name == "lru":
        return LRUPolicy(capacity)
    if name == "pin":
        return PinPolicy(capacity)
    if name == "spread":
        return PinPolicy(capacity, spread_blocks(capacity, n_blocks))
    if name == "belady":
        return BeladyPolicy(capacity, cyclic_next_use(n_blocks))
    raise ValueError(f"unknown policy {name!r}; choose from {POLICIES}")


def simulate_cyclic(name: str, capacity: int, n_blocks: int, passes: int) -> float:
    """Hit rate of a policy over ``passes`` cyclic sweeps (cold start included)."""
    p = make_policy(name, capacity, n_blocks)
    for _ in range(passes):
        for k in range(n_blocks):
            p.access(k)
    return p.hit_rate
