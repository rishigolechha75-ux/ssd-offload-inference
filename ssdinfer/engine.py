"""Weight-streaming inference engine.

Per forward pass the engine walks the N blocks in order. For each block it
needs the block's bytes in RAM:

* cache hit  - the block is held in one of the ``cache_blocks`` cache slots;
* prefetched - a background thread already started (or finished) reading it
  into a transient slot while earlier blocks were computing;
* sync miss  - nothing was in flight, so the main thread reads it and waits.

Memory is fixed up front: ``cache_blocks + prefetch_depth + 1`` slots of one
block each, plus the always-resident embeddings and the KV cache. Nothing is
allocated per step.

The I/O thread and torch's compute threads overlap because ``os.preadv`` and
torch kernels both release the GIL.
"""
from __future__ import annotations

import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .cache import make_policy
from .format import load_manifest
from .model import block_forward, tensor_views
from .storage import DiskReader


@dataclass
class Stats:
    """Counters accumulated across forward passes."""

    io_wait_s: float = 0.0
    compute_s: float = 0.0
    hits: int = 0
    prefetched: int = 0
    sync_misses: int = 0
    forwards: int = 0
    step_seconds: list = field(default_factory=list)

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d.pop("step_seconds")
        return d


class OffloadEngine:
    """Run GPT-2 with transformer blocks streamed from ``model_dir``.

    Args:
        model_dir: output of :func:`ssdinfer.format.convert_hf_dir`.
        cache_blocks: how many blocks may stay resident (0..n_layer).
        policy: ``pin``, ``belady`` or ``lru``.
        prefetch_depth: blocks read ahead by the I/O thread (0 = synchronous).
        bypass_cache: bypass the OS page cache (see :mod:`ssdinfer.storage`).
        bandwidth_gbps: optional read-bandwidth cap to emulate slower disks.
    """

    def __init__(self, model_dir, cache_blocks: int = 0, policy: str = "pin", prefetch_depth: int = 2,
                 bypass_cache: bool = True, bandwidth_gbps: float | None = None):
        self.manifest = m = load_manifest(model_dir)
        self.n = m.n_layer
        if not 0 <= cache_blocks <= self.n:
            raise ValueError(f"cache_blocks must be in [0, {self.n}]")
        if prefetch_depth < 0:
            raise ValueError("prefetch_depth must be >= 0")
        self.cfg = m.config
        self.n_head = int(self.cfg["n_head"])
        self.eps = float(self.cfg["layer_norm_epsilon"])
        self.cache_blocks = cache_blocks
        self.prefetch_depth = min(prefetch_depth, self.n - 1) if self.n > 1 else 0
        self.reader = DiskReader(str(Path(model_dir) / "weights.bin"), bypass_cache, bandwidth_gbps)
        self.policy = make_policy(policy, cache_blocks, self.n)
        self.policy_name = policy

        res = m.resident
        self._resident_buf = np.empty(res.nbytes, dtype=np.uint8)
        self.reader.read_into(res.offset, self._resident_buf)
        rv = tensor_views(self._resident_buf, res)
        self.wte, self.wpe = rv["wte.weight"], rv["wpe.weight"]
        self.ln_f_w, self.ln_f_b = rv["ln_f.weight"], rv["ln_f.bias"]

        self.block_bytes = m.layer_bytes
        n_slots = cache_blocks + self.prefetch_depth + 1
        self._slots = [np.empty(self.block_bytes, dtype=np.uint8) for _ in range(n_slots)]
        self._free: list[int] = list(range(n_slots))
        self._cached: dict[int, int] = {}  # block -> slot
        self._inflight: dict[int, tuple[Future, int]] = {}  # block -> (future, slot)
        self._t = 0  # global block-access counter; block index is t % n
        self._last_sched = -1
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ssd-io") if self.prefetch_depth else None
        self.stats = Stats()

    # ------------------------------------------------------------------ memory
    def memory_bytes(self) -> dict:
        """Planned weight memory (KV cache excluded; it depends on batch and length)."""
        return {
            "resident": int(self._resident_buf.nbytes),
            "block_slots": len(self._slots) * self.block_bytes,
            "total_weights_on_disk": self.manifest.resident.nbytes + sum(r.nbytes for r in self.manifest.layers),
        }

    # ------------------------------------------------------------------ io
    def _read(self, block: int, slot: int) -> None:
        r = self.manifest.layers[block]
        self.reader.read_into(r.offset, self._slots[slot][:r.nbytes])

    def _topup(self) -> None:
        """Schedule reads for the next blocks in access order that are not cached."""
        if not self._pool:
            return
        self._last_sched = max(self._last_sched, self._t)
        while len(self._inflight) < self.prefetch_depth and self._last_sched + 1 < self._t + self.n:
            q = self._last_sched + 1
            b = q % self.n
            self._last_sched = q
            if b in self._cached or b in self._inflight:
                continue
            slot = self._free.pop()
            self._inflight[b] = (self._pool.submit(self._read, b, slot), slot)

    def _acquire(self, block: int) -> tuple[int, bool]:
        """Return (slot, hit) with ``block``'s bytes loaded."""
        if self.policy.contains(block):
            self.policy.hits += 1
            self.policy.touch(block)
            self.stats.hits += 1
            slot, hit = self._cached[block], True
        else:
            t0 = time.perf_counter()
            if block in self._inflight:
                fut, slot = self._inflight.pop(block)
                fut.result()
                self.stats.prefetched += 1
            else:
                slot = self._free.pop()
                self._read(block, slot)
                self.stats.sync_misses += 1
            self.stats.io_wait_s += time.perf_counter() - t0
            hit = False
        self._topup()
        return slot, hit

    def _release(self, block: int, slot: int, hit: bool) -> None:
        if not hit:
            self.policy.misses += 1
            admitted, evicted = self.policy.admit(block)
            if evicted is not None:
                self._free.append(self._cached.pop(evicted))
            if admitted:
                self._cached[block] = slot
            else:
                self._free.append(slot)
        if hasattr(self.policy, "tick"):
            self.policy.tick()
        self._t += 1

    # ------------------------------------------------------------------ model
    def new_kv(self, batch: int, max_len: int) -> torch.Tensor:
        C = int(self.cfg["n_embd"])
        return torch.zeros(self.n, 2, batch, self.n_head, max_len, C // self.n_head)

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, kv: torch.Tensor, pos: int, last_only: bool = True) -> torch.Tensor:
        """Run all blocks on ``ids`` (B, T) placed at positions [pos, pos+T). Returns logits."""
        t_step = time.perf_counter()
        T = ids.shape[1]
        if pos + T > int(self.cfg["n_positions"]) or pos + T > kv.shape[4]:
            raise ValueError("sequence longer than the context window or KV cache")
        x = self.wte[ids] + self.wpe[pos:pos + T]
        for b in range(self.n):
            slot, hit = self._acquire(b)
            t0 = time.perf_counter()
            w = tensor_views(self._slots[slot], self.manifest.layers[b])
            x = block_forward(x, w, kv[b, 0], kv[b, 1], pos, self.n_head, self.eps)
            self.stats.compute_s += time.perf_counter() - t0
            self._release(b, slot, hit)
        if last_only:
            x = x[:, -1:]
        x = F.layer_norm(x, (x.shape[-1],), self.ln_f_w, self.ln_f_b, self.eps)
        self.stats.forwards += 1
        self.stats.step_seconds.append(time.perf_counter() - t_step)
        return x @ self.wte.T

    @torch.inference_mode()
    def generate(self, ids: torch.Tensor, max_new_tokens: int) -> tuple[torch.Tensor, dict]:
        """Greedy decoding for a batch of equal-length prompts. Returns (new_tokens, timing)."""
        if ids.dim() != 2 or ids.shape[1] == 0:
            raise ValueError("ids must be a non-empty (batch, length) tensor")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        B, T = ids.shape
        kv = self.new_kv(B, T + max_new_tokens)
        bytes0 = self.reader.bytes_read
        t0 = time.perf_counter()
        nxt = self.forward(ids, kv, 0)[:, -1].argmax(-1, keepdim=True)
        t_prefill = time.perf_counter() - t0
        out = [nxt]
        s0 = dict(self.stats.as_dict())
        bytes1 = self.reader.bytes_read
        t1 = time.perf_counter()
        for i in range(max_new_tokens - 1):
            nxt = self.forward(nxt, kv, T + i)[:, -1].argmax(-1, keepdim=True)
            out.append(nxt)
        t_decode = time.perf_counter() - t1
        steps = max_new_tokens - 1
        s1 = self.stats.as_dict()
        timing = {
            "batch": B, "prompt_len": T, "new_tokens": max_new_tokens,
            "prefill_s": t_prefill, "decode_s": t_decode, "decode_steps": steps,
            "decode_tok_per_s": (B * steps / t_decode) if steps else None,
            "decode_step_ms": (1000 * t_decode / steps) if steps else None,
            "decode_io_wait_s": s1["io_wait_s"] - s0["io_wait_s"],
            "decode_compute_s": s1["compute_s"] - s0["compute_s"],
            "decode_bytes_read": self.reader.bytes_read - bytes1,
            "prefill_bytes_read": bytes1 - bytes0,
            "decode_hits": s1["hits"] - s0["hits"],
            "decode_prefetched": s1["prefetched"] - s0["prefetched"],
            "decode_sync_misses": s1["sync_misses"] - s0["sync_misses"],
        }
        return torch.cat(out, dim=1), timing

    @torch.inference_mode()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        """Full-sequence logits (B, T, V), used for parity checks and perplexity."""
        kv = self.new_kv(ids.shape[0], ids.shape[1])
        return self.forward(ids, kv, 0, last_only=False)

    def close(self) -> None:
        for fut, slot in self._inflight.values():
            fut.result()
            self._free.append(slot)
        self._inflight.clear()
        if self._pool:
            self._pool.shutdown(wait=True)
        self.reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
