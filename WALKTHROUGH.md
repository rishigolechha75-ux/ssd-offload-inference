# Walkthrough

This document is for learning the project well enough to explain every design
choice. Measured numbers live in `README.md` and `reports/results.json`; this
file explains what they mean.

## 1. The problem

A language model's weights must be in memory while it runs. GPT-2 large is
3.1 GB in float32, a 7B model is 14 GB in fp16, and a 70B model is 140 GB.
When the weights do not fit in RAM (or GPU memory), the usual answers are a
smaller model, quantization, or more hardware. A fourth option, used by
llama.cpp's mmap loading, FlexGen, DeepSpeed ZeRO-Inference, Apple's
"LLM in a flash" paper and several recent "split the model across GPU, RAM and
SSD" engines, is to **keep the weights on disk and stream them in as they are
needed**.

Decoding is a good fit because it touches the transformer blocks in a fixed
order: block 0, block 1, ..., block N-1, then the same again for the next token.
The order is known in advance, so reads can be scheduled ahead of time, and the
question becomes an engineering one:

* how fast can a token be produced when only part of the model fits in RAM;
* which blocks should stay resident;
* how much does overlapping disk reads with computation help;
* how much does storing weights in fewer bytes help.

This project builds such an engine from scratch for GPT-2 large on a laptop SSD
and measures every one of those questions.

## 2. Architecture and data flow

```
convert (once)                                   generate (every token)
--------------                                   ----------------------
HF safetensors                                   token ids
   |                                                |
   v                                                v
format.py: one contiguous, 16 KiB-aligned      embeddings (always resident)
region per block (+ int8/fp16 option)               |
   |                                                v
   v                                     for block b = 0 .. N-1:
weights.bin + manifest.json  ----------->    engine._acquire(b)
                                               |- cache hit?      -> cached slot
                                               |- prefetched?     -> wait for I/O thread
                                               '- otherwise       -> synchronous read
                                             model.block_forward(x, views of slot)
                                             engine._release(b): policy decides keep/evict
                                             engine._topup(): schedule next reads
                                                |
                                                v
                                         final LayerNorm, logits, argmax
```

Two threads do the work. The main thread runs torch kernels; one I/O thread
runs `os.preadv` calls. Both release Python's GIL, so they genuinely overlap.

Memory is fixed at start-up: `cache_blocks + prefetch_depth + 1` buffers of one
block each. A buffer is either owned by the cache, being filled by the I/O
thread, or being computed on. The test `test_slot_accounting_is_conserved`
checks that no buffer is ever lost or double-used.

## 3. File-by-file tour

| File | What it does |
|---|---|
| `ssdinfer/format.py` | Converts a Hugging Face GPT-2 checkpoint into `weights.bin` + `manifest.json`. Each block is one contiguous region aligned to 16 KiB (macOS page size), tensors inside aligned to 64 bytes. Optional per-output-channel int8 quantization (`quantize_int8`) or fp16 for the four big matrices of each block. |
| `ssdinfer/storage.py` | `DiskReader`: positional reads into pre-allocated buffers with the OS page cache bypassed (`F_NOCACHE` on macOS, `posix_fadvise` on Linux), plus an optional bandwidth cap to emulate slower disks. `evict_from_page_cache` and `page_cache_fraction` (via `mincore`) prove that timed runs really read from the device. |
| `ssdinfer/cache.py` | Cache policies: `pin` (first C blocks), `spread` (C evenly spaced blocks), `belady`, `lru`, and a simulator for hit rates on a cyclic sweep. |
| `ssdinfer/model.py` | The GPT-2 block forward pass written against raw buffers: zero-copy `torch.frombuffer` views, fp16/int8 conversion on the fly, KV cache update, scaled-dot-product attention. |
| `ssdinfer/engine.py` | `OffloadEngine`: slot management, the prefetch window, cache bookkeeping, timing counters, `generate` and `logits`. |
| `ssdinfer/costmodel.py` | The two-resource model `max(compute, io)` with prefetch and `compute + io` without, plus `pipeline_step_s`, a discrete-event replay of the engine's prefetch window. |
| `ssdinfer/bench.py` | Runs one configuration in a fresh process: evicts the file from the page cache, warms up, runs 3 repeats, records the median repeat, peak RSS and page-cache residency. |
| `ssdinfer/__main__.py` | CLI: `convert`, `generate`, `disk-bench`, `plan`, `simulate`. |
| `scripts/run_benchmarks.py` | The whole evaluation: parity, disk bandwidth, grid, policies, batch scaling, slow disk, perplexity, charts. |
| `scripts/render_tables.py` | Prints the README tables from `reports/results.json` so the README cannot drift from the data. |
| `tests/` | 89 tests: format round-trips, reader correctness, eviction, cache policies, exact greedy parity with transformers for 36 engine configurations (3 cache sizes x 4 policies x 3 prefetch depths), slot conservation, byte accounting, bandwidth cap, both cost models, CLI. They use a tiny random GPT-2 so CI needs no downloads. |

## 4. Key design decisions and trade-offs

**One contiguous region per block.** A block needs 12 tensors. Reading them as
12 small reads would add per-request overhead; one large sequential read is
what SSDs do best. Alternative: mmap the original safetensors file and let the
kernel page it in (llama.cpp's approach). That is simpler but gives no control
over what stays resident, no prefetch ordering, and timing that depends on the
kernel's readahead heuristics.

**Explicit reads instead of mmap.** `preadv` into our own buffers makes the
memory budget exact (we own every byte) and lets us choose what stays cached.
The cost is one memory copy from the kernel, which at 6-7 GB/s is not the
bottleneck.

**Bypassing the page cache, and proving it.** On a 16 GB laptop the OS would
happily cache the whole 2.8 GB weights file, and every "disk read" would be a
memory copy. A first benchmark run on this project hit exactly that: fp32
streaming reported 211 ms per token, which is faster than the SSD can deliver
the bytes (about 425 ms). The cause was that macOS `F_NOCACHE` stops new pages
being cached but still serves pages that are already cached. The fix evicts
the file (`msync(MS_INVALIDATE)`, the trick `vmtouch` uses) before each run and
checks residency with `mincore`; the README reports the largest residency seen.

**Pin instead of LRU.** On a cyclic access pattern with a cache smaller than
the cycle, LRU always evicts the block that is needed soonest and gets a hit
rate of exactly zero. Pinning the first C blocks gives hit rate C/N, which is
optimal: Belady's MIN algorithm, which is provably optimal for any known
sequence, makes the same choice. The policy benchmark shows LRU at 18/36 blocks
reading as many bytes per token as having no cache at all.

**Where the pinned blocks sit.** This was found from the data, not planned.
int8 with 9 blocks pinned showed only a little I/O wait in total, yet ran
about 25 ms per token slower than the max() model predicted. A per-step
profile showed the time going into waiting at the start of the streamed
section. The reason: with the first 9 blocks pinned, the CPU spends a stretch
computing cached blocks while the I/O thread, allowed only 2 blocks ahead,
fills its window and then idles. All 27 reads are then squeezed into the
second part of the step. Any fixed set of C blocks has the same hit rate, so
pinning evenly spaced blocks costs nothing in hits and gives the I/O thread
work at every point in the step. The alternative fix is a deeper window, which
costs one block of RAM per extra slot: first-C pinning needed depth 8 (158 MB
for int8) to match what spreading achieves at depth 2.

**Two cost models.** `max(compute, io)` is the roofline-style bound and is
easy to reason about. It cannot see window stalls, so a second model replays
the engine's exact acquire / top-up logic as a discrete-event simulation with
one disk and one CPU. It is still a model: it assumes every block takes the
same compute time and leaves out per-read latency and the slower compute on
freshly read memory, which is why both models underestimate the synchronous
(no-prefetch) runs.

**A single I/O thread and a small prefetch window.** One sequential stream
already reaches the SSD's sequential bandwidth in the bandwidth test. A deeper
window only helps if compute per block varies a lot; two blocks ahead is enough
to hide the latency of starting each read.

**int8 storage, dequantized per use.** Storing the matrices as int8 cuts the
bytes per token by 4x. The per-column scale commutes with the matmul
(`x @ (Q*s) == (x @ Q) * s`), so the scale is applied to the output. The int8
to float conversion costs CPU time on every use, which is why fully resident
int8 is slower than fully resident fp32: the trade only pays off when disk is
the bottleneck.

**Fixed-size batches of equal-length prompts.** This keeps the engine focused
on weight movement. A production server would add padding masks or continuous
batching (see the `paged-inference-engine` project for that side).

## 5. How the evaluation works and how to read it

1. **Parity.** The engine's logits and greedy tokens are compared with
   `transformers`' GPT2LMHeadModel on real WikiText-2 prompts. Exact equality
   means the streaming machinery changed nothing about the math.
2. **Disk bandwidth.** Sequential reads of the weights file in block-sized
   pieces, uncached, and again with the page cache allowed (pass 1 is cold,
   passes 2-3 show memory-copy speed). This is the number the cost model uses.
3. **Grid.** For fp32 and int8, cache sizes 0, 9, 18, 27, 36 blocks, with and
   without prefetch, batch 1. Each configuration runs in a fresh process after
   evicting the file from the page cache, with a warm-up and 3 repeats. Read
   the "io wait share" column: near 100% means the disk is the bottleneck, near
   0% means compute is.
4. **Cost model.** Compute time comes from the fully resident run; I/O time is
   bytes streamed / measured bandwidth. The dashed lines in the chart are the
   prediction. Where measurement and model disagree, the README says why.
5. **Policies and placement.** pin vs spread vs Belady vs LRU at half the
   model cached, then first-C vs evenly spaced pinning at 9, 18 and 27 blocks,
   then prefetch depth 1-8 for both placements. Compare each measurement with
   the pipeline model column: the model predicts which placement wins before
   you run it.
6. **Batch scaling.** One block read serves every sequence in the batch, so
   streaming cost per token falls as 1/batch while compute per token falls much
   more slowly. The streamed/resident ratio approaching 1 is the point where
   streaming is free.
7. **Slow disk.** A 1 GB/s cap emulates a SATA SSD or network volume, where
   fp32 vs int8 storage matters most.
8. **Perplexity.** WikiText-2 test perplexity for fp32 and int8 storage, to put
   a quality price on the 4x I/O saving.

## 6. Likely interview questions

1. **Why is decoding with streamed weights I/O bound at batch 1?**
   Each token needs every weight once. At batch 1 the compute per byte of
   weights is tiny (about 2 FLOPs per parameter), so a CPU finishes the math
   faster than an SSD delivers the bytes.

2. **Why does LRU fail here, and what is optimal?**
   The access order is cyclic. With capacity C < N, the least recently used
   block is always the next one needed, so every access misses. Belady's MIN
   (evict the block used farthest in the future) is optimal; for a cycle it
   means keeping a fixed set, so pinning the first C blocks achieves C/N.

3. **How does prefetching change the step time?**
   Without it disk and CPU take turns: compute + io. With it they overlap and
   the slower resource sets the pace: max(compute, io). The benefit is largest
   when the two are similar in size (int8 here: 196.9 to 117.5 ms with nothing
   cached).

4. **If every fixed set of C pinned blocks has the same hit rate, why does
   placement change latency?**
   The prefetch window is bounded. While the CPU computes a run of cached
   blocks the I/O thread can only fill the window and then waits, so disk time
   is lost. Evenly spaced pinned blocks keep an uncached block always coming
   up, so the disk is busy the whole step.

5. **How do you know you measured the SSD and not RAM?**
   Uncached reads (`F_NOCACHE`/`fadvise`), explicit eviction before each run,
   and a `mincore` residency check before and after every timed run.

6. **What does batching buy?**
   One block read is shared by all sequences in the batch, so bytes per token
   fall as 1/batch. Throughput rises almost linearly until compute becomes the
   bottleneck. FlexGen's whole design is built on this.

7. **Why int8 and not int4?**
   int8 per-channel is nearly lossless for GPT-2 (see the perplexity numbers)
   and simple to dequantize. int4 halves bytes again but needs group-wise scales
   and has a visible quality cost; the `lowbit-quant` project covers that side.

8. **Why is fully resident int8 slower than fully resident fp32 on CPU?**
   Every use converts int8 to fp32 before the matmul. With no disk to save,
   that conversion is pure overhead. A real int8 GEMM kernel would remove it.

9. **How is the memory budget enforced?**
   All block buffers are allocated once: cache slots plus prefetch slots plus
   one working slot. Nothing is allocated per step; the slot-conservation test
   checks the invariant.

10. **What would change on a GPU?**
    Reads go disk to pinned host memory to GPU over PCIe, so there are two
    transfers to overlap (CUDA streams), and GPU compute is so fast that
    streaming is I/O bound up to much larger batches.

11. **How does this relate to mmap-based loading?**
    mmap lets the kernel fault pages in lazily. It is simple and shares the
    page cache across processes, but gives no control over residency or read
    order, and under memory pressure the kernel's choices can thrash.

12. **What does the cost model miss?**
    Startup bubbles (the first block of each step cannot be prefetched across
    a pipeline drain), slower compute on freshly read memory that is not in CPU
    caches, memory-bandwidth contention between the copy and the matmul, and
    background load on the machine.

13. **How would you pick the cache size for a given RAM budget?**
    Subtract resident tensors, KV cache and working slots from the budget,
    divide by block size. The `plan` CLI command does this and predicts the
    step time. Beyond the compute-bound point extra cache does not help.

14. **How would you extend this to mixture-of-experts models?**
    Expert access is data-dependent, not cyclic, so prediction moves from
    "next block" to "which experts will the router pick"; caching becomes a
    real policy problem where LRU or frequency-based policies can win.

15. **What are the correctness risks in a prefetching engine?**
    Reusing a buffer that is still being written or computed on, and reading
    a block that was assumed cached but got evicted. The slot ownership rules
    and the 36-configuration parity tests cover both.

## 7. Concepts to study further

- FlexGen: high-throughput generative inference with a single GPU (Sheng et al., 2023): https://arxiv.org/abs/2303.06865
- LLM in a flash: efficient LLM inference with limited memory (Alizadeh et al., 2023): https://arxiv.org/abs/2312.11514
- DeepSpeed ZeRO-Inference: https://www.deepspeed.ai/2022/09/09/zero-inference.html
- Belady, A study of replacement algorithms for a virtual-storage computer (1966): https://doi.org/10.1147/sj.52.0078
- Roofline model (Williams, Waterman, Patterson, 2009): https://doi.org/10.1145/1498765.1498785
- GPT-2 paper, Language Models are Unsupervised Multitask Learners: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- LLM.int8() (Dettmers et al., 2022), for outlier-aware int8: https://arxiv.org/abs/2208.07339
- macOS `fcntl(2)` man page (F_NOCACHE) and Linux `posix_fadvise(2)`, `mincore(2)`
- vmtouch, the page-cache inspection tool whose eviction approach is used here: https://github.com/hoytech/vmtouch
