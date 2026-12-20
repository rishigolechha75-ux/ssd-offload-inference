# ssd-offload-inference

Run a language model under a RAM budget smaller than its weights by streaming
transformer blocks from the SSD while the CPU computes. Built from scratch in
Python and PyTorch for GPT-2 large (774M parameters, 36 blocks): a
page-aligned block format, uncached reads with verified page-cache eviction, a
prefetching I/O thread, a fixed-memory block cache with optimal policies for
cyclic access, optional int8 storage, and two cost models checked against
measurements.

The same idea is behind llama.cpp's mmap loading, FlexGen, DeepSpeed
ZeRO-Inference, Apple's "LLM in a flash" and recent engines that split a model
across GPU, RAM and SSD. This repository is a small, fully measured version.

## Key results

Measured on an Apple M5 laptop (16 GB RAM, internal SSD, on battery with
normal background load), CPU only with torch's default 4 threads, greedy
decoding of 64-token WikiText-2 prompts. Every number below comes from
`reports/results.json` (written by `scripts/run_benchmarks.py`, about 12
minutes); the tables are printed by `scripts/render_tables.py`.

Findings in brief:

- **Exact.** Streamed fp32 output is bit-identical to Hugging Face
  `transformers`: logit difference 0.0, 128/128 greedy tokens equal.
- **Streaming the whole model is disk-bound.** With 0 of 36 blocks in RAM and
  prefetch, fp32 runs at 423.8 ms/token with 768 MB peak RSS, against 45.0
  ms/token and 3,365 MB when fully resident. The disk delivers 6.74 GB/s, and
  2.83 GB per token needs 420 ms, so the measurement sits on the disk limit.
- **int8 storage is the biggest lever when disk-bound.** It reads 4x fewer
  bytes: streamed int8 with prefetch is 117.5 ms/token at 643 MB peak RSS,
  3.6x faster than streamed fp32. WikiText-2 perplexity goes from 20.071 to
  20.091. Fully resident, int8 is *slower* than fp32 (80.6 vs 45.0 ms)
  because it is dequantized on every use.
- **LRU is the wrong policy.** With half the model cached, LRU gets 0 hits
  and reads as many bytes as no cache at all (421.8 ms vs 219.8 ms for
  pinning).
- **Where the pinned blocks sit matters, not just how many.** Every fixed set
  of C blocks has the optimal hit rate C/N. But pinning the *first* C blocks
  leaves the I/O thread idle while the CPU computes them, because the prefetch
  window is only 2 blocks deep. Spacing the pinned blocks evenly
  (`--policy spread`) fixes this: int8 with 9/36 blocks cached drops from
  105.1 to 91.1 ms/token, and fp32 with 27/36 from 123.2 to 106.9 ms. With
  first-C pinning, getting the same effect needs a prefetch depth of 8 (158 MB
  of extra buffers).
- **Batching amortizes reads.** At batch 64, fully streamed fp32 reaches 151.40
  tok/s, 0.49 of the fully resident rate, against 0.09 at batch 1.
- **The cost models predict well.** `max(compute, io)` has a mean absolute
  error of 8.1% over the 20 grid configurations. A discrete-event replay of the
  engine's prefetch window brings that to 5.8% and predicts the placement
  effect. Both underestimate synchronous (no-prefetch) fp32 by 10-20%,
  because they leave out per-read latency and compute slowing down on freshly
  read memory.

#### Correctness vs Hugging Face transformers (fp32, streamed, 0 blocks cached)

- max |logit difference| on 2 x 64 tokens: 0.0
- greedy tokens identical: 128/128 (4/4 sequences)

#### Disk

- uncached sequential read (F_NOCACHE), 3 passes: 6.69, 6.74, 6.74 GB/s
- page cache allowed, 3 passes (first is cold): 6.58, 16.46, 16.19 GB/s

#### Decode latency vs RAM budget (batch 1, first-C pinning, median of 6 repeats over 2 passes)

| storage | blocks cached | prefetch | weight RAM (MB) | peak RSS (MB) | ms/token | tok/s | io wait share | max() model ms | pipeline model ms |
|---|---|---|---|---|---|---|---|---|---|
| float32 | 0/36 | 0 | 341 | 609 | 528.3 | 1.89 | 78% | 465.4 | 465.4 |
| float32 | 0/36 | 2 | 499 | 768 | 423.8 | 2.36 | 57% | 420.4 | 420.4 |
| float32 | 9/36 | 0 | 1050 | 1317 | 414.5 | 2.41 | 76% | 360.3 | 360.3 |
| float32 | 9/36 | 2 | 1207 | 1475 | 319.6 | 3.13 | 53% | 315.3 | 315.3 |
| float32 | 18/36 | 0 | 1758 | 2026 | 305.2 | 3.28 | 68% | 255.2 | 255.2 |
| float32 | 18/36 | 2 | 1916 | 2183 | 214.2 | 4.67 | 49% | 210.2 | 210.6 |
| float32 | 27/36 | 0 | 2467 | 2736 | 166.6 | 6.00 | 60% | 150.1 | 150.1 |
| float32 | 27/36 | 2 | 2624 | 2894 | 117.6 | 8.50 | 31% | 105.1 | 116.7 |
| float32 | 36/36 | 0 | 3175 | 3365 | 45.0 | 22.22 | 0% | 45.0 | 45.0 |
| float32 | 36/36 | 2 | 3333 | 3366 | 44.7 | 22.38 | 0% | 45.0 | 45.0 |
| int8 | 0/36 | 0 | 282 | 603 | 196.9 | 5.08 | 58% | 187.0 | 187.0 |
| int8 | 0/36 | 2 | 322 | 643 | 117.5 | 8.51 | 23% | 105.6 | 105.6 |
| int8 | 9/36 | 0 | 460 | 782 | 164.9 | 6.06 | 50% | 160.6 | 160.6 |
| int8 | 9/36 | 2 | 500 | 824 | 104.6 | 9.56 | 14% | 81.4 | 96.0 |
| int8 | 18/36 | 0 | 638 | 960 | 140.0 | 7.14 | 38% | 134.2 | 134.2 |
| int8 | 18/36 | 2 | 678 | 1000 | 97.2 | 10.29 | 9% | 81.4 | 89.9 |
| int8 | 27/36 | 0 | 816 | 1137 | 110.6 | 9.04 | 26% | 107.8 | 107.8 |
| int8 | 27/36 | 2 | 856 | 1177 | 88.4 | 11.32 | 6% | 81.4 | 83.8 |
| int8 | 36/36 | 0 | 994 | 1297 | 80.6 | 12.41 | 0% | 81.4 | 81.4 |
| int8 | 36/36 | 2 | 1034 | 1298 | 83.0 | 12.04 | 0% | 81.4 | 81.4 |

Compute-only step time (median of all fully resident repeats): fp32 45.0 ms, int8 81.4 ms.
Mean absolute error over the 20 grid rows: max() model 8.1%, pipeline model 5.8%.
Cache size at which prefetched streaming becomes compute-bound (max() model): fp32 33/36 blocks, int8 9/36 blocks.

#### Where the pinned blocks sit (prefetch 2, median of 3 repeats)

| storage | blocks cached | first-C (pin) ms | evenly spaced (spread) ms | pipeline model pin / spread ms |
|---|---|---|---|---|
| float32 | 9/36 | 318.4 | 321.1 | 315.3 / 315.3 |
| float32 | 18/36 | 219.3 | 216.5 | 210.6 / 210.2 |
| float32 | 27/36 | 123.2 | 106.9 | 116.7 / 105.1 |
| int8 | 9/36 | 105.1 | 91.1 | 96.0 / 81.4 |
| int8 | 18/36 | 94.6 | 90.1 | 89.9 / 81.4 |
| int8 | 27/36 | 88.3 | 82.9 | 83.8 / 81.4 |

#### Prefetch depth (int8, 9/36 blocks cached)

| depth | extra RAM (MB) | pin ms | spread ms | pipeline model pin / spread ms |
|---|---|---|---|---|
| 1 | 20 | 108.9 | 102.0 | 98.9 / 93.5 |
| 2 | 40 | 105.6 | 90.7 | 96.0 / 81.4 |
| 4 | 79 | 98.6 | 90.9 | 90.1 / 81.4 |
| 8 | 158 | 86.8 | 90.9 | 81.4 / 81.4 |

#### Cache policy (fp32, 18/36 blocks cached, prefetch 2)

| policy | ms/token | decode hits | decode bytes read (GB) | sync misses |
|---|---|---|---|---|
| pin | 219.8 | 144 | 11.34 | 0 |
| spread | 216.5 | 144 | 11.18 | 0 |
| belady | 217.3 | 144 | 11.34 | 0 |
| lru | 421.8 | 0 | 22.67 | 0 |

#### Batch scaling (fp32, prefetch 2)

| batch | streamed tok/s | resident tok/s | streamed / resident |
|---|---|---|---|
| 1 | 2.19 | 24.33 | 0.09 |
| 4 | 9.47 | 35.22 | 0.27 |
| 16 | 37.91 | 140.10 | 0.27 |
| 64 | 151.40 | 310.81 | 0.49 |

#### Emulated 1 GB/s disk (0 blocks cached, single run)

| storage | prefetch | ms/token | io wait share |
|---|---|---|---|
| float32 | 0 | 3193.4 | 94% |
| float32 | 2 | 2962.0 | 89% |
| int8 | 0 | 1021.3 | 83% |
| int8 | 2 | 831.9 | 73% |

#### Quality cost of int8 storage (WikiText-2 test, 16368 tokens, 16 x 1024 windows)

- fp32 perplexity 20.071, int8 perplexity 20.091

Largest page-cache residency of the weights file seen before or after any timed run: 0.00%.

Notes: "weight RAM" is the engine's planned block buffers plus resident
embeddings; peak RSS also includes the KV cache, Python and torch. The
`spread` row of the policy table reads 2 fewer blocks during decode because
reads that complete before the decode timer starts are counted in prefill.
The slow-disk rows are single runs.

![latency vs cache](reports/latency_vs_cache.png)

![batch scaling](reports/batch_scaling.png)

## Architecture

```mermaid
flowchart LR
    HF[HF safetensors] -->|convert once| F[format.py<br/>one 16 KiB-aligned region per block<br/>fp32 / fp16 / int8]
    F --> W[(weights.bin<br/>+ manifest.json)]
    W -->|preadv, page cache bypassed| IO[I/O thread<br/>prefetch window = depth]
    W -->|sync read on a miss| M
    IO --> S[fixed block slots<br/>cache + depth + 1]
    S --> M[main thread<br/>block_forward with zero-copy views]
    P[cache policy<br/>pin / spread / belady / lru] --> S
    M -->|release| P
    M --> L[logits, greedy token]
```

Per token the main thread walks blocks 0..35. For each block it takes the
bytes from a cache slot (hit), from the I/O thread (prefetched) or reads them
itself (sync miss), runs the block, and hands the slot back to the cache
policy. The I/O thread keeps up to `depth` upcoming uncached blocks in flight.
`os.preadv` and torch kernels both release the GIL, so reads and compute
overlap. All block buffers are allocated once at start-up.

## How it works

- **Block format** (`ssdinfer/format.py`): each transformer block's 12 tensors
  are packed into one contiguous, 16 KiB-aligned region, so one sequential read
  fetches a block. Optional int8 (symmetric, per output channel) or fp16 for
  the four large matrices; norms and biases stay fp32.
- **Uncached reads** (`ssdinfer/storage.py`): `F_NOCACHE` on macOS,
  `posix_fadvise(DONTNEED)` on Linux. Because macOS still serves reads from
  pages that are *already* cached, each benchmark first evicts the file
  (`msync(MS_INVALIDATE)`) and checks residency with `mincore` before and after
  the run. An optional bandwidth cap emulates slower disks.
- **Cache policies** (`ssdinfer/cache.py`): decoding visits blocks cyclically.
  LRU gets zero hits on that pattern. `pin` keeps the first C blocks, `spread`
  keeps C evenly spaced blocks, `belady` is Belady's MIN. All three reach the
  optimal hit rate C/N, but placement changes latency because of the bounded
  prefetch window.
- **Engine** (`ssdinfer/engine.py`): slot ownership (cache, in flight, in
  use), the prefetch window, timing counters, `generate` and `logits`.
- **Cost models** (`ssdinfer/costmodel.py`): `max(compute, io)` with prefetch
  and `compute + io` without, plus `pipeline_step_s`, a discrete-event replay
  of the engine's exact prefetch logic, which also captures window stalls.

## Tech stack

Python 3.11, PyTorch 2.15 (CPU), NumPy, safetensors, Hugging Face
`transformers` (parity reference, tokenizer) and `datasets` (WikiText-2),
matplotlib, pytest, GitHub Actions.

## Setup, run, test

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # or the default wheel on macOS
pip install -r requirements.txt

# convert GPT-2 large (downloads about 3.2 GB from the Hugging Face Hub)
python -m ssdinfer convert --hf openai-community/gpt2-large --out models/gpt2-large-int8 --dtype int8

# generate with 9 of 36 blocks in RAM, evenly spaced, 2 blocks of prefetch
python -m ssdinfer generate --model models/gpt2-large-int8 --prompt "Solid state drives" \
    --cache-blocks 9 --policy spread --prefetch 2 --max-new-tokens 40

python -m ssdinfer disk-bench --model models/gpt2-large-int8
python -m ssdinfer plan --model models/gpt2-large-int8 --ram-mb 700 --disk-gbps 6.8 --compute-ms 80
python -m ssdinfer simulate --blocks 36 --cache 18

# tests (tiny random GPT-2, no downloads)
python -m pytest

# full benchmark (about 12 minutes on the machine above, after the model download), then print the tables
python scripts/run_benchmarks.py --hf-dir "$(python -c 'from huggingface_hub import snapshot_download as s; print(s("openai-community/gpt2-large", allow_patterns=["*.json","model.safetensors","*.txt"]))')"
python scripts/render_tables.py
```

## Project structure

```
ssdinfer/
  format.py      block-aligned weight file, int8/fp16 encoding, manifest
  storage.py     uncached preadv reader, page-cache eviction, mincore check, bandwidth cap
  cache.py       pin / spread / belady / lru policies and a cyclic simulator
  model.py       GPT-2 block forward over zero-copy buffer views
  engine.py      slots, prefetch window, timing, generate / logits
  costmodel.py   max() model and pipeline replay model
  bench.py       one configuration per fresh process
  __main__.py    CLI
scripts/
  run_benchmarks.py   the full evaluation -> reports/results.json + charts
  render_tables.py    README tables from results.json
tests/                pytest suite (format, storage, cache, engine parity, cost model, CLI)
reports/              results.json, charts, benchmark log
```

## Data and licenses

- Model: GPT-2 large, `openai-community/gpt2-large` on the Hugging Face Hub,
  MIT license. Downloaded at runtime, never committed.
- Prompts and perplexity text: WikiText-2 (raw) test split,
  `Salesforce/wikitext`, CC BY-SA 3.0. Downloaded at runtime.

## Limitations

- CPU only and one laptop. The numbers depend heavily on the SSD (6.8 GB/s
  here) and on background load: the machine was on battery with other
  processes running, so repeats vary by roughly 10-30%. Medians of pooled
  repeats are reported; every individual repeat is in `results.json`.
- GPT-2 large is small enough to fit in RAM; the RAM budget is imposed by the
  engine to study the regime that matters for larger models.
- Batches must be equal-length prompts (no padding masks or continuous
  batching).
- int8 is dequantized to fp32 on every use; there is no int8 GEMM kernel, so
  int8 only pays off when the disk is the bottleneck.
- One I/O thread with 8 MiB reads. A quick probe with several threads did not
  beat one sequential stream reliably on this SSD, so it was left out.
- Linux uses `posix_fadvise` rather than `O_DIRECT`, which is best effort.
