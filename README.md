# ssd-offload-inference

Runs a language model that doesn't fit in the memory you're willing to give it, by reading its
layers from the SSD as they're needed.

GPT-2 large needs about 3.4 GB of RAM to run normally. Here it runs in 768 MB, or 643 MB with
smaller weights. A model is a stack of layers used one after another (36 for this one), so only a
few have to be in memory at any moment. While the CPU works on one, a second thread is already
reading the next.

It's slower, of course. What I wanted to find out was how much slower, and what actually helps.

## Results

Apple M5 laptop with 16 GB of RAM, CPU only.

| | Peak memory | Time per token |
|---|---|---|
| Everything in RAM | 3,365 MB | 45.0 ms |
| Everything from SSD | 768 MB | 423.8 ms |
| Everything from SSD, 8-bit weights | 643 MB | 117.5 ms |
| 8-bit weights, 9 of 36 layers kept in RAM | 824 MB | about 91 to 105 ms |

The output is the same as Hugging Face `transformers`: with full-precision weights the scores
match exactly, and so did all 128 generated tokens I compared.

![latency vs cache](reports/latency_vs_cache.png)

**The disk is the limit.** Each token means reading 2.83 GB, and at the 6.74 GB/s this SSD manages
that takes 420 ms. I measured 424.

**Smaller weights help most.** 8-bit weights mean a quarter of the reading for nearly the same
quality (perplexity 20.09 instead of 20.07). But if everything already fits in RAM they make it
slower, 81 ms against 45, because they have to be converted back each time.

**The usual caching rule is useless here.** Keeping the most recently used layers sounds sensible,
but layers are used in a loop, so each one is thrown out just before it's needed again. With room
for half the model it never got a single hit. Just picking 18 layers and keeping them took the
time per token from 422 ms to 220 ms.

**Which layers you keep matters.** I started by keeping the first few. That leaves the disk idle
while they run, and then the CPU waits for the rest. Spreading the kept layers out evenly took one
setup from 105 ms to 91 ms with the same memory.

**Batches soften the cost.** With 64 prompts at once, reading from disk reaches about half the
speed of having everything in RAM. With one prompt it's under a tenth.

![batch scaling](reports/batch_scaling.png)

There are also two small formulas in `ssdinfer/costmodel.py` that predict the time per token from
disk and CPU speed. The simpler one is off by 8.1% on average and the more detailed one by 5.8%.

All the runs are in `reports/results.json`, and `python scripts/render_tables.py` prints them as
tables.

## Try it

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # on macOS, the normal wheel is fine
pip install -r requirements.txt

# downloads about 3.2 GB
python -m ssdinfer convert --hf openai-community/gpt2-large --out models/gpt2-large-int8 --dtype int8

python -m ssdinfer generate --model models/gpt2-large-int8 --prompt "Solid state drives" \
    --cache-blocks 9 --policy spread --prefetch 2 --max-new-tokens 40
```

`python -m ssdinfer disk-bench --model models/gpt2-large-int8` measures your own SSD, and
`python -m ssdinfer plan --model models/gpt2-large-int8 --ram-mb 700 --disk-gbps 6.8 --compute-ms 80`
suggests settings for a memory budget.

The tests use a tiny random model and download nothing:

```bash
python -m pytest
```

The full benchmark takes about 12 minutes:

```bash
python scripts/run_benchmarks.py --hf-dir "$(python -c 'from huggingface_hub import snapshot_download as s; print(s("openai-community/gpt2-large", allow_patterns=["*.json","model.safetensors","*.txt"]))')"
```

## A note on measuring this

The operating system quietly keeps recently read files in memory, so a careless benchmark ends up
timing RAM. Reading the file twice the normal way gave 6.6 GB/s and then 16.5. Before each run the
benchmark pushes the weights out of that cache and asks the system whether any are left. The answer
was 0% every time.

## Limits

- One laptop, running on battery with other things open. Repeats differ by 10 to 30%, so I report
  medians.
- GPT-2 large would fit in 16 GB anyway. The memory limit is set by the program, to study what
  happens with models that don't fit.
- CPU only, and all prompts in a batch must be the same length.
- On Linux it asks the system to drop cached pages, which isn't guaranteed.

The model is GPT-2 large (MIT) and the test text is WikiText-2 (CC BY-SA 3.0). Both are downloaded,
not included. The main loop is in `ssdinfer/engine.py`, and [WALKTHROUGH.md](WALKTHROUGH.md)
covers the design.

MIT licensed.
