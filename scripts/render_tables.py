"""Print the README result tables (Markdown) from reports/results.json."""
from __future__ import annotations

import json
from pathlib import Path

R = json.loads((Path(__file__).resolve().parents[1] / "reports" / "results.json").read_text())


def f(x, d=1):
    return f"{x:.{d}f}"


def gb(x):
    return f"{x / 1e9:.2f}"


def main():
    p = R["parity"]
    print("### Correctness vs Hugging Face transformers (fp32, streamed, 0 blocks cached)\n")
    print(f"- max |logit difference| on 2 x {R['prompt_len']} tokens: {p['max_abs_logit_diff']}")
    print(f"- greedy tokens identical: {p['greedy_tokens_equal']}/{p['greedy_tokens_total']} ({p['sequences_identical']}/{p['prompts']} sequences)\n")

    d = R["disk"]
    print("### Disk\n")
    print(f"- uncached sequential read ({d['uncached']['cache_mode']}), 3 passes: " + ", ".join(f(x, 2) for x in d["uncached"]["gbps_per_pass"]) + " GB/s")
    print(f"- page cache allowed, 3 passes (first is cold): " + ", ".join(f(x, 2) for x in d["os_cache"]["gbps_per_pass"]) + " GB/s\n")

    print("### Decode latency vs RAM budget (batch 1, first-C pinning, median of 6 repeats over 2 passes)\n")
    print("| storage | blocks cached | prefetch | weight RAM (MB) | peak RSS (MB) | ms/token | tok/s | io wait share | max() model ms | pipeline model ms |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(R["grid"], key=lambda r: (r["config"]["dtype"] != "float32", r["config"]["cache_blocks"], r["config"]["prefetch_depth"])):
        c, mem = r["config"], r["memory_plan"]
        print(f"| {c['dtype']} | {c['cache_blocks']}/36 | {c['prefetch_depth']} | {f((mem['resident'] + mem['block_slots']) / 1e6, 0)} | "
              f"{f(r['peak_rss_bytes'] / 1e6, 0)} | {f(r['decode_step_ms'])} | {f(r['decode_tok_per_s'], 2)} | {f(100 * r['io_wait_share'], 0)}% | "
              f"{f(r['model_step_ms'])} | {f(r['pipeline_step_ms'])} |")
    errs = {k: [abs(r[k]) for r in R["grid"]] for k in ("model_error_pct", "pipeline_error_pct")}
    print(f"\nCompute-only step time (median of all fully resident repeats): fp32 {f(R['compute_step_ms']['float32'])} ms, int8 {f(R['compute_step_ms']['int8'])} ms.")
    print(f"Mean absolute error over the 20 grid rows: max() model {f(sum(errs['model_error_pct']) / len(errs['model_error_pct']))}%, "
          f"pipeline model {f(sum(errs['pipeline_error_pct']) / len(errs['pipeline_error_pct']))}%.")
    print(f"Cache size at which prefetched streaming becomes compute-bound (max() model): fp32 {R['compute_bound_cache_blocks']['float32']}/36 blocks, int8 {R['compute_bound_cache_blocks']['int8']}/36 blocks.\n")

    print("### Where the pinned blocks sit (prefetch 2, median of 3 repeats)\n")
    print("| storage | blocks cached | first-C (pin) ms | evenly spaced (spread) ms | pipeline model pin / spread ms |")
    print("|---|---|---|---|---|")
    pl = {}
    for r in R["placement"]:
        pl.setdefault((r["config"]["dtype"], r["config"]["cache_blocks"]), {})[r["config"]["policy"]] = r
    for (dt, c), d in pl.items():
        print(f"| {dt} | {c}/36 | {f(d['pin']['decode_step_ms'])} | {f(d['spread']['decode_step_ms'])} | {f(d['pin']['pipeline_step_ms'])} / {f(d['spread']['pipeline_step_ms'])} |")

    print("\n### Prefetch depth (int8, 9/36 blocks cached)\n")
    print("| depth | extra RAM (MB) | pin ms | spread ms | pipeline model pin / spread ms |")
    print("|---|---|---|---|---|")
    dd = {}
    for r in R["prefetch_depth"]:
        dd.setdefault(r["config"]["prefetch_depth"], {})[r["config"]["policy"]] = r
    for d, x in sorted(dd.items()):
        print(f"| {d} | {f(d * x['pin']['block_bytes'] / 1e6, 0)} | {f(x['pin']['decode_step_ms'])} | {f(x['spread']['decode_step_ms'])} | "
              f"{f(x['pin']['pipeline_step_ms'])} / {f(x['spread']['pipeline_step_ms'])} |")

    print("\n### Cache policy (fp32, 18/36 blocks cached, prefetch 2)\n")
    print("| policy | ms/token | decode hits | decode bytes read (GB) | sync misses |")
    print("|---|---|---|---|---|")
    for r in R["policies"]:
        print(f"| {r['config']['policy']} | {f(r['decode_step_ms'])} | {r['decode_hits']} | {gb(r['decode_bytes_read'])} | {r['decode_sync_misses']} |")
    print("\n### Batch scaling (fp32, prefetch 2)\n")
    print("| batch | streamed tok/s | resident tok/s | streamed / resident |")
    print("|---|---|---|---|")
    bs = {}
    for r in R["batch_scaling"]:
        bs.setdefault(r["batch"], {})[r["mode"]] = r["decode_tok_per_s"]
    for b in sorted(bs):
        s, res = bs[b]["stream"], bs[b]["resident"]
        print(f"| {b} | {f(s, 2)} | {f(res, 2)} | {f(s / res, 2)} |")

    print("\n### Emulated 1 GB/s disk (0 blocks cached, single run)\n")
    print("| storage | prefetch | ms/token | io wait share |")
    print("|---|---|---|---|")
    for r in R["slow_disk"]:
        print(f"| {r['config']['dtype']} | {r['config']['prefetch_depth']} | {f(r['decode_step_ms'])} | {f(100 * r['decode_io_wait_s'] / r['decode_s'], 0)}% |")

    pp = R["perplexity"]
    print(f"\n### Quality cost of int8 storage (WikiText-2 test, {pp['float32']['tokens_scored']} tokens, {pp['float32']['windows']} x {pp['float32']['window']} windows)\n")
    print(f"- fp32 perplexity {f(pp['float32']['ppl'], 3)}, int8 perplexity {f(pp['int8']['ppl'], 3)}")
    cached = max(max(r["page_cache_fraction_before"], r["page_cache_fraction_after"]) for k in ("grid", "placement", "prefetch_depth", "policies", "batch_scaling", "slow_disk") for r in R[k])
    print(f"\nLargest page-cache residency of the weights file seen before or after any timed run: {f(100 * cached, 2)}%.")


if __name__ == "__main__":
    main()
