"""Full benchmark: parity, disk bandwidth, cache/prefetch/dtype grid, cache policies,
batch scaling, an emulated slow disk, cost-model validation and int8 perplexity.

Writes reports/results.json and charts in reports/. Every timing configuration
runs in its own subprocess (see ssdinfer.bench).

Usage:
    python scripts/run_benchmarks.py --hf-dir <gpt2-large snapshot> [--quick]
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ssdinfer.cache import spread_blocks  # noqa: E402
from ssdinfer.costmodel import min_cache_for_compute_bound, pipeline_step_s, predict_step_s  # noqa: E402
from ssdinfer.engine import OffloadEngine  # noqa: E402
from ssdinfer.format import convert_hf_dir, load_manifest  # noqa: E402
from ssdinfer.storage import measure_bandwidth  # noqa: E402

REPORTS = ROOT / "reports"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def wikitext_ids(tokenizer, split: str) -> list[int]:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return tokenizer("\n\n".join(ds["text"]))["input_ids"]


def bench(cfg: dict) -> dict:
    out = subprocess.run([sys.executable, "-m", "ssdinfer.bench", json.dumps(cfg)], cwd=ROOT,
                         capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(out.stderr)
    r = json.loads(out.stdout)
    r.pop("tokens")
    r["config"].pop("prompt_ids", None)
    return r


def parity(hf_dir: Path, fp32_dir: Path, prompts: list[list[int]], new_tokens: int) -> dict:
    from transformers import GPT2LMHeadModel

    ids = torch.tensor(prompts)
    model = GPT2LMHeadModel.from_pretrained(hf_dir, torch_dtype=torch.float32).eval()
    with torch.no_grad():
        ref_logits = model(ids[:2]).logits
        ref = model.generate(ids, max_new_tokens=new_tokens, do_sample=False, pad_token_id=50256,
                             attention_mask=torch.ones_like(ids))[:, ids.shape[1]:]
    del model
    gc.collect()
    with OffloadEngine(fp32_dir, cache_blocks=0, prefetch_depth=2) as eng:
        got_logits = eng.logits(ids[:2])
        got, _ = eng.generate(ids, new_tokens)
    return {
        "prompts": len(prompts), "new_tokens": new_tokens,
        "max_abs_logit_diff": float((got_logits - ref_logits).abs().max()),
        "greedy_tokens_equal": int((got == ref).sum()), "greedy_tokens_total": int(ref.numel()),
        "sequences_identical": int((got == ref).all(dim=1).sum()),
    }


def perplexity(model_dir: Path, ids: list[int], window: int, n_windows: int) -> dict:
    nll, count = 0.0, 0
    with OffloadEngine(model_dir, cache_blocks=load_manifest(model_dir).n_layer, prefetch_depth=0) as eng:
        for w in range(n_windows):
            x = torch.tensor(ids[w * window:(w + 1) * window]).unsqueeze(0)
            logits = eng.logits(x)[0, :-1]
            nll += torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="sum").item()
            count += window - 1
    return {"windows": n_windows, "window": window, "tokens_scored": count, "ppl": math.exp(nll / count)}


def charts(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C = {"teal": "#008C84", "orange": "#D2601A", "blue": "#3F63B5", "olive": "#8A8F00", "ink": "#2B2B2B", "grid": "#E4E4E4"}
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9A9A9A",
                         "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.8, "font.size": 10,
                         "axes.titleweight": "bold", "axes.titlesize": 11})

    # 1. step time vs cache size, measured and modelled
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    series = [("float32", 2, C["teal"], "fp32 + prefetch"), ("float32", 0, C["orange"], "fp32 sync"),
              ("int8", 2, C["blue"], "int8 + prefetch"), ("int8", 0, C["olive"], "int8 sync")]
    for dt, pf, col, lab in series:
        rows = sorted([r for r in res["grid"] if r["config"]["dtype"] == dt and r["config"]["prefetch_depth"] == pf],
                      key=lambda r: r["config"]["cache_blocks"])
        x = [r["config"]["cache_blocks"] for r in rows]
        ax.plot(x, [r["decode_step_ms"] for r in rows], color=col, lw=2, marker="o", ms=6, label=lab)
        ax.plot(x, [r["pipeline_step_ms"] for r in rows], color=col, lw=1.2, ls="--", alpha=0.8)
    ax.set_xlabel("blocks kept in RAM (of 36)")
    ax.set_ylabel("decode ms / token (batch 1)")
    ax.set_title("GPT-2 large decode latency vs RAM budget (dashed = pipeline model)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / "latency_vs_cache.png", dpi=150)
    plt.close(fig)

    # 2. batch scaling
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for mode, col, lab in [("stream", C["teal"], "streamed (0 blocks cached)"), ("resident", C["orange"], "fully resident")]:
        rows = sorted([r for r in res["batch_scaling"] if r["mode"] == mode], key=lambda r: r["batch"])
        ax.plot([r["batch"] for r in rows], [r["decode_tok_per_s"] for r in rows], color=col, lw=2, marker="o", ms=6, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("batch size")
    ax.set_ylabel("decode tokens / s")
    ax.set_title("Batching amortises each block read across sequences")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / "batch_scaling.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True, type=Path)
    ap.add_argument("--models", default=ROOT / "models", type=Path)
    ap.add_argument("--quick", action="store_true", help="fewer configs, for a smoke run")
    args = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.hf_dir)
    dirs = {}
    for dt in ("float32", "int8"):
        d = args.models / f"gpt2-large-{dt}"
        if not (d / "manifest.json").exists():
            log("converting", dt)
            convert_hf_dir(args.hf_dir, d, dt)
        dirs[dt] = d
    test_ids = wikitext_ids(tok, "test")
    prompt_len = 64
    prompts = [test_ids[i * 997:i * 997 + prompt_len] for i in range(64)]
    res = {"machine": {"platform": platform.platform(), "processor": platform.processor(),
                       "torch": torch.__version__, "torch_threads": torch.get_num_threads()},
           "model": "openai-community/gpt2-large (774M params, 36 blocks)", "prompt_len": prompt_len}

    log("parity")
    res["parity"] = parity(args.hf_dir, dirs["float32"], prompts[:4], 32)
    log(res["parity"])

    fp32 = load_manifest(dirs["float32"])
    log("disk bandwidth")
    res["disk"] = {"uncached": measure_bandwidth(str(dirs["float32"] / "weights.bin"), fp32.layer_bytes, passes=3),
                   "os_cache": measure_bandwidth(str(dirs["float32"] / "weights.bin"), fp32.layer_bytes, passes=3, bypass_cache=False)}
    disk_gbps = float(np.median(res["disk"]["uncached"]["gbps_per_pass"]))
    res["disk"]["model_gbps"] = disk_gbps
    log(res["disk"])

    base = {"prompt_len": prompt_len, "new_tokens": 9, "repeats": 3, "prompt_ids": prompts}
    caches = [0, 9, 18, 27, 36] if not args.quick else [0, 36]
    configs = [(dt, c, pf) for dt in ("float32", "int8") for c in caches for pf in (0, 2)]
    runs: dict = {}
    # two passes, the second in reverse order, so slow drifts in background load
    # hit every configuration roughly equally; repeats are pooled per configuration
    for pass_no, order in enumerate((configs, configs[::-1])):
        for dt, c, pf in order:
            r = bench({**base, "model_dir": str(dirs[dt]), "dtype": dt, "cache_blocks": c, "prefetch_depth": pf, "batch": 1})
            log("pass", pass_no + 1, dt, c, pf, round(r["decode_step_ms"], 1), "ms")
            runs.setdefault((dt, c, pf), []).append(r)
    grid = []
    for key in configs:
        rs = runs[key]
        row = dict(rs[0])
        pooled = sorted(x for r in rs for x in r["repeat_step_ms"])
        row["repeat_step_ms"] = pooled
        row["decode_step_ms"] = float(np.median(pooled))
        row["decode_tok_per_s"] = 1000.0 / row["decode_step_ms"]
        row["io_wait_share"] = float(np.mean([r["decode_io_wait_s"] / r["decode_s"] for r in rs]))
        row["peak_rss_bytes"] = max(r["peak_rss_bytes"] for r in rs)
        row["page_cache_fraction_before"] = max(r["page_cache_fraction_before"] for r in rs)
        row["page_cache_fraction_after"] = max(r["page_cache_fraction_after"] for r in rs)
        grid.append(row)

    # compute-only step time: every repeat of the fully resident runs (no disk reads at all)
    compute_s = {}
    for dt in ("float32", "int8"):
        pooled = [x for r in grid if r["config"]["dtype"] == dt and r["config"]["cache_blocks"] == 36 for x in r["repeat_step_ms"]]
        compute_s[dt] = float(np.median(pooled)) / 1000
    res["compute_step_ms"] = {dt: 1000 * v for dt, v in compute_s.items()}

    def models(row):
        c = row["config"]
        comp, bb = compute_s[c["dtype"]], row["block_bytes"]
        pf = c["prefetch_depth"]
        cached = spread_blocks(c["cache_blocks"], 36) if c.get("policy") == "spread" else range(c["cache_blocks"])
        if c.get("policy") == "lru":
            cached = []
        row["model_step_ms"] = 1000 * predict_step_s(36, len(cached), bb, disk_gbps, comp, pf > 0)
        row["pipeline_step_ms"] = 1000 * pipeline_step_s(cached, 36, comp / 36, bb / (disk_gbps * 1e9), pf)
        row["model_error_pct"] = 100 * (row["decode_step_ms"] - row["model_step_ms"]) / row["model_step_ms"]
        row["pipeline_error_pct"] = 100 * (row["decode_step_ms"] - row["pipeline_step_ms"]) / row["pipeline_step_ms"]

    for row in grid:
        models(row)
    for dt in ("float32", "int8"):
        bb = [r for r in grid if r["config"]["dtype"] == dt][0]["block_bytes"]
        res.setdefault("compute_bound_cache_blocks", {})[dt] = min_cache_for_compute_bound(36, bb, disk_gbps, compute_s[dt])
    res["grid"] = grid

    log("placement")
    res["placement"] = []
    for dt in ("float32", "int8"):
        for c in ([9, 18, 27] if not args.quick else [18]):
            for pol in ("pin", "spread"):
                r = bench({**base, "model_dir": str(dirs[dt]), "dtype": dt, "cache_blocks": c, "prefetch_depth": 2, "policy": pol, "batch": 1})
                models(r)
                log(dt, c, pol, round(r["decode_step_ms"], 1), "model", round(r["pipeline_step_ms"], 1))
                res["placement"].append(r)

    log("prefetch depth")
    res["prefetch_depth"] = []
    for d in ([1, 2, 4, 8] if not args.quick else [1, 4]):
        for pol in ("pin", "spread"):
            r = bench({**base, "model_dir": str(dirs["int8"]), "dtype": "int8", "cache_blocks": 9, "prefetch_depth": d, "policy": pol, "batch": 1})
            models(r)
            log("depth", d, pol, round(r["decode_step_ms"], 1), "model", round(r["pipeline_step_ms"], 1))
            res["prefetch_depth"].append(r)

    log("policies")
    res["policies"] = []
    for pol in ("pin", "spread", "belady", "lru"):
        r = bench({**base, "model_dir": str(dirs["float32"]), "dtype": "float32", "cache_blocks": 18, "prefetch_depth": 2, "policy": pol, "batch": 1})
        models(r)
        log(pol, round(r["decode_step_ms"], 1))
        res["policies"].append(r)

    log("batch scaling")
    res["batch_scaling"] = []
    for b in ([1, 4, 16, 64] if not args.quick else [1, 4]):
        for mode, c in (("stream", 0), ("resident", 36)):
            r = bench({**base, "model_dir": str(dirs["float32"]), "dtype": "float32", "cache_blocks": c, "prefetch_depth": 2,
                       "batch": b, "new_tokens": 9})
            r["mode"] = mode
            log(mode, b, round(r["decode_tok_per_s"], 2), "tok/s")
            res["batch_scaling"].append(r)

    log("emulated slow disk")
    res["slow_disk"] = []
    for dt in ("float32", "int8"):
        for pf in (0, 2):
            r = bench({**base, "model_dir": str(dirs[dt]), "dtype": dt, "cache_blocks": 0, "prefetch_depth": pf, "batch": 1,
                       "bandwidth_gbps": 1.0, "new_tokens": 6, "repeats": 1})
            log("slow", dt, pf, round(r["decode_step_ms"], 1))
            res["slow_disk"].append(r)

    log("perplexity")
    n_win = 16 if not args.quick else 2
    res["perplexity"] = {dt: perplexity(dirs[dt], test_ids, 1024, n_win) for dt in ("float32", "int8")}
    log(res["perplexity"])

    with open(REPORTS / "results.json", "w") as f:
        json.dump(res, f, indent=1)
    charts(res)
    log("done")


if __name__ == "__main__":
    main()
