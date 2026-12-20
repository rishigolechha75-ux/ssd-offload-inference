"""Command-line interface.

    python -m ssdinfer convert   --hf openai-community/gpt2-large --out models/gpt2-large-int8 --dtype int8
    python -m ssdinfer generate  --model models/gpt2-large-int8 --tokenizer openai-community/gpt2-large \
                                 --prompt "The SSD" --cache-blocks 12 --max-new-tokens 40
    python -m ssdinfer disk-bench --model models/gpt2-large-float32
    python -m ssdinfer plan      --model models/gpt2-large-float32 --ram-mb 1500
    python -m ssdinfer simulate  --blocks 36 --cache 18
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _resolve_hf(name: str) -> Path:
    if os.path.isdir(name):
        return Path(name)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name, allow_patterns=["config.json", "model.safetensors", "tokenizer*", "vocab.json", "merges.txt"]))


def cmd_convert(a):
    from .format import convert_hf_dir

    m = convert_hf_dir(_resolve_hf(a.hf), a.out, a.dtype)
    print(json.dumps({"out": str(a.out), "dtype": m.dtype, "blocks": m.n_layer, "block_mb": round(m.layer_bytes / 1e6, 2),
                      "resident_mb": round(m.resident.nbytes / 1e6, 2)}))


def cmd_generate(a):
    import torch
    from transformers import AutoTokenizer

    from .engine import OffloadEngine

    tok = AutoTokenizer.from_pretrained(_resolve_hf(a.tokenizer))
    ids = torch.tensor([tok(a.prompt)["input_ids"]])
    with OffloadEngine(a.model, cache_blocks=a.cache_blocks, policy=a.policy, prefetch_depth=a.prefetch,
                       bypass_cache=not a.os_cache, bandwidth_gbps=a.bandwidth_gbps) as eng:
        out, timing = eng.generate(ids, a.max_new_tokens)
        mem = eng.memory_bytes()
    print(a.prompt + tok.decode(out[0]))
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in {**timing, **mem}.items()}), file=sys.stderr)


def cmd_disk_bench(a):
    from .format import load_manifest
    from .storage import measure_bandwidth

    m = load_manifest(a.model)
    path = str(Path(a.model) / "weights.bin")
    print(json.dumps({"uncached": measure_bandwidth(path, m.layer_bytes, a.passes),
                      "os_cache": measure_bandwidth(path, m.layer_bytes, a.passes, bypass_cache=False)}, indent=1))


def cmd_plan(a):
    """How many blocks fit in a RAM budget, and the expected step time."""
    from .costmodel import predict_step_s
    from .format import load_manifest

    m = load_manifest(a.model)
    weights_budget = a.ram_mb * 1e6 - m.resident.nbytes - (a.prefetch + 1) * m.layer_bytes
    cache = max(0, min(m.n_layer, int(weights_budget // m.layer_bytes)))
    out = {"cache_blocks": cache, "of": m.n_layer, "block_mb": round(m.layer_bytes / 1e6, 2)}
    if a.disk_gbps and a.compute_ms:
        out["predicted_step_ms"] = round(1000 * predict_step_s(m.n_layer, cache, m.layer_bytes, a.disk_gbps,
                                                                a.compute_ms / 1000, a.prefetch > 0), 1)
    print(json.dumps(out))


def cmd_simulate(a):
    from .cache import POLICIES, simulate_cyclic

    print(json.dumps({p: round(simulate_cyclic(p, a.cache, a.blocks, a.passes), 4) for p in POLICIES}))


def main(argv=None):
    from .cache import POLICIES

    ap = argparse.ArgumentParser(prog="ssdinfer", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("convert", help="convert a Hugging Face GPT-2 checkpoint")
    p.add_argument("--hf", required=True, help="hub id or local directory")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--dtype", default="float32", choices=["float32", "float16", "int8"])
    p.set_defaults(fn=cmd_convert)

    p = sub.add_parser("generate", help="greedy generation with streamed weights")
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default="openai-community/gpt2-large")
    p.add_argument("--prompt", required=True)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--cache-blocks", type=int, default=0)
    p.add_argument("--policy", default="spread", choices=list(POLICIES))
    p.add_argument("--prefetch", type=int, default=2)
    p.add_argument("--bandwidth-gbps", type=float, default=None, help="emulate a slower disk")
    p.add_argument("--os-cache", action="store_true", help="allow the OS page cache (not a real SSD measurement)")
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("disk-bench", help="sequential read bandwidth, uncached vs page cache")
    p.add_argument("--model", required=True)
    p.add_argument("--passes", type=int, default=3)
    p.set_defaults(fn=cmd_disk_bench)

    p = sub.add_parser("plan", help="blocks that fit a RAM budget and predicted latency")
    p.add_argument("--model", required=True)
    p.add_argument("--ram-mb", type=float, required=True)
    p.add_argument("--prefetch", type=int, default=2)
    p.add_argument("--disk-gbps", type=float)
    p.add_argument("--compute-ms", type=float, help="fully resident decode step time")
    p.set_defaults(fn=cmd_plan)

    p = sub.add_parser("simulate", help="cache hit rates for a cyclic block sweep")
    p.add_argument("--blocks", type=int, default=36)
    p.add_argument("--cache", type=int, default=18)
    p.add_argument("--passes", type=int, default=100)
    p.set_defaults(fn=cmd_simulate)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
