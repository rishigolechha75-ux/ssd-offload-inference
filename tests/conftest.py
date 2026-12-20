import json

import numpy as np
import pytest
import torch


@pytest.fixture(scope="session")
def tiny_hf(tmp_path_factory):
    """A randomly initialised 6-block GPT-2 saved in Hugging Face format."""
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    cfg = GPT2Config(n_layer=6, n_head=4, n_embd=64, vocab_size=211, n_positions=128)
    model = GPT2LMHeadModel(cfg).eval()
    d = tmp_path_factory.mktemp("tiny_hf")
    model.save_pretrained(d, safe_serialization=True)
    return d, model


@pytest.fixture(scope="session")
def tiny_dirs(tiny_hf, tmp_path_factory):
    """Converted copies of the tiny model in every storage dtype."""
    from ssdinfer.format import convert_hf_dir

    hf_dir, _ = tiny_hf
    out = {}
    for dt in ("float32", "float16", "int8"):
        d = tmp_path_factory.mktemp(f"tiny_{dt}")
        convert_hf_dir(hf_dir, d, dt)
        out[dt] = d
    return out


@pytest.fixture
def ids():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 211, (3, 12), generator=g)
