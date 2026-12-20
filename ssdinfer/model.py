"""GPT-2 forward pass written against raw weight buffers.

The math matches Hugging Face's GPT2LMHeadModel (pre-LayerNorm blocks, tanh
GELU, tied input/output embeddings). Weights are zero-copy torch views over
the bytes the engine read from disk; float16 and int8 matrices are converted
on the fly.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .format import Region

_TORCH_DTYPES = {"float32": torch.float32, "float16": torch.float16, "int8": torch.int8}


def tensor_views(buf: np.ndarray, region: Region) -> dict[str, torch.Tensor]:
    """Map every tensor of ``region`` to a torch view of ``buf`` (no copy)."""
    out = {}
    for name, spec in region.tensors.items():
        count = int(np.prod(spec.shape))
        t = torch.frombuffer(buf, dtype=_TORCH_DTYPES[spec.dtype], count=count, offset=spec.offset)
        out[name] = t.view(*spec.shape)
    return out


def linear(x: torch.Tensor, w: dict, name: str) -> torch.Tensor:
    """x @ W + b for a Conv1D-layout weight in any storage dtype."""
    W = w[name]
    b = w[name.replace(".weight", ".bias")]
    if W.dtype == torch.int8:
        # per-output-column scale commutes with the matmul: x @ (Q * s) == (x @ Q) * s
        return torch.addcmul(b, x @ W.to(torch.float32), w[name + ".scale"])
    if W.dtype != torch.float32:
        W = W.to(torch.float32)
    return torch.addmm(b, x.reshape(-1, x.shape[-1]), W).view(*x.shape[:-1], W.shape[1])


def block_forward(x: torch.Tensor, w: dict, k_cache: torch.Tensor, v_cache: torch.Tensor,
                  pos: int, n_head: int, eps: float) -> torch.Tensor:
    """One transformer block. Updates the KV cache in place for positions [pos, pos+T)."""
    B, T, C = x.shape
    D = C // n_head
    h = F.layer_norm(x, (C,), w["ln_1.weight"], w["ln_1.bias"], eps)
    qkv = linear(h, w, "attn.c_attn.weight")
    q, k, v = qkv.split(C, dim=2)
    q = q.view(B, T, n_head, D).transpose(1, 2)
    k_cache[:, :, pos:pos + T] = k.view(B, T, n_head, D).transpose(1, 2)
    v_cache[:, :, pos:pos + T] = v.view(B, T, n_head, D).transpose(1, 2)
    K = k_cache[:, :, :pos + T]
    V = v_cache[:, :, :pos + T]
    if T == 1:
        a = F.scaled_dot_product_attention(q, K, V)
    elif pos == 0:
        a = F.scaled_dot_product_attention(q, K, V, is_causal=True)
    else:  # chunk appended after an existing prefix
        i = torch.arange(T).unsqueeze(1) + pos
        j = torch.arange(pos + T).unsqueeze(0)
        a = F.scaled_dot_product_attention(q, K, V, attn_mask=j <= i)
    a = a.transpose(1, 2).reshape(B, T, C)
    x = x + linear(a, w, "attn.c_proj.weight")
    h = F.layer_norm(x, (C,), w["ln_2.weight"], w["ln_2.bias"], eps)
    h = F.gelu(linear(h, w, "mlp.c_fc.weight"), approximate="tanh")
    return x + linear(h, w, "mlp.c_proj.weight")

