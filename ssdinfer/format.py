"""On-disk weight layout.

A converted model is a directory with two files:

* ``weights.bin``  - one contiguous, page-aligned region per transformer block,
  followed by a region holding the always-resident tensors (embeddings, final norm).
* ``manifest.json`` - model config, storage dtype, and the byte offset, shape and
  dtype of every tensor inside its region.

Keeping each block contiguous means one sequential read fetches everything a
block needs, which is the access pattern SSDs are fastest at.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REGION_ALIGN = 16384  # macOS page size; also a multiple of the 4 KiB Linux page
TENSOR_ALIGN = 64

# Matrices that get stored in the chosen dtype. Everything else stays float32.
MATRIX_NAMES = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
BLOCK_TENSORS = (
    "ln_1.weight", "ln_1.bias",
    "attn.c_attn.weight", "attn.c_attn.bias",
    "attn.c_proj.weight", "attn.c_proj.bias",
    "ln_2.weight", "ln_2.bias",
    "mlp.c_fc.weight", "mlp.c_fc.bias",
    "mlp.c_proj.weight", "mlp.c_proj.bias",
)
RESIDENT_TENSORS = ("wte.weight", "wpe.weight", "ln_f.weight", "ln_f.bias")
STORAGE_DTYPES = ("float32", "float16", "int8")


def _align(n: int, a: int) -> int:
    return (n + a - 1) // a * a


@dataclass
class TensorSpec:
    """Location of one tensor inside its region."""

    offset: int
    shape: tuple
    dtype: str

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape)) * np.dtype(self.dtype).itemsize


@dataclass
class Region:
    """A contiguous byte range of ``weights.bin``."""

    offset: int
    nbytes: int
    tensors: dict = field(default_factory=dict)  # name -> TensorSpec


@dataclass
class Manifest:
    config: dict
    dtype: str
    layers: list  # list[Region]
    resident: Region

    @property
    def n_layer(self) -> int:
        return len(self.layers)

    @property
    def layer_bytes(self) -> int:
        """Bytes of the largest block region (all blocks are the same size for GPT-2)."""
        return max(r.nbytes for r in self.layers)

    def to_json(self) -> dict:
        def reg(r: Region) -> dict:
            return {
                "offset": r.offset,
                "nbytes": r.nbytes,
                "tensors": {k: {"offset": t.offset, "shape": list(t.shape), "dtype": t.dtype} for k, t in r.tensors.items()},
            }
        return {"config": self.config, "dtype": self.dtype, "layers": [reg(r) for r in self.layers], "resident": reg(self.resident)}

    @classmethod
    def from_json(cls, d: dict) -> "Manifest":
        def reg(x: dict) -> Region:
            return Region(x["offset"], x["nbytes"], {k: TensorSpec(t["offset"], tuple(t["shape"]), t["dtype"]) for k, t in x["tensors"].items()})
        return cls(d["config"], d["dtype"], [reg(x) for x in d["layers"]], reg(d["resident"]))


def load_manifest(model_dir: str | os.PathLike) -> Manifest:
    with open(Path(model_dir) / "manifest.json") as f:
        return Manifest.from_json(json.load(f))


def quantize_int8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel int8 quantization.

    GPT-2 stores linear weights as Conv1D with shape (in_features, out_features),
    so the output channel is axis 1 and the scale is one float per column.
    """
    w = w.astype(np.float32)
    amax = np.abs(w).max(axis=0)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    return q, scale


def _encode_block(get, prefix: str, dtype: str) -> list[tuple[str, np.ndarray]]:
    out = []
    for name in BLOCK_TENSORS:
        w = get(prefix + name).astype(np.float32)
        if name in MATRIX_NAMES and dtype == "int8":
            q, s = quantize_int8(w)
            out += [(name, q), (name + ".scale", s)]
        elif name in MATRIX_NAMES and dtype == "float16":
            out.append((name, w.astype(np.float16)))
        else:
            out.append((name, w))
    return out


def _layout(arrays: list[tuple[str, np.ndarray]], base: int) -> Region:
    pos = 0
    tensors = {}
    for name, a in arrays:
        pos = _align(pos, TENSOR_ALIGN)
        tensors[name] = TensorSpec(pos, tuple(a.shape), str(a.dtype))
        pos += a.nbytes
    return Region(base, _align(pos, REGION_ALIGN), tensors)


def convert_state_dict(state: dict, config: dict, out_dir: str | os.PathLike, dtype: str = "float32") -> Manifest:
    """Write ``state`` (name -> numpy array, HF GPT-2 naming) to ``out_dir``.

    Accepts keys with or without the ``transformer.`` prefix.
    """
    if dtype not in STORAGE_DTYPES:
        raise ValueError(f"dtype must be one of {STORAGE_DTYPES}, got {dtype!r}")
    norm = {k[len("transformer."):] if k.startswith("transformer.") else k: v for k, v in state.items()}

    def get(k: str) -> np.ndarray:
        if k not in norm:
            raise KeyError(f"missing tensor {k!r} in checkpoint")
        return np.asarray(norm[k])

    n_layer = int(config["n_layer"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    layers, offset = [], 0
    with open(out / "weights.bin", "wb") as f:
        def write_region(arrays):
            nonlocal offset
            region = _layout(arrays, offset)
            buf = bytearray(region.nbytes)
            for name, a in arrays:
                spec = region.tensors[name]
                buf[spec.offset:spec.offset + a.nbytes] = np.ascontiguousarray(a).tobytes()
            f.write(buf)
            offset += region.nbytes
            return region

        for i in range(n_layer):
            layers.append(write_region(_encode_block(get, f"h.{i}.", dtype)))
        resident = write_region([(n, get(n).astype(np.float32)) for n in RESIDENT_TENSORS])

    keep = ("n_layer", "n_head", "n_embd", "vocab_size", "n_positions", "layer_norm_epsilon")
    cfg = {k: config[k] for k in keep if k in config}
    cfg.setdefault("layer_norm_epsilon", 1e-5)
    m = Manifest(cfg, dtype, layers, resident)
    with open(out / "manifest.json", "w") as f:
        json.dump(m.to_json(), f, indent=1)
    return m


def convert_hf_dir(hf_dir: str | os.PathLike, out_dir: str | os.PathLike, dtype: str = "float32") -> Manifest:
    """Convert a Hugging Face GPT-2 directory (config.json + model.safetensors)."""
    from safetensors.numpy import load_file

    hf_dir = Path(hf_dir)
    with open(hf_dir / "config.json") as f:
        config = json.load(f)
    state = load_file(str(hf_dir / "model.safetensors"))
    return convert_state_dict(state, config, out_dir, dtype)
