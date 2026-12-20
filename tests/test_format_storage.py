import json

import numpy as np
import pytest

from ssdinfer.format import (REGION_ALIGN, STORAGE_DTYPES, convert_state_dict, load_manifest,
                             quantize_int8)
from ssdinfer.storage import DiskReader, measure_bandwidth


def test_regions_are_aligned_and_cover_file(tiny_dirs):
    for dt, d in tiny_dirs.items():
        m = load_manifest(d)
        size = (d / "weights.bin").stat().st_size
        regions = m.layers + [m.resident]
        assert all(r.offset % REGION_ALIGN == 0 and r.nbytes % REGION_ALIGN == 0 for r in regions)
        assert regions[-1].offset + regions[-1].nbytes == size
        assert m.dtype == dt and m.n_layer == 6


def test_tensors_roundtrip_bit_exact(tiny_hf, tiny_dirs):
    _, model = tiny_hf
    d = tiny_dirs["float32"]
    m = load_manifest(d)
    raw = np.fromfile(d / "weights.bin", dtype=np.uint8)
    spec = m.layers[3].tensors["mlp.c_fc.weight"]
    start = m.layers[3].offset + spec.offset
    got = raw[start:start + spec.nbytes].view(np.float32).reshape(spec.shape)
    ref = model.transformer.h[3].mlp.c_fc.weight.detach().numpy()
    assert np.array_equal(got, ref)


def test_quantize_int8_error_bound():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(64, 32)).astype(np.float32)
    w[:, 5] = 0.0  # all-zero column must not divide by zero
    q, s = quantize_int8(w)
    assert q.dtype == np.int8 and s.shape == (32,)
    assert np.all(np.abs(q.astype(np.float32) * s - w) <= s / 2 + 1e-7)
    assert np.all(q[:, 5] == 0)


def test_convert_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError):
        convert_state_dict({}, {"n_layer": 1}, tmp_path, "bfloat16")
    with pytest.raises(KeyError):
        convert_state_dict({}, {"n_layer": 1, "n_head": 1, "n_embd": 4}, tmp_path, "float32")


def test_reader_reads_exact_bytes(tmp_path):
    data = np.random.default_rng(1).integers(0, 255, size=300_000, dtype=np.uint8)
    p = tmp_path / "f.bin"
    data.tofile(p)
    with DiskReader(str(p)) as r:
        buf = np.empty(100_001, dtype=np.uint8)
        r.read_into(12_345, buf)
        assert np.array_equal(buf, data[12_345:112_346])
        with pytest.raises(ValueError):
            r.read_into(250_000, buf)
        assert r.bytes_read == 100_001 and r.reads == 1


def test_reader_validates_bandwidth(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"x" * 10)
    with pytest.raises(ValueError):
        DiskReader(str(p), bandwidth_gbps=0)


def test_measure_bandwidth_runs(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"\0" * (1 << 20))
    out = measure_bandwidth(str(p), 1 << 18, passes=1)
    assert len(out["gbps_per_pass"]) == 1 and out["gbps_per_pass"][0] > 0


def test_eviction_empties_page_cache_and_uncached_reads_do_not_refill(tmp_path):
    import sys

    from ssdinfer.storage import evict_from_page_cache, page_cache_fraction

    p = tmp_path / "big.bin"
    p.write_bytes(np.random.default_rng(2).integers(0, 255, size=8 << 20, dtype=np.uint8).tobytes())
    p.read_bytes()  # a normal read caches the file
    evict_from_page_cache(str(p))
    before = page_cache_fraction(str(p))
    if sys.platform != "darwin" and before > 0.5:
        pytest.skip("this filesystem cannot evict pages (for example tmpfs)")
    assert before < 0.05
    with DiskReader(str(p), bypass_cache=True) as r:
        r.read_into(0, np.empty(8 << 20, dtype=np.uint8))
    # macOS: F_NOCACHE never adds pages; Linux: the reader drops them after each read
    assert page_cache_fraction(str(p)) < 0.05


def test_page_cache_fraction_of_empty_file(tmp_path):
    from ssdinfer.storage import page_cache_fraction

    p = tmp_path / "empty.bin"
    p.write_bytes(b"")
    assert page_cache_fraction(str(p)) == 0.0
