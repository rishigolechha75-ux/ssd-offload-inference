"""Uncached positional reads from the weights file.

On a laptop with plenty of RAM the OS page cache would quietly keep the whole
weights file in memory after the first pass, so every "disk" read would really
be a memcpy. To measure real SSD streaming we bypass the cache:

* macOS: ``fcntl(fd, F_NOCACHE, 1)`` makes reads go to the device every time.
* Linux: ``posix_fadvise(..., POSIX_FADV_DONTNEED)`` after each read drops the
  pages we just read (best effort; O_DIRECT would need aligned user buffers).

Important macOS detail: F_NOCACHE stops *new* pages entering the cache, but
reads are still served from pages that are already cached (for example right
after the file was written). :func:`evict_from_page_cache` drops them first and
:func:`page_cache_fraction` checks, via ``mincore``, how much of the file is
cached, so every benchmark can prove it read from the device.

An optional bandwidth cap emulates slower disks (SATA SSD, network volumes).
"""
from __future__ import annotations

import ctypes
import ctypes.util
import mmap
import os
import sys
import threading
import time

import numpy as np

F_NOCACHE = 48  # from <sys/fcntl.h> on Darwin; not exported by Python's fcntl module
CHUNK = 8 << 20


_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
_libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
MS_INVALIDATE = 0x2  # same value on Darwin and Linux


def _with_mapping(path: str, fn):
    size = os.path.getsize(path)
    if size == 0:
        return fn(0, 0)
    fd = os.open(path, os.O_RDONLY)
    try:
        mm = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
        try:
            view = np.frombuffer(mm, dtype=np.uint8)
            try:
                return fn(view.ctypes.data, size)
            finally:
                del view
        finally:
            mm.close()
    finally:
        os.close(fd)


def page_cache_fraction(path: str) -> float:
    """Fraction of the file's pages currently held in the OS page cache (via mincore)."""
    page = os.sysconf("SC_PAGE_SIZE")

    def f(addr, size):
        if size == 0:
            return 0.0
        n = (size + page - 1) // page
        vec = ctypes.create_string_buffer(n)
        if _libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(size), vec) != 0:
            raise OSError(ctypes.get_errno(), "mincore failed")
        return sum(b & 1 for b in vec.raw) / n

    return _with_mapping(path, f)


def evict_from_page_cache(path: str) -> None:
    """Drop the file's pages from the OS page cache (no root needed).

    macOS: msync(MS_INVALIDATE) on a read-only mapping (the approach vmtouch uses).
    Linux: fsync, then posix_fadvise(POSIX_FADV_DONTNEED) (dirty pages are not dropped,
    so a freshly written file must be flushed first). tmpfs cannot evict at all.
    """
    if hasattr(os, "posix_fadvise"):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        return

    def f(addr, size):
        if size and _libc.msync(ctypes.c_void_p(addr), ctypes.c_size_t(size), MS_INVALIDATE) != 0:
            raise OSError(ctypes.get_errno(), "msync failed")

    _with_mapping(path, f)


class DiskReader:
    """Thread-safe reader of byte ranges into caller-provided buffers.

    Args:
        path: file to read.
        bypass_cache: disable/drop the OS page cache for this file.
        bandwidth_gbps: if set, reads are slowed so the effective rate never
            exceeds this many GB/s (10^9 bytes per second).
    """

    def __init__(self, path: str, bypass_cache: bool = True, bandwidth_gbps: float | None = None):
        if bandwidth_gbps is not None and bandwidth_gbps <= 0:
            raise ValueError("bandwidth_gbps must be positive")
        self.path = path
        self.fd = os.open(path, os.O_RDONLY)
        self.size = os.fstat(self.fd).st_size
        self.bypass_cache = bypass_cache
        self.bandwidth = None if bandwidth_gbps is None else bandwidth_gbps * 1e9
        self.cache_mode = "os-cache"
        if bypass_cache:
            if sys.platform == "darwin":
                import fcntl
                fcntl.fcntl(self.fd, F_NOCACHE, 1)
                self.cache_mode = "F_NOCACHE"
            elif hasattr(os, "posix_fadvise"):
                os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)
                self.cache_mode = "fadvise-dontneed"
        self._lock = threading.Lock()
        self.bytes_read = 0
        self.read_seconds = 0.0
        self.reads = 0

    def read_into(self, offset: int, buf) -> int:
        """Fill ``buf`` (any writable buffer) with bytes starting at ``offset``."""
        mv = memoryview(buf).cast("B")
        n = len(mv)
        if offset < 0 or offset + n > self.size:
            raise ValueError(f"read [{offset}, {offset + n}) outside file of {self.size} bytes")
        t0 = time.perf_counter()
        done = 0
        while done < n:
            got = os.preadv(self.fd, [mv[done:min(n, done + CHUNK)]], offset + done)
            if got <= 0:
                raise OSError(f"short read at offset {offset + done}")
            done += got
        if self.bypass_cache and self.cache_mode == "fadvise-dontneed":
            os.posix_fadvise(self.fd, offset, n, os.POSIX_FADV_DONTNEED)
        if self.bandwidth is not None:
            floor = n / self.bandwidth
            spent = time.perf_counter() - t0
            if spent < floor:
                time.sleep(floor - spent)
        dt = time.perf_counter() - t0
        with self._lock:
            self.bytes_read += n
            self.read_seconds += dt
            self.reads += 1
        return n

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def measure_bandwidth(path: str, region_bytes: int, passes: int = 2, bypass_cache: bool = True) -> dict:
    """Sequentially read the file in ``region_bytes`` pieces and report GB/s per pass.

    The page cache is emptied first, so pass 1 of the ``bypass_cache=False`` run is a
    cold read and later passes show the cached (memory-copy) rate.
    """
    out = []
    evict_from_page_cache(path)
    with DiskReader(path, bypass_cache=bypass_cache) as r:
        buf = np.empty(region_bytes, dtype=np.uint8)
        for _ in range(passes):
            t0 = time.perf_counter()
            total = 0
            for off in range(0, r.size - region_bytes + 1, region_bytes):
                total += r.read_into(off, buf)
            out.append(total / (time.perf_counter() - t0) / 1e9)
        mode = r.cache_mode
    return {"cache_mode": mode, "region_bytes": region_bytes, "gbps_per_pass": out}
