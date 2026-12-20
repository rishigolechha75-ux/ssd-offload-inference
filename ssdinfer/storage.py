"""Uncached positional reads from the weights file.

On a laptop with plenty of RAM the OS page cache would quietly keep the whole
weights file in memory after the first pass, so every "disk" read would really
be a memcpy. To measure real SSD streaming we bypass the cache:

* macOS: ``fcntl(fd, F_NOCACHE, 1)`` makes reads go to the device every time.
* Linux: ``posix_fadvise(..., POSIX_FADV_DONTNEED)`` after each read drops the
  pages we just read (best effort; O_DIRECT would need aligned user buffers).

An optional bandwidth cap emulates slower disks (SATA SSD, network volumes).
"""
from __future__ import annotations

import os
import sys
import threading
import time

F_NOCACHE = 48  # from <sys/fcntl.h> on Darwin; not exported by Python's fcntl module
CHUNK = 8 << 20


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
    """Sequentially read the file in ``region_bytes`` pieces and report GB/s per pass."""
    import numpy as np

    out = []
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
