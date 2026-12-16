"""Thread-parallel versions of the numpy sorts and lookups used on large determinant lists.

numpy releases the GIL in sort / argsort / searchsorted / take and in most ufuncs, so splitting
the work into chunks on a thread pool scales with the cores. Results are identical to the serial
numpy calls they replace (argsort(..., stable=True) == np.argsort(..., kind="stable")).

SBD_PY_THREADS sets the number of threads (default: the CPUs this process may run on). Arrays
shorter than SERIAL_BELOW go to numpy directly.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SERIAL_BELOW = 1 << 22


def n_threads() -> int:
    raw = os.environ.get("SBD_PY_THREADS", "").strip()
    if raw:
        return max(int(raw), 1)
    try:
        return max(len(os.sched_getaffinity(0)), 1)
    except AttributeError:
        return max(os.cpu_count() or 1, 1)


def _bounds(n: int, parts: int) -> list[tuple[int, int]]:
    cuts = np.linspace(0, n, parts + 1).astype(np.int64)
    return [(int(cuts[k]), int(cuts[k + 1])) for k in range(parts) if cuts[k + 1] > cuts[k]]


def _run(fn, items, threads: int):
    if threads <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=threads) as ex:
        return list(ex.map(fn, items))


def searchsorted(sorted_arr: np.ndarray, x: np.ndarray, side: str = "left") -> np.ndarray:
    """np.searchsorted(sorted_arr, x, side) in chunks of x."""
    x = np.asarray(x)
    t = n_threads()
    if x.size < SERIAL_BELOW or t <= 1:
        return np.searchsorted(sorted_arr, x, side=side)
    out = np.empty(x.shape, dtype=np.intp)

    def work(b):
        out[b[0]:b[1]] = np.searchsorted(sorted_arr, x[b[0]:b[1]], side=side)

    _run(work, _bounds(x.size, 4 * t), t)
    return out


def take(a: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """a[idx] in chunks of idx."""
    a = np.asarray(a)
    t = n_threads()
    if idx.size < SERIAL_BELOW or t <= 1:
        return a[idx]
    out = np.empty(idx.shape, dtype=a.dtype)

    def work(b):
        out[b[0]:b[1]] = a[idx[b[0]:b[1]]]

    _run(work, _bounds(idx.size, 4 * t), t)
    return out


def argsort(x: np.ndarray, stable: bool = True) -> np.ndarray:
    """np.argsort(x, kind="stable") (or any valid order with stable=False) for a 1-D numeric array,
    as a sample sort: elements go to value buckets (bucket order kept stable), and the buckets are
    sorted on the thread pool."""
    x = np.asarray(x)
    n = x.size
    kind = "stable" if stable else "quicksort"
    t = n_threads()
    if n < SERIAL_BELOW or t <= 1:
        return np.argsort(x, kind=kind)
    if x.dtype.kind == "f" and np.isnan(x).any():
        return np.argsort(x, kind=kind)
    n_buckets = min(8 * t, 32767)
    # splitters: quantiles of an evenly spaced sample (deterministic)
    sample = np.sort(x[:: max(n // (64 * n_buckets), 1)])
    split = np.unique(sample[np.linspace(0, sample.size - 1, n_buckets + 1).astype(np.int64)[1:-1]])
    nb = split.size + 1
    chunks = _bounds(n, 4 * t)
    bid = np.empty(n, dtype=np.int16 if nb < 32767 else np.int32)

    def assign(b):
        bid[b[0]:b[1]] = np.searchsorted(split, x[b[0]:b[1]], side="right")
        return np.bincount(bid[b[0]:b[1]], minlength=nb)

    counts = np.array(_run(assign, chunks, t), dtype=np.int64)           # [chunk, bucket]
    bucket_start = np.concatenate([[0], np.cumsum(counts.sum(axis=0))])
    # where chunk c's elements of bucket k start (chunks in order -> stable)
    off = bucket_start[:-1][None, :] + np.cumsum(counts, axis=0) - counts
    idx = np.empty(n, dtype=np.int64)

    def scatter(arg):
        c, (lo, hi) = arg
        b = bid[lo:hi]
        o = np.argsort(b, kind="stable")
        bs = b[o]
        first = np.searchsorted(bs, np.arange(nb), side="left")
        rank = np.arange(hi - lo, dtype=np.int64) - first[bs]
        idx[off[c, bs] + rank] = lo + o

    _run(scatter, list(enumerate(chunks)), t)
    del bid

    def sort_bucket(k):
        lo, hi = int(bucket_start[k]), int(bucket_start[k + 1])
        if hi - lo > 1:
            seg = idx[lo:hi]
            idx[lo:hi] = seg[np.argsort(x[seg], kind=kind)]

    _run(sort_bucket, list(range(nb)), t)
    return idx


def sort(x: np.ndarray) -> np.ndarray:
    """np.sort(x) for a 1-D numeric array."""
    x = np.asarray(x)
    if x.size < SERIAL_BELOW or n_threads() <= 1:
        return np.sort(x)
    return take(x, argsort(x, stable=False))


def unique(*arrays: np.ndarray) -> np.ndarray:
    """np.unique(np.concatenate(arrays)) without building the concatenation: per-chunk uniques on
    the thread pool, then the unique of their union."""
    arrays = [np.asarray(a) for a in arrays]
    total = sum(a.size for a in arrays)
    t = n_threads()
    if total < SERIAL_BELOW or t <= 1:
        return np.unique(np.concatenate(arrays) if len(arrays) > 1 else arrays[0])
    pieces = [(a, lo, hi) for a in arrays if a.size
              for lo, hi in _bounds(a.size, max(1, round(4 * t * a.size / total)))]
    cat = np.concatenate(_run(lambda p: np.unique(p[0][p[1]:p[2]]), pieces, t))
    if cat.size < SERIAL_BELOW:
        return np.unique(cat)
    s = sort(cat)
    keep = np.empty(s.size, dtype=bool)
    keep[0] = True
    np.not_equal(s[1:], s[:-1], out=keep[1:])
    return s[keep]
