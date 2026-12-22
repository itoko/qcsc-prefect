"""sbd.par against the serial numpy calls it replaces."""

from __future__ import annotations

import numpy as np
import pytest

from sbd import par


@pytest.fixture(autouse=True)
def _small(monkeypatch):
    monkeypatch.setattr(par, "SERIAL_BELOW", 16)
    monkeypatch.setenv("SBD_PY_THREADS", "4")


def _cases():
    rng = np.random.default_rng(0)
    n = 100_000
    yield rng.integers(0, 1 << 40, n)                             # distinct-ish
    yield rng.integers(0, 50, n)                                  # heavy ties
    yield np.repeat(rng.integers(0, 1 << 30, 1000), 100)          # runs of equal keys
    yield np.arange(n)[::-1].copy()                               # reversed
    yield np.full(n, 7)                                           # all equal
    yield -np.round(rng.random(n), 3)                             # float ties, negatives
    yield np.concatenate([np.zeros(n // 2), rng.random(n // 2)])  # half zeros
    yield rng.integers(0, 1 << 40, 37)                            # tiny


@pytest.mark.parametrize("k", range(8))
def test_argsort_is_numpy_stable(k):
    x = list(_cases())[k]
    assert np.array_equal(par.argsort(x, stable=True), np.argsort(x, kind="stable"))
    o = par.argsort(x, stable=False)
    assert np.array_equal(np.sort(o), np.arange(x.size)) and np.array_equal(x[o], np.sort(x))
    assert np.array_equal(par.sort(x), np.sort(x))


def test_searchsorted_and_take():
    rng = np.random.default_rng(1)
    u = np.sort(rng.integers(0, 1 << 30, 5000))
    x = rng.integers(0, 1 << 30, 200_000)
    for side in ("left", "right"):
        assert np.array_equal(par.searchsorted(u, x, side), np.searchsorted(u, x, side))
    idx = rng.integers(0, x.size, 300_000)
    assert np.array_equal(par.take(x, idx), x[idx])


def test_one_thread_is_numpy(monkeypatch):
    monkeypatch.setenv("SBD_PY_THREADS", "1")
    x = np.random.default_rng(2).integers(0, 100, 10_000)
    assert np.array_equal(par.argsort(x), np.argsort(x, kind="stable"))


def test_gdb_basis_same_with_threads(monkeypatch, tmp_path):
    """make_carry -> trim_basis -> write_dets give the same arrays on 1 thread and on 4."""
    import itertools

    from sbd import gdb_basis as gb

    norb, nel = 10, 4
    s = np.array(sorted(sum(1 << p for p in c) for c in itertools.combinations(range(norb), nel)),
                 dtype=np.int64)
    rng = np.random.default_rng(3)
    w = np.exp(-np.arange(s.size) / 30.0)
    i, j = gb.topk_pairs(w, 30000, np.empty(0, dtype=np.int64))
    c = np.sqrt(w[i] * w[j]) * (1 + 0.3 * rng.standard_normal(i.size))
    paths = []
    for r, sl in enumerate(np.array_split(rng.permutation(i.size), 3)):
        paths.append(str(tmp_path / f"wf{r:06d}.bin"))
        gb.write_wf(paths[-1], s[i[sl]], s[j[sl]], c[sl], norb)
    h1 = rng.standard_normal((norb, norb)) * 0.1
    h1 = h1 + h1.T - np.diag(np.arange(norb, 0, -1) * 0.3)
    eri = rng.standard_normal((norb,) * 4) * 0.01
    eri = eri + eri.transpose(1, 0, 2, 3); eri = eri + eri.transpose(0, 1, 3, 2); eri = eri + eri.transpose(2, 3, 0, 1)
    origin = dict(a=s[i], b=s[j], codes=np.full(i.size, 2, np.int8), strings=(s, np.zeros(s.size, np.int8), w))

    def run(threads, tag):
        monkeypatch.setenv("SBD_PY_THREADS", str(threads))
        info = gb.make_carry(paths, norb, 0.5, tmp_path / f"carry_{tag}.npz", origin=origin)
        carry = gb.load_carry(tmp_path / f"carry_{tag}.npz")
        da, db, codes, tinfo = gb.trim_basis(carry, 40000, nel, s[-5:], 1e-3, floor=(s, w * 1e-3),
                                             fock=((h1, eri), norb, 5000), smax=150)
        gb.write_dets(tmp_path / f"dets_{tag}.bin", da, db)
        return carry, (da, db, codes), info, (tmp_path / f"dets_{tag}.bin").read_bytes()

    c1, t1, i1, d1 = run(1, "one")
    c4, t4, i4, d4 = run(4, "four")
    for f in ("a", "b", "c2", "strings", "weights"):
        assert np.array_equal(getattr(c1, f), getattr(c4, f))
    for x, y in zip(t1, t4):
        assert np.array_equal(x, y)
    assert i1["origin"] == i4["origin"] and np.array_equal(i1["top_strings"], i4["top_strings"])
    assert d1 == d4
