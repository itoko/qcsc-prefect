"""Unit tests of sbd.gdb_basis (general-determinant-basis subspaces for the closed-shell path)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from pyscf import fci
from pyscf.fci import cistring

from sbd import gdb_basis as gb

NORB, NEL = 6, 3


def _strings(norb=NORB, nel=NEL):
    return np.array([sum(1 << p for p in c) for c in itertools.combinations(range(norb), nel)],
                    dtype=np.int64)


def _integrals(seed=5, norb=NORB):
    rng = np.random.default_rng(seed)
    h1 = rng.standard_normal((norb, norb)) * 0.3
    h1 = h1 + h1.T - np.diag(np.arange(norb, 0, -1) * 0.8)
    g = rng.standard_normal((norb,) * 4) * 0.05
    g = g + g.transpose(1, 0, 2, 3); g = g + g.transpose(0, 1, 3, 2); g = g + g.transpose(2, 3, 0, 1)
    g += np.einsum("pq,rs->pqrs", np.eye(norb), np.eye(norb)) * 0.5
    return h1, g


def test_interleave_roundtrip_and_solver_order():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 1 << 45, size=500, dtype=np.int64)
    b = rng.integers(0, 1 << 45, size=500, dtype=np.int64)
    lo, hi = gb.interleave(a, b)
    ra, rb = gb.deinterleave(lo, hi)
    assert np.array_equal(ra, a) and np.array_equal(rb, b)
    # bit 2p = alpha orbital p, bit 2p + 1 = beta orbital p
    for k in range(20):
        v = int(hi[k]) << 64 | int(lo[k])
        for p in range(45):
            assert (v >> (2 * p)) & 1 == (int(a[k]) >> p) & 1
            assert (v >> (2 * p + 1)) & 1 == (int(b[k]) >> p) & 1
    rows = gb.sorted_unique_rows(np.concatenate([a, a[:7]]), np.concatenate([b, b[:7]]))
    vals = [int(h) << 64 | int(l) for l, h in rows]
    assert len(vals) == 500 and vals == sorted(set(vals))


def test_wf_roundtrip(tmp_path):
    s = _strings()
    a, b = np.repeat(s, len(s)), np.tile(s, len(s))
    c = np.random.default_rng(1).standard_normal(a.size)
    gb.write_wf(tmp_path / "wf000000.bin", a, b, c, NORB)
    ra, rb, rc = gb.read_wf(tmp_path / "wf000000.bin", NORB)
    assert np.array_equal(ra, a) and np.array_equal(rb, b) and np.array_equal(rc, c)


def _brute_pairs(w, n_dets, excl):
    m = len(w)
    pairs = [(w[i] * w[j], i, j) for i in range(m) for j in range(i, m)
             if w[i] > 0 and w[j] > 0 and i * m + j not in excl]
    pairs.sort(key=lambda t: -t[0])
    out, n = [], 0
    for sc, i, j in pairs:
        c = 1 if i == j else 2
        if n + c > n_dets:
            break
        out.append(sc); n += c
    return sorted(out), n


@pytest.mark.parametrize("seed", range(6))
def test_topk_pairs_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    m = 40
    w = rng.random(m)
    w[rng.random(m) < 0.3] = 0.25                      # ties
    w[rng.random(m) < 0.1] = 0.0
    excl = {int(i * m + j) for i in range(m) for j in range(i, m) if rng.random() < 0.15}
    ek = np.array(sorted(excl), dtype=np.int64)
    for n_dets in (1, 7, 50, 333, 2000):
        i, j = gb.topk_pairs(w, n_dets, ek)
        assert i.size <= n_dets
        key = np.minimum(i, j) * m + np.maximum(i, j)
        assert not np.isin(key, ek).any()
        assert len(set(zip(i.tolist(), j.tolist()))) == i.size          # unique
        assert set(zip(i.tolist(), j.tolist())) == set(zip(j.tolist(), i.tolist()))  # closed
        uk = np.unique(key)
        scores = sorted(w[k // m] * w[k % m] for k in uk.tolist())
        ref, n_ref = _brute_pairs(w, n_dets, excl)
        assert i.size == n_ref
        assert np.allclose(scores, ref)


def test_select_kept_closure_and_count():
    rng = np.random.default_rng(3)
    s = _strings()
    a, b = np.repeat(s, len(s)), np.tile(s, len(s))
    c2 = rng.random(a.size) ** 4
    ka, kb, kc = gb.select_kept(a, b, c2, 101)
    assert ka.size <= 101
    pairs = set(zip(ka.tolist(), kb.tolist()))
    assert len(pairs) == ka.size and pairs == {(y, x) for x, y in pairs}
    assert np.all(np.diff(kc) <= 0)
    # the top determinant is kept
    t = int(np.argmax(c2))
    assert (int(a[t]), int(b[t])) in pairs
    ka2, kb2, kc2 = gb.select_kept(a, b, c2, 101, closure="2x2")
    pairs2 = set(zip(ka2.tolist(), kb2.tolist()))
    assert pairs <= pairs2 and len(pairs2) == ka2.size
    for x, y in pairs:
        assert (x, x) in pairs2 and (y, y) in pairs2


def _h_column(h1, g, det):
    """<D'|H|D> for every D' (full space, PySCF alpha-major addresses)."""
    nelec = (NEL, NEL)
    na = cistring.num_strings(NORB, NEL)
    ci = np.zeros((na, na))
    ci[cistring.str2addr(NORB, NEL, int(det[0])), cistring.str2addr(NORB, NEL, int(det[1]))] = 1.0
    h2e = fci.direct_spin1.absorb_h1e(h1, g, NORB, nelec, 0.5)
    return fci.direct_spin1.contract_2e(h2e, ci, NORB, nelec)


def test_det_fock_scores_are_hamiltonian_singles():
    h1, g = _integrals()
    s = _strings()
    parents = [(s[0], s[0]), (s[3], s[7]), (s[7], s[3])]
    pa = np.array([p[0] for p in parents]); pb = np.array([p[1] for p in parents])
    pc = np.array([0.6, 0.1, 0.1])
    xa, xb, xs = gb._singles(pa, pb, pc, h1, *gb._fock_tensors(h1, g), NORB)
    for k in range(xa.size):
        # which parent produced it: recompute max over parents of |c| |<D'|H|D>|
        best = 0.0
        for (p0, p1), c2 in zip(parents, pc):
            if bin(int(p0) ^ int(xa[k])).count("1") + bin(int(p1) ^ int(xb[k])).count("1") != 2:
                continue
            col = _h_column(h1, g, (p0, p1))
            v = col[cistring.str2addr(NORB, NEL, int(xa[k])), cistring.str2addr(NORB, NEL, int(xb[k]))]
            best = max(best, np.sqrt(c2) * abs(v))
        assert best > 0
        assert xs[k] <= best + 1e-12
    # the max over duplicates equals the Hamiltonian-based max
    keys = {}
    for x, y, v in zip(xa.tolist(), xb.tolist(), xs.tolist()):
        keys[(x, y)] = max(keys.get((x, y), 0.0), v)
    for (x, y), v in list(keys.items())[:30]:
        best = 0.0
        for (p0, p1), c2 in zip(parents, pc):
            if bin(int(p0) ^ x).count("1") + bin(int(p1) ^ y).count("1") != 2:
                continue
            col = _h_column(h1, g, (p0, p1))
            best = max(best, np.sqrt(c2) * abs(col[cistring.str2addr(NORB, NEL, x), cistring.str2addr(NORB, NEL, y)]))
        assert v == pytest.approx(best, rel=1e-10, abs=1e-12)


def test_det_fock_inject_cap_absent_and_closed():
    h1, g = _integrals()
    s = _strings()
    pa = np.array([s[0], s[3], s[7]]); pb = np.array([s[0], s[7], s[3]])
    pc = np.array([0.6, 0.1, 0.1])
    for cap in (1, 5, 12, 10_000):
        fa, fb, info = gb.det_fock_inject(pa, pb, pc, pa, pb, cap, h1, g, NORB, chunk0=1)
        pairs = set(zip(fa.tolist(), fb.tolist()))
        assert fa.size <= cap and len(pairs) == fa.size
        assert pairs == {(y, x) for x, y in pairs}
        assert not pairs & set(zip(pa.tolist(), pb.tolist()))
        assert info["n_added"] == fa.size
    # with a large cap every distinct absent single of every parent is there
    assert info["n_parents"] == 3
    xa, xb, _ = gb._singles(pa, pb, pc, h1, *gb._fock_tensors(h1, g), NORB)
    allc = {(x, y) for x, y in zip(xa.tolist(), xb.tolist())} | {(y, x) for x, y in zip(xa.tolist(), xb.tolist())}
    assert pairs == allc - set(zip(pa.tolist(), pb.tolist()))


def _carry_from(a, b, c2, rho=0.5):
    ka, kb, kc = gb.select_kept(a, b, c2, int(rho * a.size))
    st, w = gb.string_weights(a, b, c2)
    return gb.GdbCarry(a=ka, b=kb, c2=kc, strings=st, weights=w, dim=a.size)


@pytest.mark.parametrize("with_fock", [False, True])
def test_trim_basis_budget_and_closure(with_fock):
    h1, g = _integrals()
    s = _strings(8, 3)
    rng = np.random.default_rng(4)
    sub = s[:30]
    a, b = np.repeat(sub, sub.size), np.tile(sub, sub.size)
    c2 = rng.random(a.size) ** 6
    carry = _carry_from(a, b, c2)
    new = s[30:40]
    fock = None
    if with_fock:
        h1, g = _integrals(norb=8)
        fock = (h1, g, 8, 100)
    lam = float(np.median(carry.weights)) / 1e-3      # new strings on the scale of the old weights
    ta, tb, info = gb.trim_basis(carry, 900, 3, new, lam=lam, floor=(new, np.full(new.size, 1e-3)),
                                 fock=fock)
    pairs = set(zip(ta.tolist(), tb.tolist()))
    assert len(pairs) == ta.size                                   # no duplicates
    assert pairs == {(y, x) for x, y in pairs}                     # exchange closed
    assert 898 <= ta.size <= 900
    assert (7, 7) in pairs                                          # HF
    assert set(zip(carry.a.tolist(), carry.b.tolist())) <= pairs
    assert info["kept"] + info["fock"] + info["pairs"] == ta.size
    if with_fock:
        assert 0 < info["fock"] <= 100
    # new strings enter through pairs with the important strings
    assert set(new.tolist()) & set(ta.tolist())


def test_pair_basis_products_and_fock_keeps_dimension():
    rng = np.random.default_rng(7)
    s = _strings()
    ia, ib = rng.integers(0, s.size, 50), rng.integers(0, s.size, 50)
    rows = np.zeros((50, 2 * NORB), dtype=bool)
    for k in range(50):
        for p in range(NORB):
            rows[k, NORB - 1 - p] = (s[ib[k]] >> p) & 1          # beta left
            rows[k, 2 * NORB - 1 - p] = (s[ia[k]] >> p) & 1      # alpha right
    a0, b0, info0 = gb.pair_basis(rows, NORB, NEL, None, rng=np.random.default_rng(0))
    p0 = set(zip(a0.tolist(), b0.tolist()))
    assert len(p0) == a0.size and (7, 7) in p0
    for x, y in zip(s[ia].tolist(), s[ib].tolist()):
        assert {(x, y), (y, x), (x, x), (y, y)} <= p0
    # carried determinants + Fock: dimension unchanged
    h1, g = _integrals()
    c2 = rng.random(a0.size) ** 6
    ka, kb, kc = gb.select_kept(a0, b0, c2, 20, closure="2x2")
    st, w = gb.string_weights(a0, b0, c2)
    carry = gb.GdbCarry(a=ka, b=kb, c2=kc, strings=st, weights=w, dim=a0.size)
    a1, b1, info1 = gb.pair_basis(rows, NORB, NEL, carry, rng=np.random.default_rng(0))
    a2, b2, info2 = gb.pair_basis(rows, NORB, NEL, carry, fock=(h1, g, 0.5), rng=np.random.default_rng(0))
    p2 = set(zip(a2.tolist(), b2.tolist()))
    assert len(p2) == a2.size and p2 == {(y, x) for x, y in p2}
    assert info2["fock"] > 0
    assert a1.size - 1 <= a2.size <= a1.size
    assert set(zip(ka.tolist(), kb.tolist())) <= p2


def test_select_kept_drops_zero_coefficients():
    s = _strings()
    a, b = np.repeat(s, s.size), np.tile(s, s.size)
    c2 = np.zeros(a.size)
    c2[:30] = np.linspace(1.0, 0.1, 30)
    ka, kb, kc = gb.select_kept(a, b, c2, 300)
    assert ka.size < 60 and np.all(kc > 0)
    nz = set(zip(a[:30].tolist(), b[:30].tolist()))
    assert nz <= set(zip(ka.tolist(), kb.tolist()))


def test_trim_fills_when_the_old_solution_is_concentrated():
    """Almost every coefficient of the previous solution is zero (the first solve from HF): the
    carried set is small, and the budget is still filled through the sampled-probability floor."""
    s = _strings(8, 3)
    sub = s[:40]
    a, b = np.repeat(sub, sub.size), np.tile(sub, sub.size)
    c2 = np.zeros(a.size)
    c2[(a == 7) & (b == 7)] = 0.9
    c2[(a == 7) & (b == sub[1])] = c2[(a == sub[1]) & (b == 7)] = 0.05
    ka, kb, kc = gb.select_kept(a, b, c2, a.size // 2)
    st, w = gb.string_weights(a, b, c2)
    carry = gb.GdbCarry(a=ka, b=kb, c2=kc, strings=st, weights=w, dim=a.size)
    assert carry.a.size == 3
    rec = np.unique(np.concatenate([sub, s[40:50]]))
    p = np.full(rec.size, 1.0 / rec.size)
    lam = gb.weight_scale(rec, p, st, w)
    assert lam > 0
    new, _ = gb.new_cr_strings(rec, p, 3, st, 10, np.random.default_rng(0))
    assert new.size == 10 and not np.isin(new, st).any()
    ta, tb, info = gb.trim_basis(carry, 1200, 3, new, lam=lam, floor=(rec, p))
    assert 1198 <= ta.size <= 1200
    assert info["n_weighted"] == info["n_strings"]
    pairs = set(zip(ta.tolist(), tb.tolist()))
    assert len(pairs) == ta.size and pairs == {(y, x) for x, y in pairs}
