"""Unit tests of sbd.gdb_basis with unrestricted integrals and without the exchange closure
(per-spin strings, N_alpha != N_beta, spin-resolved Fock singles)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from pyscf import fci
from pyscf.fci import cistring
from sbd import gdb_basis as gb

NORB = 6


def _strings(norb=NORB, nel=3):
    return np.array(
        [sum(1 << p for p in c) for c in itertools.combinations(range(norb), nel)], dtype=np.int64
    )


def _sym8(g):
    g = g + g.transpose(1, 0, 2, 3)
    g = g + g.transpose(0, 1, 3, 2)
    return g + g.transpose(2, 3, 0, 1)


def _uhf_integrals(seed=5, norb=NORB):
    """Random (h1a, h1b, g_aa, g_ab, g_bb) with the symmetries of real UHF integrals."""
    rng = np.random.default_rng(seed)

    def h():
        x = rng.standard_normal((norb, norb)) * 0.3
        return x + x.T - np.diag(np.arange(norb, 0, -1) * 0.8)

    eye = np.einsum("pq,rs->pqrs", np.eye(norb), np.eye(norb)) * 0.5
    gaa = _sym8(rng.standard_normal((norb,) * 4) * 0.05) + eye
    gbb = _sym8(rng.standard_normal((norb,) * 4) * 0.05) + eye
    gab = rng.standard_normal((norb,) * 4) * 0.05
    gab = gab + gab.transpose(1, 0, 2, 3)
    gab = gab + gab.transpose(0, 1, 3, 2) + eye  # (pq|rs)_ab: only p<->q, r<->s
    return h(), h(), gaa, gab, gbb


def _rows(alpha, beta, norb=NORB):
    """(beta-left, alpha-right) bool shots of the strings."""
    rows = np.zeros((len(alpha), 2 * norb), dtype=bool)
    for k, (x, y) in enumerate(zip(alpha, beta)):
        for p in range(norb):
            rows[k, norb - 1 - p] = (int(y) >> p) & 1
            rows[k, 2 * norb - 1 - p] = (int(x) >> p) & 1
    return rows


# ── configuration ────────────────────────────────────────────────────────────


def test_resolve_closure_defaults_and_refusal():
    cfg = gb.GdbConfig(
        cr="trim", rho=0.5, fock="none", fmax=0.5, dmax=0, new_strings=-1, smax=0, state_dir=""
    )
    assert gb.resolve_closure(cfg, 3, 3) == "swap"
    assert gb.resolve_closure(cfg, 3, 2) == "none"
    pair = gb.GdbConfig(**{**cfg.__dict__, "cr": "pair"})
    assert gb.resolve_closure(pair, 3, 3) == "2x2"
    assert gb.resolve_closure(gb.GdbConfig(**{**cfg.__dict__, "closure": "none"}), 3, 3) == "none"
    with pytest.raises(ValueError, match="N_alpha = N_beta"):
        gb.resolve_closure(gb.GdbConfig(**{**cfg.__dict__, "closure": "swap"}), 3, 2)


def test_gdb_config_reads_the_closure(monkeypatch):
    monkeypatch.setenv("GDB_CLOSURE", "none")
    assert gb.gdb_config().closure == "none"
    monkeypatch.setenv("GDB_CLOSURE", "bad")
    with pytest.raises(ValueError, match="GDB_CLOSURE"):
        gb.gdb_config()
    monkeypatch.delenv("GDB_CLOSURE")
    assert gb.gdb_config().closure == ""


# ── per-spin strings and carried determinants ────────────────────────────────


def _wf(seed=1, na=3, nb=2, n_a=12, n_b=9):
    rng = np.random.default_rng(seed)
    sa, sb = _strings(nel=na)[:n_a], _strings(nel=nb)[:n_b]
    a, b = np.repeat(sa, sb.size), np.tile(sb, sa.size)
    c = rng.standard_normal(a.size) ** 3
    c[rng.random(a.size) < 0.2] = 0.0
    return a, b, c


def test_spin_string_weights_match_brute_force():
    a, b, c = _wf()
    ua, wa, ub, wb = gb.spin_string_weights(a, b, c * c)
    ref_a, ref_b = {}, {}
    for x, y, v in zip(a.tolist(), b.tolist(), (c * c).tolist()):
        ref_a[x] = ref_a.get(x, 0.0) + v
        ref_b[y] = ref_b.get(y, 0.0) + v
    assert ua.tolist() == sorted(ref_a) and ub.tolist() == sorted(ref_b)
    assert np.allclose(wa, [ref_a[x] for x in ua.tolist()])
    assert np.allclose(wb, [ref_b[y] for y in ub.tolist()])


def test_make_carry_none_keeps_spins_and_old_files_still_load(tmp_path):
    a, b, c = _wf()
    gb.write_wf(tmp_path / "wf000000.bin", a, b, c, NORB)
    info = gb.make_carry(
        tmp_path / "wf000000.bin", NORB, 0.3, tmp_path / "carry.npz", closure="none"
    )
    carry = gb.load_carry(tmp_path / "carry.npz")
    ua, wa, ub, wb = gb.spin_string_weights(a, b, c * c)
    (sa, swa), (sb, swb) = carry.spin_strings()
    assert np.array_equal(sa, ua) and np.array_equal(swa, wa)
    assert np.array_equal(sb, ub) and np.array_equal(swb, wb)
    # the kept determinants are the top 30% by |c|^2, as they are (no exchange partner)
    n_keep = int(0.3 * a.size)
    order = np.argsort(-(c * c), kind="stable")[:n_keep]
    order = order[(c * c)[order] > 0]
    assert set(zip(carry.a.tolist(), carry.b.tolist())) == set(
        zip(a[order].tolist(), b[order].tolist())
    )
    assert np.all(np.diff(carry.c2) <= 0)
    assert (
        info["top_strings_a"][0] == ua[np.argmax(wa)]
        and info["top_strings_b"][0] == ub[np.argmax(wb)]
    )
    # a file written with a closure has no per-spin entries: both spins use the shared strings
    gb.make_carry(tmp_path / "wf000000.bin", NORB, 0.3, tmp_path / "old.npz")
    old = gb.load_carry(tmp_path / "old.npz")
    assert old.strings_a is None
    (oa, owa), (ob, owb) = old.spin_strings()
    assert oa is old.strings and ob is old.strings and owa is old.weights


def test_select_kept_none_is_the_top_determinants():
    a, b, c = _wf(seed=3)
    ka, kb, kc = gb.select_kept(a, b, c * c, 25, closure="none")
    assert ka.size == 25 and np.all(np.diff(kc) <= 0) and np.all(kc > 0)
    assert np.isclose(kc.sum(), np.sort(c * c)[::-1][:25].sum())


def test_recovered_spin_strings_sum_the_shot_probabilities():
    sa, sb = _strings(nel=3), _strings(nel=2)
    rng = np.random.default_rng(2)
    ia, ib = rng.integers(0, 6, 40), rng.integers(0, 5, 40)
    p = rng.random(40)
    (ua, pa), (ub, pb) = gb.recovered_spin_strings(_rows(sa[ia], sb[ib]), p, NORB)
    for u, pu, s, idx in ((ua, pa, sa, ia), (ub, pb, sb, ib)):
        ref = {}
        for k, v in zip(s[idx].tolist(), p.tolist()):
            ref[k] = ref.get(k, 0.0) + v
        assert u.tolist() == sorted(ref) and np.allclose(pu, [ref[k] for k in u.tolist()])


# ── ordered string pairs ─────────────────────────────────────────────────────


def _brute_ordered(wa, wb, n_dets, excl):
    nb = len(wb)
    pairs = sorted(
        (
            wa[i] * wb[j]
            for i in range(len(wa))
            for j in range(nb)
            if wa[i] > 0 and wb[j] > 0 and i * nb + j not in excl
        ),
        key=lambda x: -x,
    )
    return sorted(pairs[:n_dets])


@pytest.mark.parametrize("seed", range(6))
def test_topk_pairs_ordered_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    ma, mb = 23, 31
    wa, wb = rng.random(ma), rng.random(mb)
    wa[rng.random(ma) < 0.3] = 0.25  # ties
    wb[rng.random(mb) < 0.3] = 0.5
    wa[rng.random(ma) < 0.1] = 0.0
    wb[rng.random(mb) < 0.1] = 0.0
    excl = {int(i * mb + j) for i in range(ma) for j in range(mb) if rng.random() < 0.15}
    ek = np.array(sorted(excl), dtype=np.int64)
    for n_dets in (1, 7, 50, 333, 2000):
        i, j = gb.topk_pairs_ordered(wa, wb, n_dets, ek)
        assert i.size <= n_dets
        key = i * mb + j
        assert not np.isin(key, ek).any()
        assert np.unique(key).size == i.size
        ref = _brute_ordered(wa, wb, n_dets, excl)
        assert i.size == len(ref)
        assert np.allclose(sorted((wa[i] * wb[j]).tolist()), ref)


# ── spin-resolved Fock singles ───────────────────────────────────────────────


def _h_column_uhf(ints, det, nelec):
    na_s, nb_s = cistring.num_strings(NORB, nelec[0]), cistring.num_strings(NORB, nelec[1])
    ci = np.zeros((na_s, nb_s))
    ci[
        cistring.str2addr(NORB, nelec[0], int(det[0])),
        cistring.str2addr(NORB, nelec[1], int(det[1])),
    ] = 1.0
    h1a, h1b, gaa, gab, gbb = ints
    h2e = fci.direct_uhf.absorb_h1e((h1a, h1b), (gaa, gab, gbb), NORB, nelec, 0.5)
    return fci.direct_uhf.contract_2e(h2e, ci, NORB, nelec)


def _fock_ref(ints, occ_a, occ_b, spin):
    h1a, h1b, gaa, gab, gbb = ints
    if spin == 0:
        f = h1a.copy()
        for p, q in itertools.product(range(NORB), repeat=2):
            f[p, q] += sum(gaa[p, q, j, j] - gaa[p, j, j, q] for j in occ_a)
            f[p, q] += sum(gab[p, q, j, j] for j in occ_b)
    else:
        f = h1b.copy()
        for p, q in itertools.product(range(NORB), repeat=2):
            f[p, q] += sum(gbb[p, q, j, j] - gbb[p, j, j, q] for j in occ_b)
            f[p, q] += sum(gab[j, j, p, q] for j in occ_a)
    return f


@pytest.mark.parametrize("nelec", [(3, 2), (3, 3), (4, 2)])
def test_uhf_fock_amplitudes_are_hamiltonian_singles(nelec):
    """F^sigma_ai(D) = <D'|H|D> (up to sign) with spin-resolved integrals; the amplitude is
    |c| |F_ai| / max(|F_aa - F_ii|, gap), each spin with its own Fock matrix."""
    ints = _uhf_integrals()
    sa, sb = _strings(nel=nelec[0]), _strings(nel=nelec[1])
    parents = [(sa[0], sb[0]), (sa[3], sb[4]), (sa[7], sb[2])]
    pa = np.array([p[0] for p in parents])
    pb = np.array([p[1] for p in parents])
    pc = np.array([0.6, 0.1, 0.1])
    xa, xb, xs = gb._singles(pa, pb, pc, gb._fock_tensors(ints), NORB)
    best = {}
    for (p0, p1), c2 in zip(parents, pc):
        col = _h_column_uhf(ints, (p0, p1), nelec)
        occ_a = [q for q in range(NORB) if (p0 >> q) & 1]
        occ_b = [q for q in range(NORB) if (p1 >> q) & 1]
        for spin, same, occ in ((0, p0, occ_a), (1, p1, occ_b)):
            f = _fock_ref(ints, occ_a, occ_b, spin)
            for i in occ:
                for a in range(NORB):
                    if (same >> a) & 1:
                        continue
                    child = same - (1 << i) + (1 << a)
                    d = (child, p1) if spin == 0 else (p0, child)
                    h = col[
                        cistring.str2addr(NORB, nelec[0], d[0]),
                        cistring.str2addr(NORB, nelec[1], d[1]),
                    ]
                    assert abs(f[a, i]) == pytest.approx(abs(h), abs=1e-10)
                    amp = np.sqrt(c2) * abs(f[a, i]) / max(abs(f[a, a] - f[i, i]), gb.PT_GAP_MIN)
                    best[d] = max(best.get(d, 0.0), amp)
    got = {}
    for x, y, v in zip(xa.tolist(), xb.tolist(), xs.tolist()):
        got[(x, y)] = max(got.get((x, y), 0.0), v)
    assert set(got) == {k for k, v in best.items() if v > 0}
    for k, v in got.items():
        assert v == pytest.approx(best[k], rel=1e-10)


def test_restricted_blocks_give_the_restricted_tensors():
    """The same integrals given as five separate arrays give the tensors of (h1, eri)."""
    h1, _, g, _, _ = _uhf_integrals()
    t_r = gb._fock_tensors(gb.fock_integrals(h1, g))
    t_u = gb._fock_tensors((h1.copy(), h1.copy(), g.copy(), g.copy(), g.copy()))
    for x, y in zip(t_r, t_u):
        for u, v in zip(x, y):
            assert np.array_equal(u, v)


@pytest.mark.parametrize("cap", [1, 5, 40, 10_000])
def test_fock_inject_none_is_ordered_absent_and_by_amplitude(cap):
    ints = _uhf_integrals(seed=8)
    sa, sb = _strings(nel=3), _strings(nel=2)
    pa = np.array([sa[0], sa[3], sa[7]])
    pb = np.array([sb[0], sb[4], sb[2]])
    pc = np.array([0.6, 0.1, 0.1])
    fa, fb, info = gb.det_fock_inject(pa, pb, pc, pa, pb, cap, ints, NORB, chunk0=1, closure="none")
    pairs = list(zip(fa.tolist(), fb.tolist()))
    assert len(set(pairs)) == len(pairs) <= cap and info["n_added"] == len(pairs)
    assert not set(pairs) & set(zip(pa.tolist(), pb.tolist()))
    assert all(bin(x).count("1") == 3 and bin(y).count("1") == 2 for x, y in pairs)
    # parents are taken in |c|^2 order until the candidates cover the cap
    n_par = info["n_parents"]
    xa, xb, xs = gb._singles(pa[:n_par], pb[:n_par], pc[:n_par], gb._fock_tensors(ints), NORB)
    best = {}
    for x, y, v in zip(xa.tolist(), xb.tolist(), xs.tolist()):
        if (x, y) not in set(zip(pa.tolist(), pb.tolist())):
            best[(x, y)] = max(best.get((x, y), 0.0), v)
    ranked = sorted(best.values(), reverse=True)
    assert np.allclose(sorted((best[p] for p in pairs), reverse=True), ranked[: len(pairs)])
    if cap >= len(best):
        assert set(pairs) == set(best)


# ── trim and pair without the closure ─────────────────────────────────────────


def _spin_carry(a, b, c2, rho=0.5):
    ka, kb, kc = gb.select_kept(a, b, c2, int(rho * a.size), closure="none")
    st, w = gb.string_weights(a, b, c2)
    ua, wa, ub, wb = gb.spin_string_weights(a, b, c2)
    return gb.GdbCarry(
        a=ka,
        b=kb,
        c2=kc,
        strings=st,
        weights=w,
        dim=a.size,
        strings_a=ua,
        weights_a=wa,
        strings_b=ub,
        weights_b=wb,
    )


@pytest.mark.parametrize("smax", [0, 20])
@pytest.mark.parametrize("with_fock", [False, True])
def test_trim_basis_none_budget_strings_and_quotas(with_fock, smax):
    norb, na, nb = 8, 3, 2
    sa, sb = _strings(norb, na), _strings(norb, nb)
    rng = np.random.default_rng(4)
    sub_a, sub_b = sa[:18], sb[:12]
    a, b = np.repeat(sub_a, sub_b.size), np.tile(sub_b, sub_a.size)
    c2 = rng.random(a.size) ** 6
    carry = _spin_carry(a, b, c2)
    cr = (np.sort(sa[30:34]), np.sort(sb[20:23]))  # sorted, as recovered_spin_strings
    floor = ((cr[0], np.full(4, 1e-3)), (cr[1], np.full(3, 1e-3)))
    lam = (float(np.median(carry.weights_a)) / 1e-3, float(np.median(carry.weights_b)) / 1e-3)
    fock = (_uhf_integrals(norb=norb), norb, 40) if with_fock else None
    ta, tb, codes, info = gb.trim_basis(
        carry, 300, (na, nb), cr, lam, floor=floor, fock=fock, smax=smax, closure="none"
    )
    pairs = set(zip(ta.tolist(), tb.tolist()))
    assert len(pairs) == ta.size and ta.size == 300
    assert all(bin(x).count("1") == na for x in ta.tolist())
    assert all(bin(y).count("1") == nb for y in tb.tolist())
    assert (7, 3) in pairs  # HF
    assert (
        codes.size == ta.size
        and (codes == 0).sum() == info["kept"]
        and (codes == 1).sum() == info["fock"]
    )
    assert info["kept"] + info["fock"] + info["pairs"] == ta.size
    (pool_a, code_a, _), (pool_b, code_b, _) = info["spin_strings"]
    assert set(ta.tolist()) <= set(pool_a.tolist()) and set(tb.tolist()) <= set(pool_b.tolist())
    assert set(cr[0].tolist()) <= set(pool_a.tolist()) and set(cr[1].tolist()) <= set(
        pool_b.tolist()
    )
    assert info["n_cr"] == 7
    if smax:
        assert pool_a.size <= smax and pool_b.size <= smax
    else:
        assert info["kept_dropped"] == 0
        assert set(zip(carry.a.tolist(), carry.b.tolist())) <= pairs
    if with_fock:
        assert 0 < info["fock"] <= 40
        fock_dets = set(zip(ta[codes == 1].tolist(), tb[codes == 1].tolist()))
        assert not fock_dets & set(zip(carry.a.tolist(), carry.b.tolist()))
    # the new strings enter through pairs with the important strings
    assert set(cr[0].tolist()) & set(ta.tolist()) and set(cr[1].tolist()) & set(tb.tolist())


def test_trim_basis_none_pairs_follow_the_spin_weights():
    """Without Fock and floor, the pairs are the top w_a(s) * w_b(t) outside the carried set."""
    na, nb = 3, 2
    sa, sb = _strings(nel=na)[:10], _strings(nel=nb)[:8]
    a, b = np.repeat(sa, sb.size), np.tile(sb, sa.size)
    c2 = np.random.default_rng(6).random(a.size) ** 4
    carry = _spin_carry(a, b, c2, rho=0.1)
    ta, tb, codes, info = gb.trim_basis(
        carry, 40, (na, nb), (sa[:0], sb[:0]), (0.0, 0.0), closure="none"
    )
    (pa, _, wpa), (pb, _, wpb) = info["spin_strings"]
    present = set(zip(ta[codes == 0].tolist(), tb[codes == 0].tolist()))
    wa = dict(zip(pa.tolist(), wpa.tolist()))
    wb = dict(zip(pb.tolist(), wpb.tolist()))
    rest = sorted(
        (
            wa[x] * wb[y]
            for x in pa.tolist()
            for y in pb.tolist()
            if (x, y) not in present and wa[x] > 0 and wb[y] > 0
        ),
        reverse=True,
    )
    got = sorted(
        (wa[x] * wb[y] for x, y in zip(ta[codes == 2].tolist(), tb[codes == 2].tolist())),
        reverse=True,
    )
    assert np.allclose(got, rest[: len(got)]) and ta.size == 40


@pytest.mark.parametrize("closure", ["none", "swap"])
def test_pair_basis_products_by_closure(closure):
    na, nb = (3, 2) if closure == "none" else (3, 3)
    sa, sb = _strings(nel=na), _strings(nel=nb)
    rng = np.random.default_rng(7)
    ia, ib = rng.integers(0, sa.size, 30), rng.integers(0, sb.size, 30)
    rows = _rows(sa[ia], sb[ib])
    a0, b0, c0, _ = gb.pair_basis(
        rows, NORB, (na, nb), None, rng=np.random.default_rng(0), closure=closure
    )
    p0 = set(zip(a0.tolist(), b0.tolist()))
    hf = ((1 << na) - 1, (1 << nb) - 1)
    shots = set(zip(sa[ia].tolist(), sb[ib].tolist()))
    expect = shots | {(y, x) for x, y in shots} if closure == "swap" else shots
    assert p0 == expect | {hf} and len(p0) == a0.size
    # carried determinants + Fock (spin-resolved integrals): dimension unchanged, dmax respected
    c2 = rng.random(a0.size) ** 6
    ka, kb, kc = gb.select_kept(a0, b0, c2, 8, closure=closure)
    st, w = gb.string_weights(a0, b0, c2)
    carry = gb.GdbCarry(a=ka, b=kb, c2=kc, strings=st, weights=w, dim=a0.size)
    h1, _, g, _, _ = _uhf_integrals()
    ints = _uhf_integrals() if closure == "none" else gb.fock_integrals(h1, g)
    a1, b1, _, _ = gb.pair_basis(
        rows, NORB, (na, nb), carry, rng=np.random.default_rng(0), closure=closure
    )
    a2, b2, c2_, info2 = gb.pair_basis(
        rows, NORB, (na, nb), carry, fock=(ints, 0.5), rng=np.random.default_rng(0), closure=closure
    )
    p2 = set(zip(a2.tolist(), b2.tolist()))
    assert info2["fock"] > 0 and (c2_ == 1).sum() == info2["fock"] and len(p2) == a2.size
    assert a1.size - 1 <= a2.size <= a1.size
    assert set(zip(ka.tolist(), kb.tolist())) <= p2
    if closure == "swap":
        assert p2 == {(y, x) for x, y in p2}
    a3, _, _, info3 = gb.pair_basis(
        rows, NORB, (na, nb), carry, dmax=20, rng=np.random.default_rng(0), closure=closure
    )
    assert a3.size <= 20 and info3["dropped"] > 0


def test_closures_that_need_equal_counts_refuse_open_shells():
    with pytest.raises(ValueError, match="N_alpha = N_beta"):
        gb.pair_basis(np.zeros((0, 2 * NORB), bool), NORB, (3, 2), None, closure="2x2")
    carry = gb.GdbCarry(
        a=np.array([7]),
        b=np.array([3]),
        c2=np.array([1.0]),
        strings=np.array([3, 7]),
        weights=np.array([0.5, 0.5]),
        dim=1,
    )
    with pytest.raises(ValueError, match="N_alpha = N_beta"):
        gb.trim_basis(carry, 10, (3, 2), np.empty(0, np.int64), closure="swap")


def test_origin_weights_per_spin_strings():
    a, b, c = _wf(seed=9)
    c2 = c * c / (c * c).sum()
    ua, wa, ub, wb = gb.spin_string_weights(a, b, c2)
    codes = np.zeros(a.size, np.int8)
    spin = ((ua, np.zeros(ua.size, np.int8), wa), (ub, np.full(ub.size, 3, np.int8), wb))
    out = gb.origin_weights(a, b, c2, None, None, dict(a=a, b=b, codes=codes, spin_strings=spin))
    assert out["det"]["kept"] == pytest.approx(1.0)
    n, pred, act, rho = out["string"]["kept"]
    assert n == ua.size and pred == pytest.approx(act) == pytest.approx(1.0)
    n, pred, act, rho = out["string"]["cr"]
    assert n == ub.size and act == pytest.approx(1.0) and rho == pytest.approx(1.0)
