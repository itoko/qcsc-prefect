"""Closed-shell subspaces in the general determinant basis (sbd::gdb).

A determinant is a pair (a, b) of alpha / beta strings (int64, bit p = orbital p, as everywhere in
sqd.py). The gdb solver (native/main_gdb.cc) takes rows of two uint64 words (lo, hi) of one 128-bit
value in which bit 2p is alpha orbital p and bit 2p + 1 is beta orbital p, and writes the solved
vector with sbd::SaveWavefunction.

Two ways to build the next subspace from the previous solution (``SBD_BASIS=gdb``, ``GDB_CR``):

* ``trim``: the first solve is the alpha x beta product of the string list the TPB path would draw.
  Later solves use at most ``GDB_SMAX`` distinct strings: isqrt(D) new configuration-recovery
  strings (a separate quota) plus the strings of highest predicted weight (previous string weight
  + squared first-order amplitudes of the Fock candidates). Within them: the top ``GDB_RHO * D``
  determinants of the previous solution by |c|^2 (closed under alpha <-> beta exchange), the
  determinant-level Fock singles (``GDB_FOCK=det``), and string pairs (s, t) in the order of
  w'(s) * w'(t), w' = predicted weight + lambda * p for the recovered strings (p their sampled
  probability), up to the budget D.
* ``pair``: the 2 x 2 products {a, b} x {a, b} of every recovered shot (a, b), plus the carried
  determinants (same closure) and HF; the dimension is whatever this gives.

Determinant-level Fock singles: parents are carried determinants D = (a, b) in |c|^2 order,
candidates their single excitations (a', b) and (a, b'), ranked by the first-order amplitude
|c_D F_ai(D)| / max(|F_aa(D) - F_ii(D)|, PT_GAP_MIN) with
F^alpha_pq = h_pq + sum_{j in occ_a} [(pq|jj) - (pj|jq)] + sum_{j in occ_b} (pq|jj) (and alpha <->
beta), F_ai(D) = <D'|H|D> up to sign. Candidates not in the subspace are added in that order up to
the cap, closed under alpha <-> beta exchange.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from . import par

_M1 = np.uint64(0x5555555555555555)
_M2 = np.uint64(0x3333333333333333)
_M4 = np.uint64(0x0F0F0F0F0F0F0F0F)
_M8 = np.uint64(0x00FF00FF00FF00FF)
_M16 = np.uint64(0x0000FFFF0000FFFF)
_M32 = np.uint64(0x00000000FFFFFFFF)


# ── configuration ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class GdbConfig:
    cr: str              # "trim" | "pair"
    rho: float           # fraction of the previous dimension kept as carried determinants
    fock: str            # "none" | "det"
    fmax: float          # Fock cap: fmax * (new slots)
    dmax: int            # pair: dimension cap (0 = none)
    new_strings: int     # trim: new CR strings per solve (-1 = isqrt(D), the TPB string budget)
    smax: int            # trim: at most this many distinct strings (0 = no limit)
    state_dir: str       # where the carried-determinant files go ("" = next to the solver dirs)


def gdb_enabled() -> bool:
    return os.environ.get("SBD_BASIS", "tpb").strip().lower() == "gdb"


def gdb_config() -> GdbConfig:
    cr = os.environ.get("GDB_CR", "trim").strip().lower() or "trim"
    if cr not in ("trim", "pair"):
        raise ValueError(f"GDB_CR must be trim or pair (got {cr})")
    fock = os.environ.get("GDB_FOCK", "none").strip().lower() or "none"
    if fock not in ("none", "det"):
        raise ValueError(f"GDB_FOCK must be none or det (got {fock})")
    rho = float(os.environ.get("GDB_RHO", "").strip() or 0.5)
    if not 0.0 < rho < 1.0:
        raise ValueError(f"GDB_RHO must be in (0, 1) (got {rho})")
    fmax = min(max(float(os.environ.get("GDB_FMAX", "").strip() or 0.5), 0.0), 1.0)
    raw = os.environ.get("GDB_NEW_STRINGS", "").strip().lower()
    new_strings = -1 if raw in ("", "auto") else int(raw)
    return GdbConfig(cr=cr, rho=rho, fock=fock, fmax=fmax,
                     dmax=int(float(os.environ.get("GDB_DMAX", "").strip() or 0)),
                     new_strings=new_strings,
                     smax=int(float(os.environ.get("GDB_SMAX", "").strip() or 0)),
                     state_dir=os.environ.get("GDB_STATE_DIR", "").strip())


# ── bit layout ────────────────────────────────────────────────────────────────

def _spread32(v: np.ndarray) -> np.ndarray:
    """Bits 0..31 of v (uint64) to the even bits 0, 2, ..., 62."""
    v = v & _M32
    v = (v | (v << np.uint64(16))) & _M16
    v = (v | (v << np.uint64(8))) & _M8
    v = (v | (v << np.uint64(4))) & _M4
    v = (v | (v << np.uint64(2))) & _M2
    v = (v | (v << np.uint64(1))) & _M1
    return v


def _compact32(w: np.ndarray) -> np.ndarray:
    """Inverse of _spread32: the even bits of w (uint64) to bits 0..31."""
    w = w & _M1
    w = (w | (w >> np.uint64(1))) & _M2
    w = (w | (w >> np.uint64(2))) & _M4
    w = (w | (w >> np.uint64(4))) & _M8
    w = (w | (w >> np.uint64(8))) & _M16
    w = (w | (w >> np.uint64(16))) & _M32
    return w


def _interleave(a, b):
    a = np.asarray(a, dtype=np.int64).astype(np.uint64)
    b = np.asarray(b, dtype=np.int64).astype(np.uint64)
    s32 = np.uint64(32)
    lo = _spread32(a) | (_spread32(b) << np.uint64(1))
    hi = _spread32(a >> s32) | (_spread32(b >> s32) << np.uint64(1))
    return lo, hi


def interleave(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(alpha, beta) strings -> (lo, hi) uint64 words of the 128-bit determinant."""
    a, b = np.asarray(a), np.asarray(b)
    t = par.n_threads()
    if a.size < par.SERIAL_BELOW or t <= 1:
        return _interleave(a, b)
    lo = np.empty(a.size, dtype=np.uint64)
    hi = np.empty(a.size, dtype=np.uint64)

    def work(bd):
        lo[bd[0]:bd[1]], hi[bd[0]:bd[1]] = _interleave(a[bd[0]:bd[1]], b[bd[0]:bd[1]])

    par._run(work, par._bounds(a.size, 4 * t), t)
    return lo, hi


def deinterleave(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) uint64 words -> (alpha, beta) int64 strings."""
    lo = np.asarray(lo, dtype=np.uint64)
    hi = np.asarray(hi, dtype=np.uint64)
    s32 = np.uint64(32)
    one = np.uint64(1)
    a = _compact32(lo) | (_compact32(hi) << s32)
    b = _compact32(lo >> one) | (_compact32(hi >> one) << s32)
    return a.astype(np.int64), b.astype(np.int64)


def sorted_unique_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n, 2) uint64 rows (lo, hi), unique, in the solver's order (128-bit numeric)."""
    lo, hi = interleave(a, b)
    order = par.argsort(lo)
    order = par.take(order, par.argsort(par.take(hi, order)))
    lo, hi = par.take(lo, order), par.take(hi, order)
    del order
    if lo.size:
        keep = np.empty(lo.size, dtype=bool)
        keep[0] = True
        keep[1:] = (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
        lo, hi = lo[keep], hi[keep]
    return np.stack([lo, hi], axis=1)


def write_dets(path, a: np.ndarray, b: np.ndarray) -> int:
    """Write the solver input file; returns the number of (unique) determinants."""
    rows = sorted_unique_rows(a, b)
    np.ascontiguousarray(rows, dtype="<u8").tofile(path)
    return int(rows.shape[0])


def _wf_header(path) -> tuple[int, int]:
    with open(path, "rb") as fh:
        n, width = (int(x) for x in np.fromfile(fh, dtype="<u8", count=2))
    return n, width


def read_wf(path, norb: int, bit_length: int = 64):
    """Read sbd::SaveWavefunction file(s) -> (alpha, beta, coefficients). ``path`` is one file or a
    sequence of them (one per rank, read in that order and concatenated)."""
    paths = [path] if isinstance(path, (str, os.PathLike)) else list(path)
    heads = [_wf_header(p) for p in paths]
    total = sum(n for n, _ in heads)
    lo = np.zeros(total, dtype=np.uint64)
    hi = np.zeros(total, dtype=np.uint64)
    coef = np.empty(total, dtype=np.float64)
    pos = 0
    for p, (n, width) in zip(paths, heads):
        if n == 0:
            continue
        words = np.memmap(p, dtype="<u8", mode="r", offset=16, shape=(n, width))
        coef[pos:pos + n] = np.memmap(p, dtype="<f8", mode="r", offset=16 + 8 * n * width, shape=(n,))
        if bit_length == 64:
            lo[pos:pos + n] = words[:, 0]
            if width > 1:
                hi[pos:pos + n] = words[:, 1]
        else:
            for q in range(2 * norb):
                bit = (np.array(words[:, q // bit_length]) >> np.uint64(q % bit_length)) & np.uint64(1)
                if q < 64:
                    lo[pos:pos + n] |= bit << np.uint64(q)
                else:
                    hi[pos:pos + n] |= bit << np.uint64(q - 64)
        del words
        pos += n
    a = np.empty(total, dtype=np.int64)
    b = np.empty(total, dtype=np.int64)

    def work(bd):
        a[bd[0]:bd[1]], b[bd[0]:bd[1]] = deinterleave(lo[bd[0]:bd[1]], hi[bd[0]:bd[1]])

    par._run(work, par._bounds(total, 4 * par.n_threads()), par.n_threads())
    del lo, hi
    return a, b, coef


def write_wf(path, a: np.ndarray, b: np.ndarray, coef: np.ndarray, norb: int) -> None:
    """Write (alpha, beta, coefficients) in the sbd::SaveWavefunction layout (bit_length 64)."""
    lo, hi = interleave(a, b)
    width = 1 if 2 * norb <= 64 else 2
    with open(path, "wb") as fh:
        np.array([len(lo), width], dtype="<u8").tofile(fh)
        rows = np.stack([lo, hi], axis=1)[:, :width]
        np.ascontiguousarray(rows, dtype="<u8").tofile(fh)
        np.asarray(coef, dtype="<f8").tofile(fh)


def bool_rows(strings: np.ndarray, norb: int) -> np.ndarray:
    """int strings -> (n, norb) bool rows, column j = orbital norb - 1 - j (the TPB carryover rows)."""
    s = np.asarray(strings, dtype=np.int64)
    shifts = np.arange(norb - 1, -1, -1, dtype=np.int64)
    return ((s[:, None] >> shifts[None, :]) & 1).astype(bool)


def spin_halves(bitstrings: np.ndarray, norb: int) -> tuple[np.ndarray, np.ndarray]:
    """(beta-left, alpha-right) bool shots -> (alpha, beta) int strings."""
    weights = (np.int64(1) << np.arange(norb - 1, -1, -1, dtype=np.int64))
    beta = bitstrings[:, :norb].astype(np.int64) @ weights
    alpha = bitstrings[:, norb:].astype(np.int64) @ weights
    return alpha, beta


# ── keyed determinant sets ────────────────────────────────────────────────────

def _keys(a, b, universe):
    """Determinant keys idx(a) * M + idx(b) over a sorted string universe (all strings present)."""
    m = np.int64(len(universe))
    return par.searchsorted(universe, a).astype(np.int64) * m + par.searchsorted(universe, b)


def _unordered(a, b):
    return np.minimum(a, b), np.maximum(a, b)


def _swap_close(a, b):
    """Add (b, a) for every (a, b) with a != b (no dedup)."""
    off = a != b
    return np.concatenate([a, b[off]]), np.concatenate([b, a[off]])


def unique_dets(a, b):
    """Unique determinants (order of first occurrence not kept)."""
    if len(a) == 0:
        return np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    u = par.unique(a, b)
    k = par.unique(_keys(a, b, u))
    m = np.int64(len(u))
    return u[k // m], u[k % m]


def _group_max(keys, scores):
    """Unique keys and the max score of each."""
    order = par.argsort(keys)
    sk = par.take(keys, order)
    starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]]) if sk.size else np.empty(0, dtype=np.int64)
    return sk[starts], np.maximum.reduceat(par.take(scores, order), starts) if sk.size else np.empty(0)


def _take_unordered(ua, ub, score, n_dets):
    """Unordered pairs in descending score until n_dets determinants (2 per pair, 1 if a == b).
    Returns the determinants of both orientations and the scores of the pairs taken."""
    order = par.argsort(-score)
    cnt = np.where(par.take(ua, order) == par.take(ub, order), 1, 2)
    n_take = int(np.searchsorted(np.cumsum(cnt), n_dets, side="right"))
    sel = order[:n_take]
    xa, xb = _swap_close(ua[sel], ub[sel])
    return xa, xb, score[sel]


# ── carried determinants ──────────────────────────────────────────────────────

@dataclass
class GdbCarry:
    a: np.ndarray          # carried determinants (closed), |c|^2 descending
    b: np.ndarray
    c2: np.ndarray
    strings: np.ndarray    # every string of the previous solution, sorted
    weights: np.ndarray    # its weight w(s) = (sum_b |c(s, b)|^2 + sum_a |c(a, s)|^2) / 2
    dim: int               # dimension of the previous solution


def string_weights(a, b, c2):
    u = par.unique(a, b)
    inv = np.concatenate([par.searchsorted(u, a), par.searchsorted(u, b)])
    w = np.bincount(inv, weights=np.concatenate([c2, c2]), minlength=len(u)) / 2.0
    return u, w


def select_kept(a, b, c2, n_keep: int, closure: str = "swap"):
    """Top determinants by |c|^2, closed under alpha <-> beta exchange, at most n_keep of them;
    only determinants with |c|^2 > 0 (a pair counts if either orientation has it) are kept
    (closure "2x2" also adds (a, a) and (b, b) for every kept (a, b), beyond n_keep, with score 0).
    Returns (a, b, c2) in descending |c|^2 (an exchange partner gets the pair's max)."""
    c2 = np.asarray(c2, dtype=np.float64)
    nz = c2 > 0
    ua, ub = _unordered(np.asarray(a, dtype=np.int64)[nz], np.asarray(b, dtype=np.int64)[nz])
    c2 = c2[nz]
    u = par.unique(ua, ub)
    keys, gmax = _group_max(_keys(ua, ub, u), c2)
    m = np.int64(len(u))
    ka, kb, kc = _take_unordered(u[keys // m], u[keys % m], gmax, n_keep)
    off = ka != kb
    kc = np.concatenate([kc, kc[off[: kc.size]]])
    if closure == "2x2":
        da = par.unique(ka, kb)
        dk = np.isin(da, ka[ka == kb])                       # diagonals already kept
        da = da[~dk]
        ka = np.concatenate([ka, da])
        kb = np.concatenate([kb, da])
        kc = np.concatenate([kc, np.zeros(da.size)])
    order = par.argsort(-kc)
    return par.take(ka, order), par.take(kb, order), par.take(kc, order)


def origin_weights(a, b, c2, strings, weights, origin) -> dict:
    """Weight of the solved vector by origin. ``origin`` = dict(a, b, codes) of the subspace (codes
    index DET_ORIGINS) and optionally strings = (strings, codes in STRING_ORIGINS, predicted
    weight). Returns {"det": {name: sum |c|^2}, "string": {name: (n, predicted, actual,
    spearman(predicted, actual))}}."""
    oa, ob = np.asarray(origin["a"], dtype=np.int64), np.asarray(origin["b"], dtype=np.int64)
    u = par.unique(oa, ob, a, b)
    ok = _keys(oa, ob, u)
    order = par.argsort(ok)
    ok, oc = par.take(ok, order), par.take(np.asarray(origin["codes"]), order)
    del order
    wk = _keys(a, b, u)
    pos = np.minimum(par.searchsorted(ok, wk), ok.size - 1)
    code = np.where(par.take(ok, pos) == wk, par.take(oc, pos), -1)
    del ok, oc, wk, pos
    out = {"det": {name: float(c2[code == k].sum()) for k, name in enumerate(DET_ORIGINS)
                   if np.any(np.asarray(origin["codes"]) == k)}}
    if origin.get("strings") is not None:
        from scipy.stats import spearmanr

        su, sc, sp = origin["strings"]
        actual = _lookup(strings, weights, su)
        out["string"] = {}
        for k, name in enumerate(STRING_ORIGINS):
            m = sc == k
            if not m.any():
                continue
            rho = float(spearmanr(sp[m], actual[m])[0]) if m.sum() > 2 else float("nan")
            out["string"][name] = (int(m.sum()), float(sp[m].sum()), float(actual[m].sum()), rho)
    return out


def make_carry(wf_path, norb: int, rho: float, out_path, *, closure: str = "swap",
               bit_length: int = 64, origin: dict | None = None) -> dict:
    """Read the solved vector (``wf_path``: one file or the files of all ranks), write the carried
    determinants + string weights to ``out_path``. ``origin``: see origin_weights (its result is
    returned under "origin")."""
    a, b, c = read_wf(wf_path, norb, bit_length)
    c2 = c * c
    dim = len(c2)
    strings, weights = string_weights(a, b, c2)
    origin_stats = origin_weights(a, b, c2, strings, weights, origin) if origin is not None else None
    ka, kb, kc = select_kept(a, b, c2, int(rho * dim), closure=closure)
    tmp = str(out_path) + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, a=ka, b=kb, c2=kc.astype(np.float64), strings=strings, weights=weights,
                 dim=np.int64(dim))
    os.replace(tmp, out_path)
    return dict(dim=dim, kept=len(ka), kept_weight=float(kc.sum()) / max(float(c2.sum()), 1e-300),
                nonzero=int((c2 > 0).sum()), n_strings=int(len(strings)), origin=origin_stats,
                top_strings=strings[np.argsort(-weights, kind="stable")])


def load_carry(path) -> GdbCarry:
    with np.load(path) as z:
        return GdbCarry(a=z["a"], b=z["b"], c2=z["c2"], strings=z["strings"], weights=z["weights"],
                        dim=int(z["dim"]))


# ── determinant-level Fock singles ───────────────────────────────────────────

def _occ_bits(s, norb):
    return ((np.asarray(s, dtype=np.int64)[:, None] >> np.arange(norb, dtype=np.int64)[None, :]) & 1)


def _fock_tensors(h1, eri):
    """J[p, q, j] = (pq|jj) and (J - K)[p, q, j] with K[p, q, j] = (pj|jq), flattened (pq, j)."""
    norb = h1.shape[0]
    jt = np.einsum("pqjj->pqj", eri).reshape(norb * norb, norb)
    kt = np.einsum("pjjq->pqj", eri).reshape(norb * norb, norb)
    return np.ascontiguousarray(jt), np.ascontiguousarray(jt - kt)


# Denominator floor of the first-order amplitude (Hartree): keeps near-degenerate orbital pairs
# from producing unbounded estimates.
PT_GAP_MIN = 0.05


def _singles(pa, pb, pc, h1, jt, jmk, norb, batch: int = 4096):
    """Single excitations of the parents and their first-order amplitudes
    |c_D F_ai(D)| / max(|F_aa(D) - F_ii(D)|, PT_GAP_MIN) (no dedup)."""
    out = []
    for s0 in range(0, len(pa), batch):
        ba, bb = pa[s0:s0 + batch], pb[s0:s0 + batch]
        na = _occ_bits(ba, norb).astype(np.float64)
        nb = _occ_bits(bb, norb).astype(np.float64)
        amp = np.sqrt(np.asarray(pc[s0:s0 + batch], dtype=np.float64))
        for same, other, s_same, s_other, flip in ((na, nb, ba, bb, False), (nb, na, bb, ba, True)):
            f = h1[None] + (same @ jmk.T + other @ jt.T).reshape(-1, norb, norb)
            occ = same.astype(bool)
            mask = (~occ)[:, :, None] & occ[:, None, :]       # [parent, a (virtual), i (occupied)]
            par, av, io = np.nonzero(mask)
            diag = np.diagonal(f, axis1=1, axis2=2)
            gap = np.maximum(np.abs(diag[par, av] - diag[par, io]), PT_GAP_MIN)
            score = amp[par] * np.abs(f[par, av, io]) / gap
            child = s_same[par] - (np.int64(1) << io.astype(np.int64)) + (np.int64(1) << av.astype(np.int64))
            keep = score > 0
            if flip:
                out.append((s_other[par][keep], child[keep], score[keep]))
            else:
                out.append((child[keep], s_other[par][keep], score[keep]))
    if not out:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0)
    return tuple(np.concatenate([o[k] for o in out]) for k in range(3))


def _member(sorted_u, x):
    """x in sorted_u (elementwise)."""
    if len(sorted_u) == 0:
        return np.zeros(len(x), dtype=bool)
    i = np.minimum(par.searchsorted(sorted_u, x), len(sorted_u) - 1)
    return par.take(sorted_u, i) == x


def fock_candidates(parent_a, parent_b, parent_c2, present_a, present_b, n_target: int, h1, eri,
                    norb: int, chunk0: int | None = None):
    """Distinct determinant-level Fock singles of the parents (|c|^2 descending) absent from the
    present set (closed under alpha <-> beta exchange), as unordered pairs (a <= b) with the max
    first-order amplitude over parents. Parents are taken in growing chunks until the candidates
    cover ``n_target`` determinants or the parents run out. Returns (a, b, amplitude, info)."""
    empty = np.empty(0, dtype=np.int64)
    pa = np.asarray(parent_a, dtype=np.int64)
    pb = np.asarray(parent_b, dtype=np.int64)
    pc = np.asarray(parent_c2, dtype=np.float64)
    pos = pc > 0
    pa, pb, pc = pa[pos], pb[pos], pc[pos]
    info = dict(n_parents=0, n_candidates=0, n_absent=0)
    if n_target <= 0 or pa.size == 0:
        return empty, empty, np.empty(0), info
    h1 = np.asarray(h1, dtype=np.float64)
    jt, jmk = _fock_tensors(h1, np.asarray(eri, dtype=np.float64))
    n_el = int(bin(int(pa[0])).count("1"))
    per_parent = max(2 * n_el * (norb - n_el), 1)
    chunk = chunk0 or max(64, -(-n_target // per_parent))

    pa_, pb_ = np.asarray(present_a, dtype=np.int64), np.asarray(present_b, dtype=np.int64)
    pu = par.unique(pa_, pb_)
    pkeys = par.sort(_keys(pa_, pb_, pu))

    def absent_mask(xa, xb):
        both = _member(pu, xa) & _member(pu, xb)
        out = np.ones(xa.size, dtype=bool)
        if both.any() and pkeys.size:
            k = par.searchsorted(pu, xa[both]).astype(np.int64) * np.int64(len(pu)) + par.searchsorted(pu, xb[both])
            out[both] = ~_member(pkeys, k)
        return out

    ga = gb = empty
    gs = np.empty(0)
    done = 0
    while True:
        sl = slice(done, min(done + chunk, pa.size))
        xa, xb, xs = _singles(pa[sl], pb[sl], pc[sl], h1, jt, jmk, norb)
        done = sl.stop
        ua, ub = _unordered(xa, xb)
        keep = absent_mask(ua, ub)
        info["n_candidates"] += int(xa.size)
        ca = np.concatenate([ga, ua[keep]]); cb = np.concatenate([gb, ub[keep]])
        cs = np.concatenate([gs, xs[keep]])
        if ca.size:
            uu = par.unique(ca, cb)
            keys, gs = _group_max(_keys(ca, cb, uu), cs)
            m = np.int64(len(uu))
            ga, gb = uu[keys // m], uu[keys % m]
        n_dets = int(np.where(ga == gb, 1, 2).sum())
        if n_dets >= n_target or done >= pa.size:
            break
        chunk *= 2
    info["n_parents"] = done
    info["n_absent"] = n_dets
    return ga, gb, gs, info


def det_fock_inject(parent_a, parent_b, parent_c2, present_a, present_b, cap: int, h1, eri,
                    norb: int, chunk0: int | None = None, allowed: np.ndarray | None = None):
    """Determinant-level Fock singles (fock_candidates) taken in descending first-order amplitude
    up to ``cap`` determinants (closed under alpha <-> beta exchange); with ``allowed`` (sorted
    strings) only candidates whose two strings are both in it. Returns (a, b, info)."""
    ga, gb, gs, info = fock_candidates(parent_a, parent_b, parent_c2, present_a, present_b, cap,
                                       h1, eri, norb, chunk0)
    info.update(n_added=0, smin=0.0, smax=0.0, n_allowed=int(ga.size))
    if allowed is not None and ga.size:
        ok = _member(allowed, ga) & _member(allowed, gb)
        ga, gb, gs = ga[ok], gb[ok], gs[ok]
        info["n_allowed"] = int(ga.size)
    fa, fb, taken = _take_unordered(ga, gb, gs, cap)
    info["n_added"] = int(fa.size)
    if taken.size:
        info["smax"] = float(taken[0])
        info["smin"] = float(taken[-1])
    return fa, fb, info


# ── trim: fill by string-pair weight ─────────────────────────────────────────

def topk_pairs(weights: np.ndarray, n_dets: int, exclude_keys: np.ndarray):
    """String-index pairs (i, j) in descending weights[i] * weights[j], both orientations, at most
    n_dets determinants, skipping unordered pairs whose key min(i,j) * n + max(i,j) is in the
    sorted ``exclude_keys``. Only strings with positive weight take part; among pairs of equal
    score the lower string ranks come first. Returns (i, j) int64 arrays."""
    w = np.asarray(weights, dtype=np.float64)
    n = np.int64(len(w))
    empty = np.empty(0, dtype=np.int64)
    exclude_keys = np.asarray(exclude_keys, dtype=np.int64)
    if n_dets <= 0:
        return empty, empty
    order = np.argsort(-w, kind="stable")
    ws = w[order]
    m = int((ws > 0).sum())
    if m == 0:
        return empty, empty
    ws = ws[:m]
    neg = -ws                                                  # ascending, for searchsorted
    # unordered pairs to enumerate: enough even if every excluded pair and every diagonal pair
    # (one determinant each) falls into the enumerated set
    need = -(-n_dets // 2) + m + int(exclude_keys.size) + 1
    ar = np.arange(m)

    def reach(tau):
        # for each rank r1, the last rank r2 with ws[r1] * ws[r2] >= tau (ws descending)
        return np.searchsorted(neg, -tau / ws, side="right") - 1

    def lengths(last):
        return np.maximum(last - ar + 1, 0)

    if m * (m + 1) // 2 <= need:
        last = np.full(m, m - 1)
    else:
        lo, hi = 2 * np.log(ws[-1]), 2 * np.log(ws[0]) + 1.0   # count(e^lo) = all, count(e^hi) = 0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if lengths(reach(np.exp(mid))).sum() >= need:
                lo = mid
            else:
                hi = mid
        last_hi = reach(np.exp(hi))                            # strictly above the cut: < need pairs
        last_lo = reach(np.exp(lo))                            # down to the cut: >= need pairs
        # pairs between the two (ties at the cut) only as many as still needed, lowest r1 first
        extra = np.maximum(last_lo - np.maximum(last_hi, ar - 1), 0)
        short = need - int(lengths(last_hi).sum())
        extra = np.minimum(extra, np.maximum(short - (np.cumsum(extra) - extra), 0))
        last = np.maximum(last_hi, ar - 1) + extra
    lens = lengths(last)
    r1 = np.repeat(ar.astype(np.int64), lens)
    starts = np.cumsum(lens) - lens
    r2 = r1 + (np.arange(int(lens.sum()), dtype=np.int64) - np.repeat(starts, lens))
    i, j = order[r1].astype(np.int64), order[r2].astype(np.int64)
    ui, uj = np.minimum(i, j), np.maximum(i, j)
    if exclude_keys.size:
        k = ui * n + uj
        p = par.searchsorted(exclude_keys, k)
        hit = (p < exclude_keys.size) & (par.take(exclude_keys, np.minimum(p, exclude_keys.size - 1)) == k)
        ui, uj, r1, r2 = ui[~hit], uj[~hit], r1[~hit], r2[~hit]
    xa, xb, _ = _take_unordered(ui, uj, ws[r1] * ws[r2], n_dets)
    return xa, xb


def recovered_strings(bitstrings_post, probs_post, norb: int):
    """Recovered strings (alpha and beta halves pooled, as subsample_close_shell) and their
    probabilities p (sorted by string)."""
    if len(bitstrings_post) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0)
    alpha, beta = spin_halves(np.asarray(bitstrings_post), norb)
    u, inv = np.unique(np.concatenate([alpha, beta]), return_inverse=True)
    p = np.bincount(inv, weights=np.tile(np.asarray(probs_post, dtype=np.float64), 2) / 2.0,
                    minlength=len(u))
    return u, p


def weight_scale(u, p, ref_strings, ref_weights) -> float:
    """lambda = the median of w / p over the recovered strings u that also have a positive weight
    w in (ref_strings, ref_weights); 1 if none. lambda * p is then on the scale of w."""
    if ref_strings is None or len(ref_strings) == 0 or len(u) == 0:
        return 1.0
    idx = np.searchsorted(ref_strings, u)
    idx_c = np.minimum(idx, len(ref_strings) - 1)
    hit = (idx < len(ref_strings)) & (ref_strings[idx_c] == u)
    wr = np.where(hit, ref_weights[idx_c], 0.0)
    ok = (wr > 0) & (p > 0)
    return float(np.median(wr[ok] / p[ok])) if ok.any() else 1.0


def new_cr_strings(u, p, n_elec: int, exclude: np.ndarray, n_new: int, rng):
    """Draw up to n_new of the recovered strings (u, p) not in ``exclude`` and not HF, without
    replacement with probability ~ p. Returns (strings, p)."""
    if n_new <= 0 or len(u) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0)
    hf = (1 << n_elec) - 1
    mask = (u != hf) & ~np.isin(u, exclude)
    cands, pc = u[mask], p[mask]
    if cands.size > n_new:
        pick = rng.choice(cands.size, size=n_new, replace=False, p=pc / pc.sum())
        return cands[pick], pc[pick]
    return cands, pc


# Origin codes of the subspace determinants (logged with the weight they get in the solution).
DET_ORIGINS = ("kept", "fock", "pair", "pair_cr", "sample")
# Origin codes of the trim subspace's strings.
STRING_ORIGINS = ("kept", "old", "fock", "cr")


def _lookup(keys, vals, x):
    """vals at x for x in the sorted keys, 0 elsewhere."""
    keys = np.asarray(keys)
    if len(keys) == 0:
        return np.zeros(len(x))
    idx = np.minimum(np.searchsorted(keys, x), len(keys) - 1)
    return np.where(keys[idx] == x, np.asarray(vals, dtype=np.float64)[idx], 0.0)


def _pair_string_weights(a, b, w):
    """Per-string sum of w over the unordered pairs (a, b), counted for both strings when a != b."""
    if len(a) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0)
    off = a != b
    bo = b[off]
    u = par.unique(a, bo)
    inv = np.concatenate([par.searchsorted(u, a), par.searchsorted(u, bo)])
    return u, np.bincount(inv, weights=np.concatenate([w, w[off]]), minlength=len(u))


def trim_basis(carry: GdbCarry, dim: int, n_elec: int, cr_strings: np.ndarray,
               lam: float = 1.0, *, floor: tuple | None = None, fock: tuple | None = None,
               smax: int = 0):
    """Subspace of the trim arm after the first solve: the carried determinants and HF, the Fock
    singles (``fock`` = (h1, eri, norb, cap), or None) and string pairs by weight up to ``dim``.

    Strings. With ``smax`` > 0 the subspace uses at most smax distinct strings: the
    configuration-recovery strings ``cr_strings`` are a separate quota, and the other smax - |CR|
    slots go to HF and to the candidates in descending predicted weight = the previous solution's
    weight w(s) plus, for strings of Fock candidates, the sum of their candidates' squared
    first-order amplitudes. The carried determinants, the Fock determinants and the pairs then use
    only the chosen strings. smax = 0: every string of the previous solution and of the Fock
    candidates.

    Pairs: in descending w'(s) w'(t), w' = predicted weight + lambda * p(s), p from ``floor`` =
    (recovered strings, probabilities), so recovered strings can pair even where the previous
    coefficients vanish.

    Returns (a, b, codes, info): codes index DET_ORIGINS; info["strings"] = (strings, origin code
    in STRING_ORIGINS, predicted weight w') for the subspace's strings."""
    empty = np.empty(0, dtype=np.int64)
    hf = np.int64((1 << n_elec) - 1)
    ka, kb = carry.a, carry.b
    if not np.any((ka == hf) & (kb == hf)):
        ka, kb = np.concatenate([[hf], ka]), np.concatenate([[hf], kb])
    info = dict(kept=0, kept_dropped=0, fock=0, pairs=0, lam=float(lam), n_strings=0, n_cr=0,
                n_kept_strings=0, n_old=0, n_fock_strings=0, fock_info=None)

    # Fock candidates (absent from the carried set) and the predicted weight of their strings
    ga = gb = empty
    gs = np.empty(0)
    if fock is not None:
        h1, eri, norb, cap = fock
        ga, gb, gs, info["fock_info"] = fock_candidates(carry.a, carry.b, carry.c2, ka, kb, cap,
                                                         h1, eri, norb)
    fu, fw = _pair_string_weights(ga, gb, gs * gs)

    # the subspace's strings: CR quota + the rest by predicted weight
    s_carry = par.unique(ka, kb)
    cr = np.setdiff1d(np.asarray(cr_strings, dtype=np.int64), np.union1d(carry.strings, s_carry))
    cand = np.setdiff1d(np.union1d(np.union1d(carry.strings, s_carry), fu), cr)
    if smax:
        w_cand = _lookup(carry.strings, carry.weights, cand) + _lookup(fu, fw, cand)
        w_cand[cand == hf] = np.inf
        free = max(int(smax) - cr.size, 1)
        pick = np.flatnonzero(w_cand > 0)
        pick = pick[np.argsort(-w_cand[pick], kind="stable")[:free]]
        chosen = np.sort(cand[pick])
    else:
        chosen = cand
    pool = np.unique(np.concatenate([chosen, cr]))

    # carried determinants within the chosen strings
    ok = _member(pool, ka) & _member(pool, kb)
    info["kept_dropped"] = int((~ok).sum())
    ka, kb = ka[ok], kb[ok]
    info["kept"] = int(ka.size)
    s_kept = par.unique(ka, kb)
    old = _member(np.asarray(carry.strings), pool)
    s_codes = np.where(_member(s_kept, pool), 0, np.where(_member(cr, pool), 3, np.where(old, 1, 2)))
    info["n_strings"] = int(pool.size)
    info["n_kept_strings"] = int((s_codes == 0).sum())
    info["n_cr"] = int((s_codes == 3).sum())
    info["n_old"] = int((s_codes == 1).sum())
    info["n_fock_strings"] = int((s_codes == 2).sum())

    # Fock determinants within the chosen strings
    fa = fb = empty
    if fock is not None:
        ok = _member(pool, ga) & _member(pool, gb)
        fa, fb, taken = _take_unordered(ga[ok], gb[ok], gs[ok], cap)
        info["fock"] = int(fa.size)
        info["fock_info"].update(n_allowed=int(ok.sum()),
                                 smax=float(taken[0]) if taken.size else 0.0,
                                 smin=float(taken[-1]) if taken.size else 0.0)

    # pairs by predicted weight (+ lambda * p)
    w_pool = _lookup(carry.strings, carry.weights, pool) + _lookup(fu, fw, pool)
    if floor is not None:
        w_pool = w_pool + lam * _lookup(np.asarray(floor[0]), np.asarray(floor[1]), pool)
    info["n_weighted"] = int((w_pool > 0).sum())
    present_a = np.concatenate([ka, fa])
    present_b = np.concatenate([kb, fb])
    pi, pj = par.searchsorted(pool, present_a), par.searchsorted(pool, present_b)
    n = np.int64(pool.size)
    excl = par.unique(np.minimum(pi, pj).astype(np.int64) * n + np.maximum(pi, pj))
    del pi, pj
    i, j = topk_pairs(w_pool, int(dim) - int(present_a.size), excl)
    info["pairs"] = int(i.size)
    is_cr = s_codes == 3
    codes = np.concatenate([np.zeros(ka.size, np.int8), np.ones(fa.size, np.int8),
                            np.where(is_cr[i] | is_cr[j], 3, 2).astype(np.int8)])
    info["strings"] = (pool, s_codes.astype(np.int8), w_pool)
    return (np.concatenate([present_a, pool[i]]), np.concatenate([present_b, pool[j]]), codes, info)


# ── pair: 2 x 2 products of the recovered shots ──────────────────────────────

def pair_basis(bitstrings_post, norb: int, n_elec: int, carry: GdbCarry | None, *, dmax: int = 0,
               fock: tuple | None = None, rng=None):
    """Subspace of the pair arm: (a, b), (b, a), (a, a), (b, b) of every recovered shot, the
    carried determinants and HF. ``dmax`` > 0 caps the dimension by dropping sample determinants
    at random (an exchange pair at a time). ``fock`` = (h1, eri, fmax): determinant-level Fock
    singles of the carried determinants, at most fmax * (sample determinants), each replacing a
    dropped sample determinant so the dimension stays. Returns (a, b, codes, info), codes index
    DET_ORIGINS (kept = carried / HF, fock, sample)."""
    alpha, beta = spin_halves(np.asarray(bitstrings_post), norb)
    sa, sb = unique_dets(np.concatenate([alpha, beta, alpha, beta]),
                         np.concatenate([beta, alpha, alpha, beta]))
    hf = np.int64((1 << n_elec) - 1)
    ca = cb = np.empty(0, dtype=np.int64)
    if carry is not None:
        ca, cb = carry.a, carry.b
    fixed_a, fixed_b = unique_dets(np.concatenate([ca, [hf]]), np.concatenate([cb, [hf]]))
    # sample-only determinants (not carried, not HF)
    u = par.unique(sa, sb, fixed_a, fixed_b)
    fk = par.sort(_keys(fixed_a, fixed_b, u))
    sk = _keys(sa, sb, u)
    pos = np.minimum(np.searchsorted(fk, sk), fk.size - 1)
    in_fixed = fk[pos] == sk
    sa, sb = sa[~in_fixed], sb[~in_fixed]
    n_sample = int(sa.size)
    info = dict(sample=n_sample, carried=int(fixed_a.size), fock=0, dropped=0, fock_info=None)

    def drop(xa, xb, n_drop):
        # remove at least n_drop sample determinants (an exchange pair at a time)
        if n_drop <= 0:
            return xa, xb
        ua, ub = _unordered(xa, xb)
        uu = par.unique(ua, ub)
        keys = par.unique(_keys(ua, ub, uu))
        m = np.int64(len(uu))
        ga, gb = uu[keys // m], uu[keys % m]
        perm = rng.permutation(ga.size)
        cnt = np.where(ga[perm] == gb[perm], 1, 2)
        n_cut = int(np.searchsorted(np.cumsum(cnt), n_drop, side="left")) + 1
        return _swap_close(ga[perm[n_cut:]], gb[perm[n_cut:]])

    if dmax and fixed_a.size + sa.size > dmax:
        sa, sb = drop(sa, sb, int(fixed_a.size + sa.size - dmax))
    fa = fb = np.empty(0, dtype=np.int64)
    if fock is not None and carry is not None:
        h1, eri, fmax = fock
        fa, fb, finfo = det_fock_inject(carry.a, carry.b, carry.c2,
                                        np.concatenate([fixed_a, sa]), np.concatenate([fixed_b, sb]),
                                        int(fmax * sa.size), h1, eri, norb)
        info["fock"] = int(fa.size)
        info["fock_info"] = finfo
        sa, sb = drop(sa, sb, int(fa.size))
    info["dropped"] = n_sample - int(sa.size)
    a = np.concatenate([fixed_a, fa, sa])
    b = np.concatenate([fixed_b, fb, sb])
    codes = np.concatenate([np.zeros(fixed_a.size, np.int8), np.ones(fa.size, np.int8),
                            np.full(sa.size, 4, np.int8)])
    info["dim"] = int(a.size)
    return a, b, codes, info
