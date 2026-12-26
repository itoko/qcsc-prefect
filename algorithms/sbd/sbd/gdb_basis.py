"""Subspaces in the general determinant basis (sbd::gdb).

A determinant is a pair (a, b) of alpha / beta strings (int64, bit p = orbital p, as everywhere in
sqd.py). The gdb solver (native/main_gdb.cc) takes rows of two uint64 words (lo, hi) of one 128-bit
value in which bit 2p is alpha orbital p and bit 2p + 1 is beta orbital p, and writes the solved
vector with sbd::SaveWavefunction.

Alpha <-> beta exchange closure (``GDB_CLOSURE``):

* ``swap``: (b, a) is in the subspace whenever (a, b) is; alpha and beta draw on one string set
  (needs N_alpha = N_beta). The default for N_alpha = N_beta with the trim arm.
* ``2x2``: ``swap`` plus (a, a) and (b, b); the default for N_alpha = N_beta with the pair arm.
* ``none``: no closure; alpha and beta strings are kept, weighted and sampled separately. The
  default (and the only choice) for N_alpha != N_beta.

With the same alpha and beta integrals, ``swap`` / ``2x2`` give the subspaces of the restricted
path; with unrestricted orbitals the exchange is not a symmetry of H, so ``none`` is the natural
choice there.

Two ways to build the next subspace from the previous solution (``SBD_BASIS=gdb``, ``GDB_CR``):

* ``trim``: the first solve is the alpha x beta product of the string list the TPB path would draw.
  Later solves use at most ``GDB_SMAX`` distinct strings (per spin with closure ``none``): isqrt(D)
  new configuration-recovery strings (a separate quota; per spin with ``none``) plus the strings of
  highest predicted weight (previous string weight + squared first-order amplitudes of the Fock
  candidates). Within them: the top ``GDB_RHO * D`` determinants of the previous solution by |c|^2
  (closed as above), the determinant-level Fock singles (``GDB_FOCK=det``), and string pairs (s, t)
  in the order of w'(s) * w'(t), w' = predicted weight + lambda * p for the recovered strings (p
  their sampled probability), up to the budget D. With ``none``, s is an alpha and t a beta string.
* ``pair``: the products of every recovered shot (a, b) under the closure ({a, b} x {a, b} for
  ``2x2``, (a, b) and (b, a) for ``swap``, (a, b) for ``none``), plus the carried determinants
  (same closure) and HF; the dimension is whatever this gives.

Determinant-level Fock singles: parents are carried determinants D = (a, b) in |c|^2 order,
candidates their single excitations (a', b) and (a, b'), ranked by the first-order amplitude
|c_D F_ai(D)| / max(|F_aa(D) - F_ii(D)|, PT_GAP_MIN) with
F^alpha_pq = h^alpha_pq + sum_{j in occ_a} [(pq|jj)_aa - (pj|jq)_aa] + sum_{j in occ_b} (pq|jj)_ab
F^beta_pq  = h^beta_pq  + sum_{j in occ_b} [(pq|jj)_bb - (pj|jq)_bb] + sum_{j in occ_a} (jj|pq)_ab
((pq|rs)_ab: p, q alpha and r, s beta orbitals; all blocks equal for restricted integrals),
F_ai(D) = <D'|H|D> up to sign. Candidates not in the subspace are added in that order up to the
cap, closed as above.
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
    closure: str = ""    # "swap" | "2x2" | "none" | "" (resolve_closure picks the default)


CLOSURES = ("swap", "2x2", "none")


def resolve_closure(cfg: GdbConfig, n_alpha: int, n_beta: int) -> str:
    """The exchange closure to use: ``cfg.closure``, or by default ``swap`` (trim) / ``2x2``
    (pair) for N_alpha = N_beta and ``none`` otherwise."""
    if not cfg.closure:
        if n_alpha != n_beta:
            return "none"
        return "2x2" if cfg.cr == "pair" else "swap"
    if cfg.closure != "none" and n_alpha != n_beta:
        raise ValueError(f"GDB_CLOSURE={cfg.closure} needs N_alpha = N_beta "
                         f"(got {n_alpha}, {n_beta}); use none")
    return cfg.closure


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
    closure = os.environ.get("GDB_CLOSURE", "").strip().lower()
    if closure not in ("", *CLOSURES):
        raise ValueError(f"GDB_CLOSURE must be swap, 2x2 or none (got {closure})")
    return GdbConfig(cr=cr, rho=rho, fock=fock, fmax=fmax,
                     dmax=int(float(os.environ.get("GDB_DMAX", "").strip() or 0)),
                     new_strings=new_strings,
                     smax=int(float(os.environ.get("GDB_SMAX", "").strip() or 0)),
                     state_dir=os.environ.get("GDB_STATE_DIR", "").strip(),
                     closure=closure)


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


def _pair_keys(a, b, ua, ub):
    """Ordered determinant keys idx_a(a) * |ub| + idx_b(b) over the sorted alpha / beta string
    universes ua / ub (all strings present)."""
    return par.searchsorted(ua, a).astype(np.int64) * np.int64(len(ub)) + par.searchsorted(ub, b)


def _take_ordered(a, b, score, n_dets):
    """Determinants (a, b) in descending score (stable), at most n_dets of them; returns them
    and their scores."""
    sel = par.argsort(-score)[: max(int(n_dets), 0)]
    return par.take(a, sel), par.take(b, sel), par.take(score, sel)


def _string_sums(s, w):
    """Sorted unique strings of s and the sum of w over each."""
    if len(s) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0)
    u = par.unique(s)
    return u, np.bincount(par.searchsorted(u, s), weights=w, minlength=len(u))


# ── carried determinants ──────────────────────────────────────────────────────

@dataclass
class GdbCarry:
    a: np.ndarray          # carried determinants (closed), |c|^2 descending
    b: np.ndarray
    c2: np.ndarray
    strings: np.ndarray    # every string of the previous solution, sorted
    weights: np.ndarray    # its weight w(s) = (sum_b |c(s, b)|^2 + sum_a |c(a, s)|^2) / 2
    dim: int               # dimension of the previous solution
    # per spin (closure "none"): alpha strings with w_a(s) = sum_b |c(s, b)|^2, beta likewise;
    # None in files written with a closure: then both are (strings, weights)
    strings_a: np.ndarray | None = None
    weights_a: np.ndarray | None = None
    strings_b: np.ndarray | None = None
    weights_b: np.ndarray | None = None

    def spin_strings(self):
        """((alpha strings, weights), (beta strings, weights))."""
        if self.strings_a is None:
            return (self.strings, self.weights), (self.strings, self.weights)
        return (self.strings_a, self.weights_a), (self.strings_b, self.weights_b)


def string_weights(a, b, c2):
    u = par.unique(a, b)
    inv = np.concatenate([par.searchsorted(u, a), par.searchsorted(u, b)])
    w = np.bincount(inv, weights=np.concatenate([c2, c2]), minlength=len(u)) / 2.0
    return u, w


def spin_string_weights(a, b, c2):
    """Per-spin string weights: (alpha strings, w_a, beta strings, w_b) with
    w_a(s) = sum_b |c(s, b)|^2 and w_b(t) = sum_a |c(a, t)|^2."""
    c2 = np.asarray(c2, dtype=np.float64)
    ua, wa = _string_sums(np.asarray(a, dtype=np.int64), c2)
    ub, wb = _string_sums(np.asarray(b, dtype=np.int64), c2)
    return ua, wa, ub, wb


def select_kept(a, b, c2, n_keep: int, closure: str = "swap"):
    """Top determinants by |c|^2, closed under alpha <-> beta exchange, at most n_keep of them;
    only determinants with |c|^2 > 0 (a pair counts if either orientation has it) are kept
    (closure "2x2" also adds (a, a) and (b, b) for every kept (a, b), beyond n_keep, with score 0;
    closure "none": the top n_keep determinants as they are).
    Returns (a, b, c2) in descending |c|^2 (an exchange partner gets the pair's max)."""
    c2 = np.asarray(c2, dtype=np.float64)
    nz = c2 > 0
    if closure == "none":
        return _take_ordered(np.asarray(a, dtype=np.int64)[nz], np.asarray(b, dtype=np.int64)[nz],
                             c2[nz], n_keep)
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
    weight), compared with the shared-string weights (strings, weights), or spin_strings = that
    triple for alpha and for beta, compared with the per-spin weights of (a, b, c2). Returns
    {"det": {name: sum |c|^2}, "string": {name: (n, predicted, actual,
    spearman(predicted, actual))}} (with spin_strings over the strings of both spins)."""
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
    triples = None
    if origin.get("strings") is not None:
        su, sc, sp = origin["strings"]
        triples = [(sc, sp, _lookup(strings, weights, su))]
    elif origin.get("spin_strings") is not None:
        ua, wa, ub, wb = spin_string_weights(a, b, c2)
        triples = [(sc, sp, _lookup(ref, w, su))
                   for (su, sc, sp), (ref, w) in zip(origin["spin_strings"], ((ua, wa), (ub, wb)))]
    if triples is not None:
        from scipy.stats import spearmanr

        sc, sp, actual = (np.concatenate([t[k] for t in triples]) for k in range(3))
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
    determinants + string weights (with closure "none" also the per-spin string weights) to
    ``out_path``. ``origin``: see origin_weights (its result is returned under "origin").
    "top_strings" are the strings by weight; with closure "none" "top_strings_a" / "top_strings_b"
    the alpha / beta strings by their per-spin weights."""
    a, b, c = read_wf(wf_path, norb, bit_length)
    c2 = c * c
    dim = len(c2)
    strings, weights = string_weights(a, b, c2)
    spin = {}
    if closure == "none":
        ua, wa, ub, wb = spin_string_weights(a, b, c2)
        spin = dict(strings_a=ua, weights_a=wa, strings_b=ub, weights_b=wb)
    origin_stats = origin_weights(a, b, c2, strings, weights, origin) if origin is not None else None
    ka, kb, kc = select_kept(a, b, c2, int(rho * dim), closure=closure)
    tmp = str(out_path) + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, a=ka, b=kb, c2=kc.astype(np.float64), strings=strings, weights=weights,
                 dim=np.int64(dim), **spin)
    os.replace(tmp, out_path)
    out = dict(dim=dim, kept=len(ka), kept_weight=float(kc.sum()) / max(float(c2.sum()), 1e-300),
               nonzero=int((c2 > 0).sum()), n_strings=int(len(strings)), origin=origin_stats,
               top_strings=strings[np.argsort(-weights, kind="stable")])
    if spin:
        out.update(n_strings_a=int(len(ua)), n_strings_b=int(len(ub)),
                   top_strings_a=ua[np.argsort(-wa, kind="stable")],
                   top_strings_b=ub[np.argsort(-wb, kind="stable")])
    return out


def determinant_bitstring(a: int, b: int, norb: int) -> str:
    """(alpha, beta) strings as main_gdb's --initial_determinant_bitstring: spin orbital 2p is
    alpha p and 2p + 1 beta p (the dets.bin layout of interleave), most significant bit first
    (sbd::makestring)."""
    lo, hi = _interleave(np.array([a]), np.array([b]))
    return format(int(lo[0]) | (int(hi[0]) << 64), f"0{2 * norb}b")


def heaviest_present(carry: GdbCarry, da: np.ndarray, db: np.ndarray, max_tries: int = 64):
    """(alpha, beta, |c|^2) of the heaviest carried determinant that is in the basis (da, db),
    trying the carried determinants in their |c|^2-descending order; None if none of the first
    ``max_tries`` is in the basis."""
    da, db = np.asarray(da), np.asarray(db)
    for k in range(min(max_tries, len(carry.a))):
        a, b = int(carry.a[k]), int(carry.b[k])
        if np.any((da == a) & (db == b)):
            return a, b, float(carry.c2[k])
    return None


def best_occupancy_determinant(da: np.ndarray, db: np.ndarray, occ_a, occ_b, chunk: int = 1 << 18):
    """(alpha, beta, score) of the determinant of the basis (da, db) that best matches the
    occupancies: the largest sum over occupied orbitals of occ_a[p] (alpha) + occ_b[p] (beta).
    With 1/0 HF occupancies this is the HF determinant whenever it is in the basis."""
    da, db = np.asarray(da, dtype=np.int64), np.asarray(db, dtype=np.int64)
    wa, wb = np.asarray(occ_a, dtype=np.float64), np.asarray(occ_b, dtype=np.float64)
    bits = np.arange(len(wa), dtype=np.int64)
    best, best_k = -np.inf, -1
    for s in range(0, len(da), chunk):
        xa, xb = da[s:s + chunk], db[s:s + chunk]
        score = (((xa[:, None] >> bits) & 1) @ wa) + (((xb[:, None] >> bits) & 1) @ wb)
        k = int(np.argmax(score))
        if score[k] > best:
            best, best_k = float(score[k]), s + k
    if best_k < 0:
        return None
    return int(da[best_k]), int(db[best_k]), best


def load_carry(path) -> GdbCarry:
    with np.load(path) as z:
        spin = {k: z[k] for k in ("strings_a", "weights_a", "strings_b", "weights_b")
                if k in z.files}
        return GdbCarry(a=z["a"], b=z["b"], c2=z["c2"], strings=z["strings"], weights=z["weights"],
                        dim=int(z["dim"]), **spin)


# ── determinant-level Fock singles ───────────────────────────────────────────

def _occ_bits(s, norb):
    return ((np.asarray(s, dtype=np.int64)[:, None] >> np.arange(norb, dtype=np.int64)[None, :]) & 1)


def fock_integrals(h1, eri) -> tuple:
    """Restricted integrals in the per-spin form the Fock functions take:
    (h1_alpha, h1_beta, g_aa, g_ab, g_bb) = (h1, h1, eri, eri, eri)."""
    return (h1, h1, eri, eri, eri)


def _fock_tensors(ints):
    """Per spin (alpha, beta): (h1, (J - K) of the same-spin block, J of the opposite-spin block),
    flattened (pq, j): J[p, q, j] = (pq|jj), K[p, q, j] = (pj|jq); for beta the opposite-spin J is
    (jj|pq)_ab. ``ints`` = (h1_alpha, h1_beta, g_aa, g_ab, g_bb), chemist's notation, g_ab[p, q, r,
    s] = (pq|rs) with p, q alpha and r, s beta (see fock_integrals). Blocks given as the same array
    are evaluated once."""
    h1a, h1b, gaa, gab, gbb = (np.asarray(x, dtype=np.float64) for x in ints)   # keeps identity
    norb = h1a.shape[0]

    def j_of(g, spec="pqjj->pqj"):
        return np.ascontiguousarray(np.einsum(spec, g).reshape(norb * norb, norb))

    def jmk_of(g, jt):
        kt = np.einsum("pjjq->pqj", g).reshape(norb * norb, norb)
        return np.ascontiguousarray(jt - kt)

    jt_a = j_of(gaa)
    jmk_a = jmk_of(gaa, jt_a)
    jmk_b = jmk_a if gbb is gaa else jmk_of(gbb, j_of(gbb))
    jx_a = jt_a if gab is gaa else j_of(gab)
    jx_b = jt_a if gab is gaa else j_of(gab, "jjpq->pqj")
    return (h1a, jmk_a, jx_a), (h1b, jmk_b, jx_b)


def _as_ints(ints):
    """(h1, eri) -> fock_integrals(h1, eri); a 5-tuple as it is."""
    return fock_integrals(*ints) if len(ints) == 2 else tuple(ints)


# Denominator floor of the first-order amplitude (Hartree): keeps near-degenerate orbital pairs
# from producing unbounded estimates.
PT_GAP_MIN = 0.05


def _singles(pa, pb, pc, tensors, norb, batch: int = 4096):
    """Single excitations of the parents and their first-order amplitudes
    |c_D F_ai(D)| / max(|F_aa(D) - F_ii(D)|, PT_GAP_MIN) (no dedup). ``tensors`` = _fock_tensors."""
    (h1a, jmk_a, jx_a), (h1b, jmk_b, jx_b) = tensors
    out = []
    for s0 in range(0, len(pa), batch):
        ba, bb = pa[s0:s0 + batch], pb[s0:s0 + batch]
        na = _occ_bits(ba, norb).astype(np.float64)
        nb = _occ_bits(bb, norb).astype(np.float64)
        amp = np.sqrt(np.asarray(pc[s0:s0 + batch], dtype=np.float64))
        for same, other, s_same, s_other, flip, h1, jmk, jt in (
                (na, nb, ba, bb, False, h1a, jmk_a, jx_a),
                (nb, na, bb, ba, True, h1b, jmk_b, jx_b)):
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


def fock_candidates(parent_a, parent_b, parent_c2, present_a, present_b, n_target: int, ints,
                    norb: int, chunk0: int | None = None, *, closure: str = "swap"):
    """Distinct determinant-level Fock singles of the parents (|c|^2 descending) absent from the
    present set, with the max first-order amplitude over parents: with closure "swap" / "2x2" as
    unordered pairs (a <= b; the present set is closed under alpha <-> beta exchange), with "none"
    as determinants (a, b). ``ints`` = (h1_alpha, h1_beta, g_aa, g_ab, g_bb) (see _fock_tensors) or
    restricted (h1, eri). Parents are taken in growing chunks until the candidates cover
    ``n_target`` determinants or the parents run out. Returns (a, b, amplitude, info)."""
    empty = np.empty(0, dtype=np.int64)
    pa = np.asarray(parent_a, dtype=np.int64)
    pb = np.asarray(parent_b, dtype=np.int64)
    pc = np.asarray(parent_c2, dtype=np.float64)
    pos = pc > 0
    pa, pb, pc = pa[pos], pb[pos], pc[pos]
    info = dict(n_parents=0, n_candidates=0, n_absent=0)
    if n_target <= 0 or pa.size == 0:
        return empty, empty, np.empty(0), info
    tensors = _fock_tensors(_as_ints(ints))
    n_a, n_b = int(bin(int(pa[0])).count("1")), int(bin(int(pb[0])).count("1"))
    per_parent = max(n_a * (norb - n_a) + n_b * (norb - n_b), 1)
    chunk = chunk0 or max(64, -(-n_target // per_parent))
    if closure == "none":
        return _fock_candidates_ordered(pa, pb, pc, present_a, present_b, n_target, tensors, norb,
                                        chunk, info)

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
        xa, xb, xs = _singles(pa[sl], pb[sl], pc[sl], tensors, norb)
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


def _fock_candidates_ordered(pa, pb, pc, present_a, present_b, n_target, tensors, norb, chunk,
                             info):
    """fock_candidates with closure "none": determinants (a, b), absent from the present set."""
    empty = np.empty(0, dtype=np.int64)
    pa_, pb_ = np.asarray(present_a, dtype=np.int64), np.asarray(present_b, dtype=np.int64)
    pu_a, pu_b = par.unique(pa_), par.unique(pb_)
    pkeys = par.sort(_pair_keys(pa_, pb_, pu_a, pu_b))

    def absent_mask(xa, xb):
        both = _member(pu_a, xa) & _member(pu_b, xb)
        out = np.ones(xa.size, dtype=bool)
        if both.any() and pkeys.size:
            out[both] = ~_member(pkeys, _pair_keys(xa[both], xb[both], pu_a, pu_b))
        return out

    ga = gb = empty
    gs = np.empty(0)
    done = 0
    while True:
        sl = slice(done, min(done + chunk, pa.size))
        xa, xb, xs = _singles(pa[sl], pb[sl], pc[sl], tensors, norb)
        done = sl.stop
        keep = absent_mask(xa, xb)
        info["n_candidates"] += int(xa.size)
        ca = np.concatenate([ga, xa[keep]])
        cb = np.concatenate([gb, xb[keep]])
        cs = np.concatenate([gs, xs[keep]])
        if ca.size:
            ua, ub = par.unique(ca), par.unique(cb)
            keys, gs = _group_max(_pair_keys(ca, cb, ua, ub), cs)
            m = np.int64(len(ub))
            ga, gb = ua[keys // m], ub[keys % m]
        if ga.size >= n_target or done >= pa.size:
            break
        chunk *= 2
    info["n_parents"] = done
    info["n_absent"] = int(ga.size)
    return ga, gb, gs, info


def det_fock_inject(parent_a, parent_b, parent_c2, present_a, present_b, cap: int, ints,
                    norb: int, chunk0: int | None = None, allowed=None, *, closure: str = "swap"):
    """Determinant-level Fock singles (fock_candidates) taken in descending first-order amplitude
    up to ``cap`` determinants (closed under alpha <-> beta exchange unless closure is "none");
    with ``allowed`` (sorted strings; with closure "none" a pair (alpha strings, beta strings))
    only candidates whose two strings are both in it. Returns (a, b, info)."""
    ga, gb, gs, info = fock_candidates(parent_a, parent_b, parent_c2, present_a, present_b, cap,
                                       ints, norb, chunk0, closure=closure)
    info.update(n_added=0, smin=0.0, smax=0.0, n_allowed=int(ga.size))
    if allowed is not None and ga.size:
        al_a, al_b = allowed if closure == "none" else (allowed, allowed)
        ok = _member(al_a, ga) & _member(al_b, gb)
        ga, gb, gs = ga[ok], gb[ok], gs[ok]
        info["n_allowed"] = int(ga.size)
    if closure == "none":
        fa, fb, taken = _take_ordered(ga, gb, gs, cap)
    else:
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


def topk_pairs_ordered(weights_a: np.ndarray, weights_b: np.ndarray, n_dets: int,
                       exclude_keys: np.ndarray):
    """topk_pairs without exchange closure: alpha / beta string-index pairs (i, j) in descending
    weights_a[i] * weights_b[j], at most n_dets of them, skipping pairs whose key
    i * len(weights_b) + j is in the sorted ``exclude_keys``. Only strings with positive weight
    take part; among pairs of equal score the lower alpha, then beta, string ranks come first.
    Returns (i, j) int64 arrays."""
    wa = np.asarray(weights_a, dtype=np.float64)
    wb = np.asarray(weights_b, dtype=np.float64)
    nb_all = np.int64(len(wb))
    empty = np.empty(0, dtype=np.int64)
    exclude_keys = np.asarray(exclude_keys, dtype=np.int64)
    if n_dets <= 0:
        return empty, empty
    oa, ob = np.argsort(-wa, kind="stable"), np.argsort(-wb, kind="stable")
    was, wbs = wa[oa], wb[ob]
    ma, mb = int((was > 0).sum()), int((wbs > 0).sum())
    if ma == 0 or mb == 0:
        return empty, empty
    was, wbs = was[:ma], wbs[:mb]
    neg = -wbs                                                 # ascending, for searchsorted
    # pairs to enumerate: enough even if every excluded pair falls into the enumerated set
    need = int(n_dets) + int(exclude_keys.size)

    def lengths(tau):
        # for each alpha rank, the number of beta ranks with was[r1] * wbs[r2] >= tau
        return np.searchsorted(neg, -tau / was, side="right")

    if ma * mb <= need:
        lens = np.full(ma, mb)
    else:
        # count(e^lo) = all, count(e^hi) = 0
        lo = np.log(was[-1]) + np.log(wbs[-1]) - 1.0
        hi = np.log(was[0]) + np.log(wbs[0]) + 1.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if lengths(np.exp(mid)).sum() >= need:
                lo = mid
            else:
                hi = mid
        len_hi = lengths(np.exp(hi))                           # strictly above the cut: < need
        len_lo = lengths(np.exp(lo))                           # down to the cut: >= need
        # pairs between the two (ties at the cut) only as many as still needed, lowest r1 first
        extra = np.maximum(len_lo - len_hi, 0)
        short = need - int(len_hi.sum())
        extra = np.minimum(extra, np.maximum(short - (np.cumsum(extra) - extra), 0))
        lens = len_hi + extra
    r1 = np.repeat(np.arange(ma, dtype=np.int64), lens)
    starts = np.cumsum(lens) - lens
    r2 = np.arange(int(lens.sum()), dtype=np.int64) - np.repeat(starts, lens)
    i, j = oa[r1].astype(np.int64), ob[r2].astype(np.int64)
    if exclude_keys.size:
        k = i * nb_all + j
        p = par.searchsorted(exclude_keys, k)
        hit = (p < exclude_keys.size) & (
            par.take(exclude_keys, np.minimum(p, exclude_keys.size - 1)) == k)
        i, j, r1, r2 = i[~hit], j[~hit], r1[~hit], r2[~hit]
    xa, xb, _ = _take_ordered(i, j, was[r1] * wbs[r2], n_dets)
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


def recovered_spin_strings(bitstrings_post, probs_post, norb: int):
    """Recovered alpha and beta strings separately (as subsample_open_shell): ((alpha strings, p),
    (beta strings, p)), p the summed probability of the shots with that string (sorted by
    string)."""
    if len(bitstrings_post) == 0:
        e = (np.empty(0, dtype=np.int64), np.empty(0))
        return e, e
    alpha, beta = spin_halves(np.asarray(bitstrings_post), norb)
    probs = np.asarray(probs_post, dtype=np.float64)
    return _string_sums(alpha, probs), _string_sums(beta, probs)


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


def _electrons(n_elec) -> tuple[int, int]:
    return (int(n_elec), int(n_elec)) if np.isscalar(n_elec) else (int(n_elec[0]), int(n_elec[1]))


def trim_basis(carry: GdbCarry, dim: int, n_elec, cr_strings, lam=1.0, *,
               floor: tuple | None = None, fock: tuple | None = None, smax: int = 0,
               closure: str = "swap"):
    """Subspace of the trim arm after the first solve: the carried determinants and HF, the Fock
    singles (``fock`` = (ints, norb, cap) with ints as in fock_candidates, or None) and string pairs
    by weight up to ``dim``. ``n_elec`` = (N_alpha, N_beta) (or one number for both).

    With closure "swap" / "2x2" alpha and beta draw on one string set, and ``cr_strings``, ``lam``
    and ``floor`` are that set's; with closure "none" (_trim_basis_spin) each of them is a pair
    (alpha, beta) and everything below holds per spin.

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
    in STRING_ORIGINS, predicted weight w') for the subspace's strings (closure "none":
    info["spin_strings"] = that triple for alpha and for beta)."""
    if closure == "none":
        return _trim_basis_spin(carry, dim, _electrons(n_elec), cr_strings, lam, floor=floor,
                                fock=fock, smax=smax)
    n_a, n_b = _electrons(n_elec)
    if n_a != n_b:
        raise ValueError(f"closure {closure!r} needs N_alpha = N_beta (got {n_a}, {n_b})")
    empty = np.empty(0, dtype=np.int64)
    hf = np.int64((1 << n_a) - 1)
    ka, kb = carry.a, carry.b
    if not np.any((ka == hf) & (kb == hf)):
        ka, kb = np.concatenate([[hf], ka]), np.concatenate([[hf], kb])
    info = dict(kept=0, kept_dropped=0, fock=0, pairs=0, lam=float(lam), n_strings=0, n_cr=0,
                n_kept_strings=0, n_old=0, n_fock_strings=0, fock_info=None)

    # Fock candidates (absent from the carried set) and the predicted weight of their strings
    ga = gb = empty
    gs = np.empty(0)
    if fock is not None:
        ints, norb, cap = fock
        ga, gb, gs, info["fock_info"] = fock_candidates(carry.a, carry.b, carry.c2, ka, kb, cap,
                                                         ints, norb)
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


def _trim_basis_spin(carry: GdbCarry, dim: int, n_elec: tuple[int, int], cr_strings, lam, *,
                     floor=None, fock=None, smax: int = 0):
    """trim_basis with closure "none": the string selection per spin (at most smax alpha and smax
    beta strings, CR quotas cr_strings = (alpha, beta), lam = (lambda_a, lambda_b), floor =
    ((alpha strings, p), (beta strings, p))), pairs (alpha string, beta string) by
    w'_a(s) * w'_b(t)."""
    empty = np.empty(0, dtype=np.int64)
    hf = tuple(np.int64((1 << n) - 1) for n in n_elec)
    ka, kb = carry.a, carry.b
    if not np.any((ka == hf[0]) & (kb == hf[1])):
        ka, kb = np.concatenate([[hf[0]], ka]), np.concatenate([[hf[1]], kb])
    lam = tuple(float(x) for x in lam)
    info = dict(kept=0, kept_dropped=0, fock=0, pairs=0, lam=lam, n_strings=0, n_cr=0,
                n_kept_strings=0, n_old=0, n_fock_strings=0, fock_info=None)

    # Fock candidates (absent from the carried set); each string of a candidate gets its squared
    # first-order amplitude as predicted weight
    ga = gb = empty
    gs = np.empty(0)
    if fock is not None:
        ints, norb, cap = fock
        ga, gb, gs, info["fock_info"] = fock_candidates(carry.a, carry.b, carry.c2, ka, kb, cap,
                                                         ints, norb, closure="none")
    fsum = (_string_sums(ga, gs * gs), _string_sums(gb, gs * gs))

    # per spin: the subspace's strings (CR quota + the rest by predicted weight) and their weights
    pools, codes_s, w_pools = [], [], []
    for spin, (ref, refw) in enumerate(carry.spin_strings()):
        ref = np.asarray(ref)
        fu, fw = fsum[spin]
        s_carry = par.unique(ka if spin == 0 else kb)
        old_or_kept = np.union1d(ref, s_carry)
        cr = np.setdiff1d(np.asarray(cr_strings[spin], dtype=np.int64), old_or_kept)
        cand = np.setdiff1d(np.union1d(old_or_kept, fu), cr)
        if smax:
            w_cand = _lookup(ref, refw, cand) + _lookup(fu, fw, cand)
            w_cand[cand == hf[spin]] = np.inf
            free = max(int(smax) - cr.size, 1)
            pick = np.flatnonzero(w_cand > 0)
            pick = pick[np.argsort(-w_cand[pick], kind="stable")[:free]]
            chosen = np.sort(cand[pick])
        else:
            chosen = cand
        pool = np.unique(np.concatenate([chosen, cr]))
        w = _lookup(ref, refw, pool) + _lookup(fu, fw, pool)
        if floor is not None:
            fs, fp = (np.asarray(x) for x in floor[spin])
            w = w + lam[spin] * _lookup(fs, fp, pool)
        pools.append(pool)
        w_pools.append(w)
        codes_s.append((cr, ref))
    pool_a, pool_b = pools

    # carried determinants within the chosen strings
    ok = _member(pool_a, ka) & _member(pool_b, kb)
    info["kept_dropped"] = int((~ok).sum())
    ka, kb = ka[ok], kb[ok]
    info["kept"] = int(ka.size)
    for spin, (cr, ref) in enumerate(codes_s):
        pool = pools[spin]
        s_kept = par.unique(ka if spin == 0 else kb)
        old = _member(ref, pool)
        code = np.where(_member(s_kept, pool), 0,
                        np.where(_member(cr, pool), 3, np.where(old, 1, 2)))
        codes_s[spin] = code.astype(np.int8)
    info["n_strings"] = int(pool_a.size + pool_b.size)
    info["n_strings_ab"] = (int(pool_a.size), int(pool_b.size))
    for name, code in (("n_kept_strings", 0), ("n_cr", 3), ("n_old", 1), ("n_fock_strings", 2)):
        info[name] = int(sum((c == code).sum() for c in codes_s))

    # Fock determinants within the chosen strings
    fa = fb = empty
    if fock is not None:
        ok = _member(pool_a, ga) & _member(pool_b, gb)
        fa, fb, taken = _take_ordered(ga[ok], gb[ok], gs[ok], cap)
        info["fock"] = int(fa.size)
        info["fock_info"].update(n_allowed=int(ok.sum()),
                                 smax=float(taken[0]) if taken.size else 0.0,
                                 smin=float(taken[-1]) if taken.size else 0.0)

    # pairs by predicted weight (+ lambda * p)
    info["n_weighted"] = int(sum((w > 0).sum() for w in w_pools))
    present_a = np.concatenate([ka, fa])
    present_b = np.concatenate([kb, fb])
    excl = par.unique(par.searchsorted(pool_a, present_a).astype(np.int64) * np.int64(pool_b.size)
                      + par.searchsorted(pool_b, present_b))
    i, j = topk_pairs_ordered(w_pools[0], w_pools[1], int(dim) - int(present_a.size), excl)
    info["pairs"] = int(i.size)
    is_cr_a, is_cr_b = codes_s[0] == 3, codes_s[1] == 3
    codes = np.concatenate([np.zeros(ka.size, np.int8), np.ones(fa.size, np.int8),
                            np.where(is_cr_a[i] | is_cr_b[j], 3, 2).astype(np.int8)])
    info["spin_strings"] = tuple((pools[s], codes_s[s], w_pools[s]) for s in range(2))
    return (np.concatenate([present_a, pool_a[i]]), np.concatenate([present_b, pool_b[j]]), codes,
            info)


# ── pair: products of the recovered shots ────────────────────────────────────

def pair_basis(bitstrings_post, norb: int, n_elec, carry: GdbCarry | None, *, dmax: int = 0,
               fock: tuple | None = None, rng=None, closure: str = "2x2"):
    """Subspace of the pair arm: the products of every recovered shot (a, b) under the closure
    ((a, b), (b, a), (a, a), (b, b) for "2x2"; (a, b), (b, a) for "swap"; (a, b) for "none"), the
    carried determinants and HF (``n_elec`` = (N_alpha, N_beta) or one number for both).
    ``dmax`` > 0 caps the dimension by dropping sample determinants at random (an exchange pair at
    a time unless closure is "none"). ``fock`` = (ints, fmax), ints as in fock_candidates:
    determinant-level Fock singles of the carried determinants, at most fmax * (sample
    determinants), each replacing a dropped sample determinant so the dimension stays. Returns
    (a, b, codes, info), codes index DET_ORIGINS (kept = carried / HF, fock, sample)."""
    n_a, n_b = _electrons(n_elec)
    if closure != "none" and n_a != n_b:
        raise ValueError(f"closure {closure!r} needs N_alpha = N_beta (got {n_a}, {n_b})")
    alpha, beta = spin_halves(np.asarray(bitstrings_post), norb)
    if closure == "2x2":
        sa, sb = unique_dets(np.concatenate([alpha, beta, alpha, beta]),
                             np.concatenate([beta, alpha, alpha, beta]))
    elif closure == "swap":
        sa, sb = unique_dets(np.concatenate([alpha, beta]), np.concatenate([beta, alpha]))
    else:
        sa, sb = unique_dets(alpha, beta)
    hf_a, hf_b = np.int64((1 << n_a) - 1), np.int64((1 << n_b) - 1)
    ca = cb = np.empty(0, dtype=np.int64)
    if carry is not None:
        ca, cb = carry.a, carry.b
    fixed_a, fixed_b = unique_dets(np.concatenate([ca, [hf_a]]), np.concatenate([cb, [hf_b]]))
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
        if closure == "none":
            keep = rng.permutation(xa.size)[n_drop:]
            return xa[keep], xb[keep]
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
        ints, fmax = fock
        fa, fb, finfo = det_fock_inject(carry.a, carry.b, carry.c2,
                                        np.concatenate([fixed_a, sa]), np.concatenate([fixed_b, sb]),
                                        int(fmax * sa.size), ints, norb,
                                        closure="none" if closure == "none" else "swap")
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
