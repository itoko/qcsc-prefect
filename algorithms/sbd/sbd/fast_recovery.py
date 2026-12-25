"""Vectorized configuration recovery (experiment branch; selected with SQD_FAST_RECOVERY=1).

Same rule as ``qiskit_addon_sqd.configuration_recovery.recover_configurations`` (0.11.0), which
corrects one bitstring at a time in a Python loop and builds a string per row; on a pool of 8M
distinct bitstrings that takes 15-20 minutes and some 200 GB per recovery pass. Here the rows are
corrected in chunks with array operations:

- Per half (bits ``[:norb]`` = beta with the beta occupancies reversed, bits ``[norb:]`` = alpha
  with the alpha occupancies reversed, as the original's ``np.flip(avg_occupancies)``), the flip
  weight of each bit is ``_p_flip_1_to_0`` for a 1 and ``_p_flip_0_to_1`` for a 0 (eps = 0.01,
  ratio = target / norb), taken in absolute value, from the bits before any correction.
- A half with too many ones turns ``n - target`` of its ones into zeros, one with too few turns
  ``target - n`` of its zeros into ones, chosen without replacement with probability proportional
  to those weights. The original draws them with ``Generator.choice(replace=False, p=...)``
  (successive weighted draws); here each candidate gets the key ``log(u) / w`` (u uniform) and the
  largest keys are taken (Efraimidis-Spirakis), which has the same distribution. Zero-weight
  candidates come last (the original raises if it would need them; that cannot happen for
  occupancies in [0, 1], since a half with excess ones always has at least that many ones whose
  weight is positive).
- Rows that become equal are merged and their probabilities summed, in the order of their first
  occurrence, then the probabilities are normalized as in the original.

The random draws differ from the original's (another consumption of the generator), so results
agree in distribution, not bit for bit.
"""

from __future__ import annotations

import numpy as np

EPS = 0.01


def _w_one_to_zero(ratio: float, occ: np.ndarray) -> np.ndarray:
    """``_p_flip_1_to_0`` for every orbital of a half."""
    if ratio == 0.0:
        return np.full_like(occ, 1.0 - EPS)
    if ratio == 1.0:
        # the original divides by 1 - ratio here (ZeroDivisionError for an occupancy >= 1)
        raise ValueError("target hamming weight equal to the number of orbitals is not supported")
    low = 1.0 + occ * (-(1.0 - EPS) / ratio)
    high = occ * (-EPS / (1.0 - ratio)) + EPS / (1.0 - ratio)
    return np.where(occ < ratio, low, high)


def _w_zero_to_one(ratio: float, occ: np.ndarray) -> np.ndarray:
    """``_p_flip_0_to_1`` for every orbital of a half."""
    low = occ * EPS / ratio if ratio > 0 else np.zeros_like(occ)   # used only where occ < ratio
    if ratio == 1.0:
        high = np.full_like(occ, EPS)
    else:
        slope = (1.0 - EPS) / (1.0 - ratio)
        high = occ * slope + (1.0 - slope)
    return np.where(occ < ratio, low, high)


def _correct_half(bits: np.ndarray, occ: np.ndarray, target: int, rng: np.random.Generator) -> np.ndarray:
    """Correct one half (rows x norb bool) to ``target`` ones per row; returns a new array."""
    norb = bits.shape[1]
    ratio = target / norb
    w = np.abs(np.where(bits, _w_one_to_zero(ratio, occ)[None, :], _w_zero_to_one(ratio, occ)[None, :]))
    n = bits.sum(axis=1)
    diff = n - target
    out = bits.copy()
    for sign in (1, -1):
        rows = np.nonzero(diff * sign > 0)[0]
        if rows.size == 0:
            continue
        cand = bits[rows] if sign > 0 else ~bits[rows]
        k = np.abs(diff[rows])
        u = rng.random((rows.size, norb))
        ww = w[rows]
        with np.errstate(divide="ignore"):
            key = np.where(ww > 0, np.log(u) / np.where(ww > 0, ww, 1.0), -1e300 - u)
        key = np.where(cand, key, -np.inf)
        order = np.argsort(-key, axis=1, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(norb)[None, :].repeat(rows.size, axis=0), axis=1)
        flip = (rank < k[:, None]) & cand
        out[rows] = np.where(flip, ~bits[rows], bits[rows])
    return out


def recover_configurations_vectorized(
    bitstring_matrix: np.ndarray,
    probabilities,
    avg_occupancies: tuple[np.ndarray, np.ndarray],
    num_elec_a: int,
    num_elec_b: int,
    rand_seed: np.random.Generator | int | None = None,
    chunk: int = 1_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop-in replacement of ``recover_configurations`` (same arguments and outputs)."""
    rng = np.random.default_rng(rand_seed)
    if num_elec_a < 0 or num_elec_b < 0:
        raise ValueError("The numbers of electrons must be specified as non-negative integers.")
    bsm = np.asarray(bitstring_matrix, dtype=bool)
    probs = np.asarray(probabilities, dtype=np.float64)
    nrows, nbits = bsm.shape
    norb = nbits // 2
    occ = np.asarray(avg_occupancies, dtype=np.float64)
    if occ.ndim != 2:
        raise ValueError("avg_occupancies must be a (alpha, beta) pair of arrays")
    occs = np.flip(occ).flatten()          # [beta reversed, alpha reversed], as the original
    occ_left, occ_right = occs[:norb], occs[norb:]
    packed_parts, prob_parts = [], []
    for s in range(0, nrows, chunk):
        b = bsm[s:s + chunk]
        left = _correct_half(b[:, :norb], occ_left, num_elec_b, rng)
        right = _correct_half(b[:, norb:], occ_right, num_elec_a, rng)
        packed_parts.append(np.packbits(np.concatenate([left, right], axis=1), axis=1))
        prob_parts.append(probs[s:s + chunk])
    if not packed_parts:
        return np.zeros((0, nbits), dtype=bool), np.zeros(0)
    packed = np.concatenate(packed_parts)
    p = np.concatenate(prob_parts)
    view = np.ascontiguousarray(packed).view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, first, inv = np.unique(view, return_index=True, return_inverse=True)
    sums = np.bincount(inv.ravel(), weights=p)
    order = np.argsort(first, kind="stable")             # first-occurrence order, as the dict
    rows = np.unpackbits(packed[first[order]], axis=1)[:, :nbits].astype(bool)
    freqs = np.abs(sums[order])
    freqs = freqs / np.sum(freqs)
    return rows, freqs
