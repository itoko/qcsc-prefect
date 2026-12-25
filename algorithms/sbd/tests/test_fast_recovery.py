"""sbd.fast_recovery against qiskit_addon_sqd's recover_configurations: identical where no draw is
needed, the same distribution of corrected bitstrings where draws are needed."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from qiskit_addon_sqd.configuration_recovery import recover_configurations
from sbd.fast_recovery import recover_configurations_vectorized

NORB = 5
NA, NB = 2, 3


def _occ(seed=0, edge=False):
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0, 1, NORB), rng.uniform(0, 1, NORB)
    if edge:  # HF-like 1/0 occupancies (zero flip weights), as trial 0 of the workflow
        a = np.r_[np.ones(NA), np.zeros(NORB - NA)]
        b = np.r_[np.ones(NB), np.zeros(NORB - NB)]
    return a, b


def _row(bits: str) -> np.ndarray:
    return np.array([c == "1" for c in bits], dtype=bool)


def _key(row) -> str:
    return "".join("1" if x else "0" for x in row)


def test_rows_with_the_right_counts_are_unchanged_and_merged_like_the_original():
    # beta half = bits[:NORB] with NB ones, alpha half = bits[NORB:] with NA ones
    rows = np.array([_row("11100" + "11000"), _row("01110" + "00011"), _row("11100" + "11000"),
                     _row("10101" + "01010")])
    probs = np.array([0.1, 0.2, 0.3, 0.4])
    occ = _occ()
    ref_m, ref_p = recover_configurations(rows, probs, occ, NA, NB, rand_seed=1)
    got_m, got_p = recover_configurations_vectorized(rows, probs, occ, NA, NB, rand_seed=1)
    assert np.array_equal(ref_m, got_m)          # same rows, first-occurrence order
    assert np.allclose(ref_p, got_p)             # duplicates summed (0.1 + 0.3), normalized


@pytest.mark.parametrize("bits", [
    "11111" + "11111",   # both halves too many
    "00000" + "00000",   # both too few
    "11110" + "10000",   # beta +1, alpha -1
    "10000" + "11110",   # beta -2, alpha +2
])
@pytest.mark.parametrize("edge", [False, True])
def test_distribution_matches_the_original(bits, edge):
    occ = _occ(3, edge=edge)
    row = _row(bits)[None, :]
    n = 6000
    ref = Counter()
    rng = np.random.default_rng(11)
    for _ in range(n):
        m, _ = recover_configurations(row, np.array([1.0]), occ, NA, NB, rand_seed=rng)
        ref[_key(m[0])] += 1
    many = np.repeat(row, n, axis=0)
    # distinct probabilities keep the rows apart only through their bits; count the merged output
    got_m, got_p = recover_configurations_vectorized(many, np.full(n, 1.0 / n), occ, NA, NB,
                                                     rand_seed=12, chunk=1000)
    got = {_key(r): p * n for r, p in zip(got_m, got_p)}
    for m in got_m:
        assert m[:NORB].sum() == NB and m[NORB:].sum() == NA
    keys = set(ref) | set(got)
    # every outcome within 5 sigma of the reference frequency (binomial), and the same support
    for k in keys:
        p_ref = ref.get(k, 0) / n
        p_got = got.get(k, 0.0) / n
        sigma = np.sqrt(max(p_ref * (1 - p_ref), 1.0 / n) / n) * np.sqrt(2)
        assert abs(p_got - p_ref) < 5 * sigma + 1e-12, (k, p_ref, p_got)
    assert {k for k, v in ref.items() if v >= 30} <= set(got)
    assert abs(sum(got_p) - 1.0) < 1e-12


def test_large_random_pool_counts_and_probabilities():
    rng = np.random.default_rng(5)
    norb, na, nb = 36, 27, 27
    rows = rng.random((20000, 2 * norb)) < 0.7
    probs = rng.random(20000)
    occ = (rng.uniform(0, 1, norb), rng.uniform(0, 1, norb))
    m, p = recover_configurations_vectorized(rows, probs, occ, na, nb, rand_seed=3, chunk=4096)
    assert m.shape[1] == 2 * norb and len(m) == len(p) <= len(rows)
    assert np.all(m[:, :norb].sum(axis=1) == nb) and np.all(m[:, norb:].sum(axis=1) == na)
    assert abs(p.sum() - 1.0) < 1e-12
    # bits of a half that already had the right count are never touched
    ok_b = rows[:, :norb].sum(axis=1) == nb
    m_all, _ = recover_configurations_vectorized(rows[ok_b], probs[ok_b], occ, na, nb, rand_seed=3)
    assert {r.tobytes() for r in m_all[:, :norb]} <= {r.tobytes() for r in rows[ok_b][:, :norb]}
