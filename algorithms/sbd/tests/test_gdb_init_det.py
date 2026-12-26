"""GDB_INIT_FROM_CARRY=1: Davidson starts (--initial_determinant_bitstring, for that solve only)
from the heaviest carried determinant in the basis, or, without a carry, from the determinant of
the basis that best matches the occupancy seed."""

from __future__ import annotations

import numpy as np
import pytest
from sbd import gdb_basis as gb
from test_gdb_uhf_walker import _FakeGdbSolver, _props, run  # noqa: F401  (pytest fixture)


def test_determinant_bitstring_layout():
    hf = (1 << 27) - 1
    assert gb.determinant_bitstring(hf, hf, 36) == "0" * 18 + "1" * 54   # as main_gdb logs for HF
    assert gb.determinant_bitstring(1, 0, 4) == "00000001"                 # alpha 0 = spin orbital 0
    assert gb.determinant_bitstring(0, 1, 4) == "00000010"                 # beta 0 = spin orbital 1
    assert gb.determinant_bitstring(0b1000, 0, 4) == "01000000"            # alpha 3 = spin orbital 6
    s = gb.determinant_bitstring(0b1010, 0b0110, 4)
    v = int(s, 2)
    lo, hi = gb.interleave(np.array([0b1010]), np.array([0b0110]))
    assert v == int(lo[0]) | (int(hi[0]) << 64)


def test_heaviest_present_skips_determinants_outside_the_basis():
    carry = gb.GdbCarry(a=np.array([7, 11, 13]), b=np.array([7, 7, 14]), c2=np.array([0.5, 0.3, 0.1]),
                        strings=np.array([7]), weights=np.array([1.0]), dim=3)
    assert gb.heaviest_present(carry, np.array([11, 13]), np.array([7, 14])) == (11, 7, 0.3)
    assert gb.heaviest_present(carry, np.array([7, 13]), np.array([7, 14]))[:2] == (7, 7)
    assert gb.heaviest_present(carry, np.array([1]), np.array([1])) is None


@pytest.mark.parametrize("flag", ["0", "1"])
def test_walker_passes_the_start_determinant(run, monkeypatch, flag):  # noqa: F811
    seen = []
    orig = _FakeGdbSolver.run

    async def recording_run(self, *args, **kwargs):
        seen.append((list(self.user_args), kwargs["dets"]))
        return await orig(self, *args, **kwargs)

    monkeypatch.setattr(_FakeGdbSolver, "user_args", [], raising=False)
    monkeypatch.setattr(_FakeGdbSolver, "run", recording_run)
    monkeypatch.setenv("GDB_INIT_FROM_CARRY", flag)
    out = run(_props("triplet"), 3)
    assert len(seen) == 3
    if flag == "1":   # the first solve (no carry, HF occupancies) starts from HF itself
        props = _props("triplet")
        na, nb = props.num_electrons
        assert seen[0][0] == ["--initial_determinant_bitstring",
                              gb.determinant_bitstring((1 << na) - 1, (1 << nb) - 1, props.num_orbitals)]
    for user_args, (da, db) in seen:
        if flag == "0":
            assert user_args == []
            continue
        assert user_args[0] == "--initial_determinant_bitstring"
        v = int(user_args[1], 2)
        lo = np.uint64(v & ((1 << 64) - 1))
        hi = np.uint64(v >> 64)
        a, b = gb.deinterleave(np.array([lo]), np.array([hi]))
        assert np.any((np.asarray(da) == a[0]) & (np.asarray(db) == b[0]))   # in that solve's basis
    assert out["solver"].user_args == []                      # restored after each solve
    if flag == "1":
        assert any("Davidson starts from the heaviest carried determinant" in x for x in out["lines"])
        assert any("best matching the occupancies" in x for x in out["lines"])


def test_best_occupancy_determinant():
    da = np.array([0b0011, 0b0101, 0b0110])
    db = np.array([0b0011, 0b0011, 0b1100])
    hf_occ = np.array([1.0, 1.0, 0.0, 0.0])
    assert gb.best_occupancy_determinant(da, db, hf_occ, hf_occ)[:2] == (0b0011, 0b0011)
    occ_a = np.array([0.1, 0.9, 0.9, 0.1])     # alpha: orbitals 1, 2
    occ_b = np.array([0.1, 0.1, 0.9, 0.9])     # beta: orbitals 2, 3
    assert gb.best_occupancy_determinant(da, db, occ_a, occ_b)[:2] == (0b0110, 0b1100)
    assert gb.best_occupancy_determinant(da, db, hf_occ, hf_occ, chunk=1)[:2] == (0b0011, 0b0011)
