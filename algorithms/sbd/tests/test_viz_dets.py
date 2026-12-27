"""VIZ_DUMP_DETS / VIZ_FIXED_DETS (sbd/viz_hooks.py): keep the determinants and coefficients of
the recorded solve, and diagonalize exactly a stored determinant set in other orbitals."""

from __future__ import annotations

import os

import numpy as np
import pytest
import scipy.linalg
from qcsc_workflow_utility.orbital_opt import rotate_electronic_properties
from sbd import gdb_basis as gb
from sbd import viz_hooks
from test_gdb_uhf_walker import (  # noqa: F401  (pytest fixture)
    _FakeGdbSolver, _ints, _Log, _projected, _props, run)


def _rows(a, b):
    return gb.sorted_unique_rows(np.asarray(a), np.asarray(b))


def _dump(run, monkeypatch, tmp_path, props, n_steps=3, tag="dump"):  # noqa: F811
    monkeypatch.setenv("VIZ_DUMP_DIR", str(tmp_path / f"viz_{tag}"))
    monkeypatch.setenv("VIZ_DUMP_DETS", "1")
    out = run(props, n_steps, tag=tag)
    monkeypatch.delenv("VIZ_DUMP_DETS")
    monkeypatch.delenv("VIZ_DUMP_DIR")
    return out


def test_popcount():
    x = np.array([0, 1, 7, (1 << 27) - 1, (1 << 62) | 5, (1 << 63) - 1], dtype=np.int64)
    assert viz_hooks._popcount(x).tolist() == [bin(int(v)).count("1") for v in x]


def test_dumped_file_is_the_best_solve(run, monkeypatch, tmp_path):  # noqa: F811
    props = _props("bs_singlet")
    out = _dump(run, monkeypatch, tmp_path, props)
    res = out["result"]
    carry_dir = out["root"] / "carry"
    left = sorted(p.name for p in carry_dir.iterdir() if p.name.endswith("_dets.npz"))
    assert left == [os.path.basename(viz_hooks.dets_sibling(res.gdb_carry_path))]
    with np.load(viz_hooks.dets_sibling(res.gdb_carry_path)) as z:
        a, b, c = z["a"], z["b"], z["c"]
        assert float(z["energy_elec"]) == float(res.energy)
        assert int(z["norb"]) == props.num_orbitals
        assert z["nelec"].tolist() == list(props.num_electrons)
    # the determinants of the step whose energy the walker returned
    k = int(np.argmin(out["energies"]))
    assert np.array_equal(_rows(a, b), out["solver"].dets[k])
    assert np.isclose(float(c @ c), 1.0)
    e, _, _ = _projected(_ints(props.one_body_tensor, props.two_body_tensor, props.one_body_tensor_b,
                               props.two_body_tensor_ab, props.two_body_tensor_bb),
                         a, b, props.num_orbitals, props.num_electrons)
    assert np.isclose(e, res.energy)


def test_no_dump_without_the_flag(run, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv("VIZ_DUMP_DIR", str(tmp_path / "viz"))
    out = run(_props("bs_singlet"), 2, tag="plain")
    assert not [p for p in (out["root"] / "carry").iterdir() if p.name.endswith("_dets.npz")]


@pytest.mark.parametrize("init", ["0", "1"])
def test_fixed_dets_in_rotated_orbitals(run, monkeypatch, tmp_path, init):  # noqa: F811
    """E(orbitals K, determinants S): every solve gets exactly the stored set, in the orbitals of
    the run; the energy is H of those orbitals projected on the set."""
    props = _props("bs_singlet")
    src = _dump(run, monkeypatch, tmp_path, props)
    path = viz_hooks.dets_sibling(src["result"].gdb_carry_path)
    with np.load(path) as z:
        a, b, c = z["a"], z["b"], z["c"]
    n = props.num_orbitals
    rng = np.random.default_rng(3)
    ua = scipy.linalg.expm(0.4 * (lambda x: x - x.T)(rng.normal(size=(n, n))))
    ub = scipy.linalg.expm(0.4 * (lambda x: x - x.T)(rng.normal(size=(n, n))))
    rot = rotate_electronic_properties(props, ua, ub)
    monkeypatch.setenv("VIZ_FIXED_DETS", path)
    monkeypatch.setenv("GDB_INIT_FROM_CARRY", init)
    seen = []
    orig = _FakeGdbSolver.run

    async def recording_run(self, *args, **kwargs):
        seen.append(list(self.user_args))
        return await orig(self, *args, **kwargs)

    monkeypatch.setattr(_FakeGdbSolver, "user_args", [], raising=False)
    monkeypatch.setattr(_FakeGdbSolver, "run", recording_run)
    out = run(rot, 2, tag="fixed")
    assert len(out["solver"].dets) == 2
    for rows in out["solver"].dets:
        assert np.array_equal(rows, _rows(a, b))
    e, _, _ = _projected(_ints(rot.one_body_tensor, rot.two_body_tensor, rot.one_body_tensor_b,
                               rot.two_body_tensor_ab, rot.two_body_tensor_bb),
                         a, b, n, props.num_electrons)
    assert np.allclose(out["energies"], e + rot.nuclear_repulsion_energy, rtol=0, atol=1e-10)
    assert np.isclose(out["result"].energy, e, rtol=0, atol=1e-10)
    assert abs(e - src["result"].energy) > 1e-3        # the rotation changed the energy
    assert any("VIZ_FIXED_DETS" in x and "not built" in x for x in out["lines"])
    if init == "1":
        k = int(np.argmax(np.abs(c)))
        want = ["--initial_determinant_bitstring", gb.determinant_bitstring(int(a[k]), int(b[k]), n)]
        assert seen == [want, want]
        assert any("heaviest determinant of VIZ_FIXED_DETS" in x for x in out["lines"])
    else:
        assert seen == [[], []]


def test_fixed_dets_in_the_same_orbitals_reproduce_the_energy(run, monkeypatch, tmp_path):  # noqa: F811
    """The diagonal check of the cross table: E(K_b, S_b) is the energy the run recorded."""
    props = _props("triplet")
    src = _dump(run, monkeypatch, tmp_path, props)
    monkeypatch.setenv("VIZ_FIXED_DETS", viz_hooks.dets_sibling(src["result"].gdb_carry_path))
    out = run(props, 1, tag="same")
    assert np.isclose(out["result"].energy, src["result"].energy, rtol=0, atol=1e-10)


def test_fixed_dets_are_checked(monkeypatch, tmp_path):
    monkeypatch.delenv("VIZ_FIXED_DETS", raising=False)
    assert viz_hooks.fixed_dets(6, (3, 3)) is None
    good = dict(a=np.array([0b000111, 0b001011]), b=np.array([0b111000, 0b000111]),
                c=np.array([0.8, 0.6]))
    for name, upd, msg in [
        ("ok", {}, None),
        ("norb", dict(norb=np.int64(5)), "norb 5"),
        ("nel", dict(a=np.array([0b000111, 0b000011])), "alpha strings without 3"),
        ("out", dict(b=np.array([0b111000, 0b1000011])), "beta strings outside"),
        ("len", dict(c=np.array([1.0])), "one length"),
    ]:
        p = tmp_path / f"{name}.npz"
        np.savez(p, **{**good, "norb": np.int64(6), **upd})
        monkeypatch.setenv("VIZ_FIXED_DETS", str(p))
        if msg is None:
            a, b, c, path = viz_hooks.fixed_dets(6, (3, 3))
            assert a.tolist() == good["a"].tolist() and path == str(p)
        else:
            with pytest.raises(ValueError, match=msg):
                viz_hooks.fixed_dets(6, (3, 3))


def test_recorder_moves_the_file(monkeypatch, tmp_path):
    carry = tmp_path / "carry" / "gdb_carry_t000_w0_r002_b0.npz"
    carry.parent.mkdir()
    carry.write_bytes(b"")
    viz_hooks.write_dets_file(viz_hooks.dets_sibling(str(carry)), [7], [7], [1.0],
                              energy_elec=-1.0, norb=4, nelec=(3, 3))
    dump = tmp_path / "viz"
    monkeypatch.setenv("VIZ_DUMP_DIR", str(dump))
    monkeypatch.setenv("VIZ_DUMP_DETS", "1")
    rec = viz_hooks.TrajectoryRecorder(str(dump), np.eye(4), np.eye(4), _Log())

    class _Res:
        energy, gdb_dim, spin_square = -1.0, 1, None
        orbital_occupancies = (np.ones(4), np.ones(4))
        rdm1 = rdm1_b = rdm2 = rdm2_ab = rdm2_bb = None
        gdb_carry_path = str(carry)

    class _Props:
        nuclear_repulsion_energy = 0.5
        unrestricted = True
        ab_overlap = None

    rec.record_trial(0, _Res(), _Props())
    assert (dump / "dets_0000.npz").exists()
    assert not os.path.exists(viz_hooks.dets_sibling(str(carry)))
    with np.load(dump / "dets_0000.npz") as z:
        assert z["a"].tolist() == [7] and float(z["energy_elec"]) == -1.0
