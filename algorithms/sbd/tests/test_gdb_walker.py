"""walker_sqd with SBD_BASIS=gdb on a tiny closed shell.

The general-determinant-basis solver is replaced by an exact diagonalization of H projected on the
given determinants (PySCF), which writes the solved vector in the sbd::SaveWavefunction layout;
the Prefect tasks run through ``.fn``. Checks the first trim solve equals the TPB product solve of
the same draw, the carried determinants flow from step to step, the determinant-level Fock singles
and the pair arm run, the carried-determinant files are cleaned up, and selection() carries the
best trial's file.
"""

from __future__ import annotations

import os
import re

import numpy as np
import pytest
from pyscf import fci
from pyscf.fci import cistring
from qcsc_workflow_utility import chem
from qiskit_addon_sqd.fermion import solve_fermion

from sbd import gdb_basis as gb
from sbd import main as sbd_main
from sbd import solver_job, sqd

NORB, NEL = 6, 3


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, msg, *args, **kw):
        self.lines.append(msg % args if args else msg)

    warning = debug = error = info

    def exception(self, msg, *args, **kw):
        raise AssertionError(msg % args if args else msg)


def _projected(h1, g, a, b):
    nelec = (NEL, NEL)
    na = cistring.num_strings(NORB, NEL)
    h2e = fci.direct_spin1.absorb_h1e(h1, g, NORB, nelec, 0.5)
    ia, ib = cistring.strs2addr(NORB, NEL, a), cistring.strs2addr(NORB, NEL, b)
    hm = np.zeros((a.size, a.size))
    for k in range(a.size):
        ci = np.zeros((na, na)); ci[ia[k], ib[k]] = 1.0
        hm[:, k] = fci.direct_spin1.contract_2e(h2e, ci, NORB, nelec)[ia, ib]
    ev, vec = np.linalg.eigh(hm)
    full = np.zeros((na, na)); full[ia, ib] = vec[:, 0]
    return ev[0], vec[:, 0], full


class _FakeGdbSolver:
    basis = "gdb"

    def __init__(self, root_dir, ranks=1):
        self.root_dir = str(root_dir)
        self.calls = []
        self.ranks = ranks

    async def run(self, ci_strings, one_body_tensor, two_body_tensor, norb, nelec, dets=None, **kw):
        assert dets is not None
        rows = gb.sorted_unique_rows(*dets)
        a, b = gb.deinterleave(rows[:, 0], rows[:, 1])
        e, vec, full = _projected(one_body_tensor, two_body_tensor, a, b)
        job = os.path.join(self.root_dir, f"job_{len(self.calls):03d}")
        os.makedirs(job)
        # one file per rank, as sbd::SaveWavefunction writes them (contiguous pieces here)
        cuts = np.linspace(0, a.size, self.ranks + 1).astype(int)
        wfs = [os.path.join(job, f"wf{r:06d}.bin") for r in range(self.ranks)]
        for r, path in enumerate(wfs):
            sl = slice(cuts[r], cuts[r + 1])
            gb.write_wf(path, a[sl], b[sl], vec[sl], norb)
        open(os.path.join(job, "dets.bin"), "wb").close()
        dm1a, dm1b = fci.direct_spin1.make_rdm1s(full, norb, nelec)
        s2 = fci.spin_op.spin_square0(full, norb, nelec)[0]
        self.calls.append(a.size)
        return solver_job.SBDResult(
            energy=float(e), orbital_occupancies=(np.diag(dm1a).copy(), np.diag(dm1b).copy()),
            carryover_bitstrings=np.zeros((0, norb), bool), gdb_dim=int(a.size), spin_square=float(s2),
            gdb_wf_path=wfs[0], gdb_wf_paths=tuple(wfs) if self.ranks > 1 else None)


class _FakeTpbSolver:
    basis = "tpb"

    def __init__(self, root_dir):
        self.root_dir = str(root_dir)

    async def run(self, ci_strings, one_body_tensor, two_body_tensor, norb, nelec, **kw):
        ca, cb = (np.asarray(x, dtype=np.int64) for x in ci_strings)
        e, state, occs, _ = solve_fermion((ca, cb), one_body_tensor, two_body_tensor)
        return solver_job.SBDResult(energy=float(e), orbital_occupancies=(np.asarray(occs[0]), np.asarray(occs[1])),
                                    carryover_bitstrings=np.zeros((0, norb), bool))


def _props():
    rng = np.random.default_rng(5)
    h1 = rng.standard_normal((NORB, NORB)) * 0.3
    h1 = h1 + h1.T - np.diag(np.arange(NORB, 0, -1) * 0.8)
    g = rng.standard_normal((NORB,) * 4) * 0.05
    g = g + g.transpose(1, 0, 2, 3); g = g + g.transpose(0, 1, 3, 2); g = g + g.transpose(2, 3, 0, 1)
    g += np.einsum("pq,rs->pqrs", np.eye(NORB), np.eye(NORB)) * 0.5
    return chem.ElectronicProperties(
        one_body_tensor=h1, two_body_tensor=g, t2=np.zeros((NEL, NEL, NORB - NEL, NORB - NEL)),
        initial_occupancy=chem.hf_occupancy(NORB, (NEL, NEL)), nuclear_repulsion_energy=1.25,
        num_orbitals=NORB, num_electrons=(NEL, NEL), open_shell=False, spin_sq=0.0)


@pytest.fixture
def run(monkeypatch, tmp_path):
    for k in list(os.environ):
        if k.startswith(("SBD_", "FE4S4_", "GDB_")):
            monkeypatch.delenv(k)
    log = _Log()
    monkeypatch.setattr(sqd, "get_run_logger", lambda: log)
    monkeypatch.setattr(sqd.Variable, "get", staticmethod(lambda *a, **k: {"params": {"shots": 3000}}))
    monkeypatch.setattr(sqd, "save_ndarray", lambda **kw: "mem://unused")
    for name in ("recover_configurations", "postselect_bitstrings", "subsample_close_shell"):
        monkeypatch.setattr(sqd, name, getattr(sqd, name).fn)
    solvers = {}

    def _run(n_steps, *, gdb=True, gdb_carry=None, sqd_dim=64, seed=11, tag="a", trial=0, ranks=1):
        root = tmp_path / tag
        root.mkdir(exist_ok=True)
        solver = _FakeGdbSolver(root, ranks) if gdb else _FakeTpbSolver(root)
        solvers[tag] = solver
        monkeypatch.setattr(sqd.SBDSolverJob, "load", staticmethod(lambda name: solver))
        if gdb:
            monkeypatch.setenv("SBD_BASIS", "gdb")
            monkeypatch.setenv("GDB_STATE_DIR", str(root / "carry"))
        else:
            monkeypatch.delenv("SBD_BASIS", raising=False)
        log.lines.clear()
        (best, _, res), tel = sqd.walker_sqd.fn(
            trial_index=trial, walker_index=0, ucj_parameter=np.zeros(1), circuit_params=None,
            elec_props=_props(), aa_indices=[], ab_indices=[], carryover=np.zeros((0, NORB), bool),
            sqd_dim=sqd_dim, solver_block_name="fake", quantum_source="random", random_seed=seed,
            n_recovery_steps=n_steps, gdb_carry=gdb_carry)
        return [t["energy"] for t in tel["recovery_trace"]], [t["net_dim"] for t in tel["recovery_trace"]], \
            res, list(log.lines), root
    return _run


def test_trim_first_solve_is_the_tpb_product(run):
    e_tpb, d_tpb, _, _, _ = run(1, gdb=False, tag="tpb")
    e_gdb, d_gdb, res, lines, _ = run(1, tag="gdb")
    assert d_gdb == d_tpb
    assert e_gdb[0] == pytest.approx(e_tpb[0], abs=1e-9)
    assert any("[gdb] trial 0 step 1 batch 1: trim basis" in x and "product of" in x for x in lines)
    assert res.gdb_carry_path and os.path.exists(res.gdb_carry_path)


@pytest.mark.parametrize("fock", ["none", "det"])
def test_trim_steps_carry_determinants(run, monkeypatch, fock):
    monkeypatch.setenv("GDB_FOCK", fock)
    monkeypatch.setenv("GDB_NEW_STRINGS", "4")
    energies, dims, res, lines, root = run(4, sqd_dim=100)
    assert all(d <= 100 for d in dims) and dims[0] == 100
    assert all(d >= 96 for d in dims[1:])                       # the budget is filled
    gl = [x for x in lines if "trim basis" in x]
    assert len(gl) == 4 and "product of" in gl[0]
    assert all("kept" in x for x in gl[1:])
    fock_counts = [int(m.group(1)) for x in gl[1:] for m in [re.search(r"fock (\d+)", x)] if m]
    if fock == "det":
        assert fock_counts and all(c > 0 for c in fock_counts)
    else:
        assert fock_counts == [0, 0, 0]
    assert any("<S^2>" in x and "general determinant basis" in x for x in lines)
    # only the best step's carried determinants remain
    left = sorted(os.listdir(root / "carry"))
    assert left == [os.path.basename(res.gdb_carry_path)]
    # the solver's vector / determinant files are removed after reading
    for job in sorted(p for p in os.listdir(root) if p.startswith("job_")):
        assert not os.path.exists(root / job / "wf000000.bin")
        assert not os.path.exists(root / job / "dets.bin")


def test_vector_split_over_ranks_gives_the_same_steps(run, monkeypatch):
    monkeypatch.setenv("GDB_FOCK", "det")
    monkeypatch.setenv("GDB_NEW_STRINGS", "4")
    e1, d1, _, _, _ = run(3, sqd_dim=100, tag="r1")
    e3, d3, _, _, root = run(3, sqd_dim=100, tag="r3", ranks=3)
    assert d3 == d1
    assert np.allclose(e3, e1, atol=1e-10)
    for job in sorted(p for p in os.listdir(root) if p.startswith("job_")):
        assert not [f for f in os.listdir(root / job) if f.startswith("wf") or f == "dets.bin"]


@pytest.mark.parametrize("fock", ["none", "det"])
def test_pair_arm_runs_and_keeps_dimension_with_fock(run, monkeypatch, fock):
    monkeypatch.setenv("GDB_CR", "pair")
    monkeypatch.setenv("GDB_FOCK", fock)
    energies, dims, res, lines, root = run(3, sqd_dim=10**6)
    gl = [x for x in lines if "pair basis" in x]
    assert len(gl) == 3
    assert all(d > 0 for d in dims)
    if fock == "det":
        assert any(re.search(r"fock [1-9]", x) for x in gl[1:])


def test_trial_carry_is_used_and_selection_keeps_best(run, tmp_path, monkeypatch):
    monkeypatch.setattr(sbd_main, "get_run_logger", lambda: _Log())
    _, _, res0, _, _ = run(1, tag="t0", trial=0)
    e1, _, res1, lines, _ = run(1, tag="t1", trial=1, gdb_carry=res0.gdb_carry_path)
    assert any("[gdb] trial 1 step 1 batch 1: trim basis" in x and "kept" in x for x in lines)
    state = sbd_main.OptimizerState(energies=np.zeros(1), populations=np.zeros((1, 1)),
                                    carryover=np.zeros((0, NORB), bool))
    assert state.copy().gdb_carry is None
    sel = sbd_main.selection.fn(trial_populations=[np.zeros(1)], trial_energies=np.array([-1.0]),
                                trial_carryovers=[np.zeros((0, NORB), bool)], current_state=state,
                                trial_gdb_carries=[res0.gdb_carry_path])
    assert sel.gdb_carry == res0.gdb_carry_path and sel.copy().gdb_carry == res0.gdb_carry_path
    sel2 = sbd_main.selection.fn(trial_populations=[np.zeros(1)], trial_energies=np.array([-0.5]),
                                 trial_carryovers=[np.zeros((0, NORB), bool)], current_state=sel,
                                 trial_gdb_carries=[res1.gdb_carry_path])
    assert sel2.gdb_carry == res0.gdb_carry_path                 # not better: keep the old file


def test_gdb_needs_a_gdb_solver_block(run, monkeypatch, tmp_path):
    monkeypatch.setenv("SBD_BASIS", "gdb")
    monkeypatch.setattr(sqd.SBDSolverJob, "load", staticmethod(lambda name: _FakeTpbSolver(tmp_path)))
    with pytest.raises(ValueError, match="basis='gdb'"):
        sqd.walker_sqd.fn(
            trial_index=0, walker_index=0, ucj_parameter=np.zeros(1), circuit_params=None,
            elec_props=_props(), aa_indices=[], ab_indices=[], carryover=np.zeros((0, NORB), bool),
            sqd_dim=64, solver_block_name="fake", quantum_source="random", random_seed=1)
