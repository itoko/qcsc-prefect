"""solver_job argument list, input and output files of the general-determinant-basis solver."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from qcsc_workflow_utility.uhf_fcidump import read_uhf_fcidump
from sbd import gdb_basis as gb
from sbd import solver_job


def _args(**kw):
    job = solver_job.SBDSolverJob(root_dir="/tmp/unused", basis="gdb", **kw)
    return solver_job._build_solver_args(job)


def test_default_is_one_rank_without_cpu_subspace():
    args = _args()
    assert args[args.index("--b_comm_size") + 1] == "1"
    assert args[args.index("--t_comm_size") + 1] == "1"
    assert "--cpu_subspace" not in args


def test_ranks_and_cpu_subspace_are_passed():
    args = _args(gdb_ranks=4, cpu_subspace=1, user_args=["--determinant_distribution", "input"])
    assert args[args.index("--b_comm_size") + 1] == "4"
    assert args[args.index("--cpu_subspace") + 1] == "1"
    assert args[-2:] == ["--determinant_distribution", "input"]


@pytest.mark.parametrize("bad", [dict(gdb_ranks=0), dict(cpu_subspace=2)])
def test_bad_values_are_rejected(bad):
    with pytest.raises(Exception):
        solver_job.SBDSolverJob(root_dir="/tmp/unused", basis="gdb", **bad)


def test_unrestricted_gdb_files_and_outputs(tmp_path, monkeypatch):
    """method='uhf' with basis='gdb': the interleaved spin-orbital FCIDUMP and dets.bin go in, the
    per-spin 2-RDM blocks come out (no spin_square.txt from the -D_UHF build)."""
    monkeypatch.setattr(solver_job, "get_run_logger", lambda: logging.getLogger("test"))
    norb, nelec = 3, (2, 1)
    rng = np.random.default_rng(0)
    h1a, h1b = (x + x.T for x in rng.standard_normal((2, norb, norb)))
    g = rng.standard_normal((3,) + (norb,) * 4)
    g = g + g.transpose(0, 2, 1, 3, 4)
    g = g + g.transpose(0, 1, 2, 4, 3)
    gaa, gbb = (x + x.transpose(2, 3, 0, 1) for x in (g[0], g[2]))
    gab = g[1]
    a, b = np.array([3, 5, 6, 3]), np.array([1, 2, 4, 4])
    solver_job._prep_files(work_dir=tmp_path, ci_strings=(np.unique(a), np.unique(b)),
                           one_body_tensor=h1a, two_body_tensor=gaa, norb=norb, nelec=nelec,
                           method="uhf", one_body_tensor_b=h1b, two_body_tensor_ab=gab,
                           two_body_tensor_bb=gbb, dets=(a, b))
    *blocks, n_orb, n_el, _ = read_uhf_fcidump(tmp_path / "fcidump.txt")
    assert n_orb == norb and n_el == nelec
    for got, ref in zip(blocks, (h1a, h1b, gaa, gab, gbb)):
        assert np.allclose(got, ref)
    rows = np.fromfile(tmp_path / "dets.bin", dtype="<u8").reshape(-1, 2)
    ra, rb = gb.deinterleave(rows[:, 0], rows[:, 1])
    assert set(zip(ra.tolist(), rb.tolist())) == set(zip(a.tolist(), b.tolist()))
    # outputs of the -D_UHF solver
    for name, vals in (("davidson_energy.txt", [-1.5]), ("gdb_dim.txt", [4]),
                       ("occ_a.txt", [1, 1, 0]), ("occ_b.txt", [1, 0, 0])):
        np.savetxt(tmp_path / name, vals)
    (tmp_path / "carryover.bin").write_bytes(b"")
    for name, n in (("rdm1_a", 2), ("rdm1_b", 2), ("rdm2_aa", 4), ("rdm2_ab", 4), ("rdm2_bb", 4)):
        np.savetxt(tmp_path / f"{name}.txt", rng.random(norb ** n))
    gb.write_wf(tmp_path / "wf000000.bin", a, b, np.full(4, 0.5), norb)
    res = solver_job._read_files_gdb(work_dir=tmp_path, norb=norb, method="uhf", do_rdm=1)
    assert res.energy == -1.5 and res.gdb_dim == 4 and res.spin_square is None
    assert res.rdm2.shape == res.rdm2_ab.shape == res.rdm2_bb.shape == (norb,) * 4
    assert res.rdm2_spin_summed is None and res.gdb_wf_paths == (str(tmp_path / "wf000000.bin"),)
