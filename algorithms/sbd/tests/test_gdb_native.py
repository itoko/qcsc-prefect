"""native/main_gdb.cc against the TPB solver (native/main.cc) and PySCF on a tiny closed shell.

Needs CPU builds of both solvers; skipped unless SBD_GDB_EXE and SBD_TPB_EXE point to them, e.g.

    mpic++ -std=c++17 -O2 -fopenmp -I<sbd>/include native/main_gdb.cc -o diag_gdb_cpu <blas/lapack>
    mpic++ -std=c++17 -O2 -fopenmp -I<sbd>/include native/main.cc     -o diag_tpb_cpu <blas/lapack>
"""

from __future__ import annotations

import itertools
import os
import subprocess

import numpy as np
import pytest
from pyscf import fci
from pyscf.fci import cistring
from pyscf.tools import fcidump

from sbd import gdb_basis as gb
from sbd import solver_job

GDB_EXE = os.environ.get("SBD_GDB_EXE", "")
TPB_EXE = os.environ.get("SBD_TPB_EXE", "")
pytestmark = pytest.mark.skipif(not (GDB_EXE and TPB_EXE and os.path.exists(GDB_EXE) and os.path.exists(TPB_EXE)),
                                reason="SBD_GDB_EXE / SBD_TPB_EXE not set")

NORB, NEL = 6, 3


def _integrals(seed=5):
    rng = np.random.default_rng(seed)
    h1 = rng.standard_normal((NORB, NORB)) * 0.3
    h1 = h1 + h1.T - np.diag(np.arange(NORB, 0, -1) * 0.8)
    g = rng.standard_normal((NORB,) * 4) * 0.05
    g = g + g.transpose(1, 0, 2, 3); g = g + g.transpose(0, 1, 3, 2); g = g + g.transpose(2, 3, 0, 1)
    g += np.einsum("pq,rs->pqrs", np.eye(NORB), np.eye(NORB)) * 0.5
    return h1, g


def _strings():
    return np.array([sum(1 << p for p in c) for c in itertools.combinations(range(NORB), NEL)],
                    dtype=np.int64)


def _run(exe, cwd, args):
    out = subprocess.run([exe, *args], cwd=cwd, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    return out.stdout


def _read(cwd):
    e = float(np.loadtxt(cwd / "davidson_energy.txt"))
    r1a = np.loadtxt(cwd / "rdm1_a.txt").reshape(NORB, NORB)
    r1b = np.loadtxt(cwd / "rdm1_b.txt").reshape(NORB, NORB)
    r2 = np.loadtxt(cwd / "rdm2.txt").reshape((NORB,) * 4)
    return e, r1a, r1b, r2


def _projected(h1, g, a, b):
    """Exact ground state of H projected on the determinants (a, b) (PySCF addresses)."""
    nelec = (NEL, NEL)
    na = cistring.num_strings(NORB, NEL)
    h2e = fci.direct_spin1.absorb_h1e(h1, g, NORB, nelec, 0.5)
    ia = cistring.strs2addr(NORB, NEL, a)
    ib = cistring.strs2addr(NORB, NEL, b)
    hm = np.zeros((a.size, a.size))
    for k in range(a.size):
        ci = np.zeros((na, na)); ci[ia[k], ib[k]] = 1.0
        hm[:, k] = fci.direct_spin1.contract_2e(h2e, ci, NORB, nelec)[ia, ib]
    ev, vec = np.linalg.eigh(hm)
    full = np.zeros((na, na)); full[ia, ib] = vec[:, 0]
    return ev[0], full


TOL = ["--block", "30", "--iteration", "20", "--tolerance", "1e-10", "--rdm", "1"]


def _solve_gdb(tmp, h1, g, a, b):
    tmp.mkdir()
    fcidump.from_integrals(str(tmp / "fcidump.txt"), h1, g, NORB, (NEL, NEL))
    gb.write_dets(tmp / "dets.bin", a, b)
    log = _run(GDB_EXE, tmp, TOL + ["--bit_length", "64", "--carryover_type", "0", "--init", "0",
                                    "--detfile", "dets.bin", "--fcidump", "fcidump.txt", "--savename", "wf"])
    return log


def test_product_basis_equals_tpb_and_fci(tmp_path):
    h1, g = _integrals()
    s = _strings()
    # TPB on the full string list = FCI
    t = tmp_path / "tpb"; t.mkdir()
    fcidump.from_integrals(str(t / "fcidump.txt"), h1, g, NORB, (NEL, NEL))
    solver_job._write_dets_bin(t / "AlphaDets.bin", s, NORB, spin="alpha")
    _run(TPB_EXE, t, TOL + ["--carryover_ratio", "0.5", "--carryover_type", "1", "--adetfile", "AlphaDets.bin"])
    et, r1a_t, r1b_t, r2_t = _read(t)
    # GDB on the product basis
    a, b = np.repeat(s, s.size), np.tile(s, s.size)
    log = _solve_gdb(tmp_path / "gdb", h1, g, a, b)
    eg, r1a_g, r1b_g, r2_g = _read(tmp_path / "gdb")
    efci = fci.direct_spin1.FCI().kernel(h1, g, NORB, (NEL, NEL))[0]
    assert eg == pytest.approx(efci, abs=1e-8)
    assert et == pytest.approx(efci, abs=1e-8)
    for x, y in ((r1a_g, r1a_t), (r1b_g, r1b_t), (r2_g, r2_t)):
        assert np.abs(x - y).max() < 1e-6
    s2 = float(np.loadtxt(tmp_path / "gdb" / "spin_square.txt"))
    assert abs(s2) < 1e-6
    assert int(np.loadtxt(tmp_path / "gdb" / "gdb_dim.txt")) == a.size
    assert "already sorted" in log


def test_subset_matches_projected_pyscf(tmp_path):
    h1, g = _integrals(seed=9)
    s = _strings()
    rng = np.random.default_rng(2)
    a, b = np.repeat(s, s.size), np.tile(s, s.size)
    pick = rng.random(a.size) < 0.4
    pick |= (a == 7) & (b == 7)
    a, b = a[pick], b[pick]                                # NOT closed under alpha <-> beta exchange
    _solve_gdb(tmp_path / "gdb", h1, g, a, b)
    eg, r1a, r1b, r2 = _read(tmp_path / "gdb")
    e_ref, civec = _projected(h1, g, a, b)
    assert eg == pytest.approx(e_ref, abs=1e-8)
    dm1a, dm1b = fci.direct_spin1.make_rdm1s(civec, NORB, (NEL, NEL))
    assert np.abs(r1a - dm1a.T).max() < 1e-6 and np.abs(r1b - dm1b.T).max() < 1e-6
    _, dm2 = fci.direct_spin1.make_rdm12(civec, NORB, (NEL, NEL))
    assert np.abs(r2 - dm2.transpose(0, 2, 1, 3)).max() < 1e-6
    s2_ref = fci.spin_op.spin_square0(civec, NORB, (NEL, NEL))[0]
    s2 = float(np.loadtxt(tmp_path / "gdb" / "spin_square.txt"))
    assert s2 == pytest.approx(s2_ref, abs=1e-6)
    assert s2 > 1e-4                                       # the test has teeth: not a singlet
    # the saved vector: same determinants, |c| as PySCF
    wa, wb, wc = gb.read_wf(tmp_path / "gdb" / "wf000000.bin", NORB)
    ia, ib = cistring.strs2addr(NORB, NEL, wa), cistring.strs2addr(NORB, NEL, wb)
    assert set(zip(wa.tolist(), wb.tolist())) == set(zip(a.tolist(), b.tolist()))
    assert np.allclose(np.abs(wc), np.abs(civec[ia, ib]), atol=1e-6)


def test_bit_length_20_same_energy(tmp_path):
    h1, g = _integrals(seed=3)
    s = _strings()
    a, b = np.repeat(s, s.size), np.tile(s, s.size)
    _solve_gdb(tmp_path / "g64", h1, g, a, b)
    t = tmp_path / "g20"; t.mkdir()
    fcidump.from_integrals(str(t / "fcidump.txt"), h1, g, NORB, (NEL, NEL))
    gb.write_dets(t / "dets.bin", a, b)
    _run(GDB_EXE, t, TOL + ["--bit_length", "20", "--carryover_type", "0", "--detfile", "dets.bin",
                            "--fcidump", "fcidump.txt", "--savename", "wf"])
    assert float(np.loadtxt(t / "davidson_energy.txt")) == pytest.approx(
        float(np.loadtxt(tmp_path / "g64" / "davidson_energy.txt")), abs=1e-10)
    wa, wb, wc = gb.read_wf(t / "wf000000.bin", NORB, bit_length=20)
    assert set(zip(wa.tolist(), wb.tolist())) == set(zip(a.tolist(), b.tolist()))


def test_solver_job_files_and_args_drive_the_binary(tmp_path, monkeypatch):
    """solver_job's gdb argument list / input files / reader against the real binary."""
    monkeypatch.setattr(solver_job, "get_run_logger", lambda: __import__("logging").getLogger("t"))
    h1, g = _integrals(seed=4)
    s = _strings()
    a, b = np.repeat(s, s.size), np.tile(s, s.size)
    keep = (a <= b) | (np.random.default_rng(0).random(a.size) < 0.5)
    a, b = a[keep], b[keep]
    job = solver_job.SBDSolverJob(root_dir=str(tmp_path), basis="gdb", block=30, iteration=20,
                                  tolerance=1e-10, do_rdm=1)
    assert solver_job._executable_key(job) == "sbd_diag_gdb"
    args = solver_job._build_solver_args(job)
    assert "--adetfile" not in args and args[args.index("--bit_length") + 1] == "64"
    solver_job._prep_files(work_dir=tmp_path, ci_strings=(s, s), one_body_tensor=h1, two_body_tensor=g,
                           norb=NORB, nelec=(NEL, NEL), dets=(a, b))
    _run(GDB_EXE, tmp_path, args)
    res = solver_job._read_files_gdb(work_dir=tmp_path, norb=NORB, do_rdm=1)
    e_ref, _ = _projected(h1, g, a, b)
    assert res.energy == pytest.approx(e_ref, abs=1e-8)
    assert res.gdb_dim == a.size and res.rdm2_spin_summed is not None and res.spin_square is not None
    info = gb.make_carry(res.gdb_wf_path, NORB, 0.5, tmp_path / "carry.npz")
    carry = gb.load_carry(tmp_path / "carry.npz")
    assert info["dim"] == a.size and carry.a.size <= a.size // 2
    assert carry.weights.sum() == pytest.approx(1.0, abs=1e-8)
