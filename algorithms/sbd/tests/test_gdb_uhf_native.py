"""The -D_UHF build of native/main_gdb.cc against PySCF (direct_uhf), the restricted build and the
-D_UHF build of native/main.cc (TPB), on small hydrogen chains without spatial symmetry: restricted
orbitals, a broken-symmetry singlet, a doublet and a triplet.

Needs CPU builds
each test is skipped unless its executables are given:

    SBD_GDB_UHF_EXE   main_gdb.cc built with -D_UHF
    SBD_GDB_EXE       main_gdb.cc (restricted build)      -- same-integrals test
    SBD_TPB_UHF_EXE   main.cc built with -D_UHF            -- product-basis test

e.g. ``mpic++ -std=c++17 -O2 -fopenmp -D_UHF -I<sbd>/include native/main_gdb.cc -o diag_gdb_uhf_cpu
<blas/lapack>``. The several-process test needs SBD_GDB_UHF_MULTI_EXE: an executable that starts as
many ranks of the -D_UHF main_gdb as its --b_comm_size says (mpirun inside).
"""

from __future__ import annotations

import logging
import os
import re
import subprocess

import numpy as np
import pytest
from pyscf import ao2mo, fci, gto, scf
from pyscf.fci import cistring
from pyscf.tools import fcidump
from qcsc_workflow_utility.orbital_opt import spin_square_from_rdms
from sbd import gdb_basis as gb
from sbd import solver_job

UHF_EXE = os.environ.get("SBD_GDB_UHF_EXE", "")
RHF_EXE = os.environ.get("SBD_GDB_EXE", "")
TPB_UHF_EXE = os.environ.get("SBD_TPB_UHF_EXE", "")
MULTI_EXE = os.environ.get("SBD_GDB_UHF_MULTI_EXE", "")


def _have(*exes):
    return pytest.mark.skipif(
        not all(x and os.path.exists(x) for x in exes),
        reason="native executables not set (see the module docstring)",
    )


uhf = _have(UHF_EXE)
TOL = ["--block", "30", "--iteration", "40", "--tolerance", "1e-11", "--rdm", "1"]
GDB_ARGS = [
    "--bit_length",
    "64",
    "--carryover_type",
    "0",
    "--init",
    "0",
    "--detfile",
    "dets.bin",
    "--fcidump",
    "fcidump.txt",
    "--savename",
    "wf",
]

# hydrogen chains with uneven spacings (no spatial symmetry)
_CHAINS = {
    "rhf_singlet": ([0.0, 0.9, 2.2, 3.0, 4.4, 5.3], 0, "rhf"),
    "bs_singlet": ([0.0, 1.7, 3.6, 5.2, 7.1, 8.7], 0, "bs"),
    "doublet": ([0.0, 1.1, 2.6, 3.5, 5.1], 1, "uhf"),
    "triplet": ([0.0, 1.4, 3.1, 4.4, 6.2, 7.5], 2, "uhf"),
}


def _system(kind):
    """dict(ints=(h1a, h1b, g_aa, g_ab, g_bb), norb, nelec, ab_overlap, mo=(ca, cb), ovlp)."""
    zs, spin, ref = _CHAINS[kind]
    mol = gto.M(atom="; ".join(f"H 0 0 {z}" for z in zs), basis="sto-3g", spin=spin, verbose=0)
    norb = mol.nao
    if ref == "rhf":
        c = scf.RHF(mol).run().mo_coeff
        ca = cb = c
    else:
        mf = scf.UHF(mol)
        dm = mf.get_init_guess()
        if ref == "bs":
            for k in range(0, norb, 2):
                dm[0][k, k] += 0.3
                dm[1][k + 1, k + 1] += 0.3
        mf.kernel(dm)
        ca, cb = mf.mo_coeff
    h = scf.hf.get_hcore(mol)
    gaa = ao2mo.restore(1, ao2mo.kernel(mol, ca), norb)
    gbb = ao2mo.restore(1, ao2mo.kernel(mol, cb), norb)
    gab = ao2mo.general(mol, (ca, ca, cb, cb), compact=False).reshape((norb,) * 4)
    s = mol.intor("int1e_ovlp")
    nelec = ((mol.nelectron + spin) // 2, (mol.nelectron - spin) // 2)
    return dict(
        ints=(ca.T @ h @ ca, cb.T @ h @ cb, gaa, gab, gbb),
        norb=norb,
        nelec=nelec,
        ab_overlap=ca.T @ s @ cb,
        mo=(ca, cb),
        ovlp=s,
    )


def _strings(norb, nel):
    import itertools

    return np.array(
        [sum(1 << p for p in c) for c in itertools.combinations(range(norb), nel)], dtype=np.int64
    )


def _product(sys_):
    norb, (na, nb) = sys_["norb"], sys_["nelec"]
    sa, sb = _strings(norb, na), _strings(norb, nb)
    return np.repeat(sa, sb.size), np.tile(sb, sa.size)


def _subset(sys_, frac=0.4, seed=2, hf=True):
    a, b = _product(sys_)
    pick = np.random.default_rng(seed).random(a.size) < frac
    na, nb = sys_["nelec"]
    is_hf = (a == (1 << na) - 1) & (b == (1 << nb) - 1)
    pick = (pick | is_hf) if hf else (pick & ~is_hf)
    return a[pick], b[pick]


def _run(exe, cwd, args):
    out = subprocess.run([exe, *args], cwd=cwd, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    return out.stdout


@pytest.fixture(autouse=True)
def _logger(monkeypatch):
    monkeypatch.setattr(solver_job, "get_run_logger", lambda: logging.getLogger("test"))


def _solve(cwd, sys_, a, b, exe=None, extra=()):
    """Write the UHF FCIDUMP and the determinants, run the -D_UHF GDB binary, read the outputs."""
    cwd.mkdir()
    h1a, h1b, gaa, gab, gbb = sys_["ints"]
    solver_job._write_uhf_fcidump(
        cwd / "fcidump.txt",
        h1_a=h1a,
        h1_b=h1b,
        h2_aa=gaa,
        h2_ab=gab,
        h2_bb=gbb,
        norb=sys_["norb"],
        nelec=sys_["nelec"],
    )
    gb.write_dets(cwd / "dets.bin", a, b)
    log = _run(
        exe or UHF_EXE, cwd, TOL + ["--b_comm_size", "1", "--t_comm_size", "1", *GDB_ARGS, *extra]
    )
    return solver_job._read_files_gdb(work_dir=cwd, norb=sys_["norb"], method="uhf", do_rdm=1), log


def _projected(sys_, a, b):
    """Ground state of H projected on (a, b): (energy, CI array in PySCF addresses)."""
    norb, nelec = sys_["norb"], sys_["nelec"]
    h1a, h1b, gaa, gab, gbb = sys_["ints"]
    na_s, nb_s = cistring.num_strings(norb, nelec[0]), cistring.num_strings(norb, nelec[1])
    h2e = fci.direct_uhf.absorb_h1e((h1a, h1b), (gaa, gab, gbb), norb, nelec, 0.5)
    ia, ib = cistring.strs2addr(norb, nelec[0], a), cistring.strs2addr(norb, nelec[1], b)
    hm = np.zeros((a.size, a.size))
    for k in range(a.size):
        ci = np.zeros((na_s, nb_s))
        ci[ia[k], ib[k]] = 1.0
        hm[:, k] = fci.direct_uhf.contract_2e(h2e, ci, norb, nelec)[ia, ib]
    ev, vec = np.linalg.eigh(hm)
    full = np.zeros((na_s, nb_s))
    full[ia, ib] = vec[:, 0]
    return ev[0], full


def _rdm_check(log):
    return float(
        re.search(r"\[RDM-CHECK\] Delta \(E_RDM_recon - E_davidson\) = (\S+)", log).group(1)
    )


@uhf
@pytest.mark.parametrize("kind", list(_CHAINS))
def test_full_space_is_fci(tmp_path, kind):
    sys_ = _system(kind)
    a, b = _product(sys_)
    res, log = _solve(tmp_path / "g", sys_, a, b)
    h1a, h1b, gaa, gab, gbb = sys_["ints"]
    e_fci = fci.direct_uhf.kernel(
        (h1a, h1b), (gaa, gab, gbb), sys_["norb"], sys_["nelec"], conv_tol=1e-12
    )[0]
    assert res.energy == pytest.approx(e_fci, abs=1e-8)
    assert abs(_rdm_check(log)) < 1e-8
    assert res.gdb_dim == a.size
    assert "HF determinant is not in the basis" not in log


@uhf
@pytest.mark.parametrize("kind", ["bs_singlet", "doublet", "triplet"])
def test_subset_rdms_and_spin_match_projected_pyscf(tmp_path, kind):
    """Per-spin 1- and 2-RDMs (the opposite-spin block included) of a subspace that is not a
    string product, on chains without symmetry; <S^2> from them with the alpha-beta overlap."""
    sys_ = _system(kind)
    a, b = _subset(sys_)
    res, log = _solve(tmp_path / "g", sys_, a, b)
    e_ref, civec = _projected(sys_, a, b)
    assert res.energy == pytest.approx(e_ref, abs=1e-8)
    assert abs(_rdm_check(log)) < 1e-8
    norb, nelec = sys_["norb"], sys_["nelec"]
    (d1a, d1b), (d2aa, d2ab, d2bb) = fci.direct_uhf.make_rdm12s(civec, norb, nelec)
    assert np.abs(res.rdm1 - d1a.T).max() < 1e-6 and np.abs(res.rdm1_b - d1b.T).max() < 1e-6
    for got, ref in ((res.rdm2, d2aa), (res.rdm2_ab, d2ab), (res.rdm2_bb, d2bb)):
        assert np.abs(got - ref.transpose(0, 2, 1, 3)).max() < 1e-6
    assert np.abs(d2ab).max() > 1e-3  # the block is exercised
    assert res.spin_square is None and res.rdm2_spin_summed is None
    assert not (tmp_path / "g" / "spin_square.txt").exists()
    s2 = spin_square_from_rdms(
        res.rdm1, res.rdm1_b, res.rdm2, res.rdm2_ab, res.rdm2_bb, ab_overlap=sys_["ab_overlap"]
    )
    s2_ref = fci.spin_op.spin_square_general(d1a, d1b, d2aa, d2ab, d2bb, sys_["mo"], sys_["ovlp"])[
        0
    ]
    assert s2 == pytest.approx(s2_ref, abs=1e-6)
    # the saved vector: the same determinants, |c| as PySCF
    wa, wb, wc = gb.read_wf(res.gdb_wf_path, norb)
    assert set(zip(wa.tolist(), wb.tolist())) == set(zip(a.tolist(), b.tolist()))
    ia, ib = cistring.strs2addr(norb, nelec[0], wa), cistring.strs2addr(norb, nelec[1], wb)
    assert np.allclose(np.abs(wc), np.abs(civec[ia, ib]), atol=1e-6)


@_have(UHF_EXE, RHF_EXE)
def test_same_integrals_match_the_restricted_build(tmp_path):
    """Restricted integrals written as the unrestricted FCIDUMP: the -D_UHF build gives the energy
    and the RDMs (summed over spin) of the restricted build on the same determinants."""
    sys_ = _system("rhf_singlet")
    a, b = _subset(sys_, seed=5)
    res_u, _ = _solve(tmp_path / "u", sys_, a, b)
    r = tmp_path / "r"
    r.mkdir()
    h1, _, g, _, _ = sys_["ints"]
    fcidump.from_integrals(str(r / "fcidump.txt"), h1, g, sys_["norb"], sys_["nelec"])
    gb.write_dets(r / "dets.bin", a, b)
    _run(RHF_EXE, r, TOL + ["--b_comm_size", "1", "--t_comm_size", "1", *GDB_ARGS])
    res_r = solver_job._read_files_gdb(work_dir=r, norb=sys_["norb"], method="rhf", do_rdm=1)
    assert abs(res_u.energy - res_r.energy) < 1e-10
    assert np.abs(res_u.rdm1 - res_r.rdm1).max() < 1e-9
    assert np.abs(res_u.rdm1_b - res_r.rdm1_b).max() < 1e-9
    ab = res_u.rdm2_ab
    summed = res_u.rdm2 + ab + ab.transpose(1, 0, 3, 2) + res_u.rdm2_bb
    assert np.abs(summed - res_r.rdm2_spin_summed).max() < 1e-9


@_have(UHF_EXE, TPB_UHF_EXE)
@pytest.mark.parametrize("kind", ["bs_singlet", "triplet"])
def test_product_basis_equals_tpb_uhf(tmp_path, kind):
    sys_ = _system(kind)
    norb, (na, nb) = sys_["norb"], sys_["nelec"]
    rng = np.random.default_rng(1)
    sa, sb = _strings(norb, na), _strings(norb, nb)
    sa = np.sort(np.concatenate([sa[:1], rng.choice(sa[1:], sa.size // 2, replace=False)]))
    sb = np.sort(np.concatenate([sb[:1], rng.choice(sb[1:], sb.size // 2, replace=False)]))
    t = tmp_path / "tpb"
    t.mkdir()
    h1a, h1b, gaa, gab, gbb = sys_["ints"]
    solver_job._write_uhf_fcidump(
        t / "fcidump.txt",
        h1_a=h1a,
        h1_b=h1b,
        h2_aa=gaa,
        h2_ab=gab,
        h2_bb=gbb,
        norb=norb,
        nelec=(na, nb),
    )
    solver_job._write_dets_bin(t / "AlphaDets.bin", sa, norb, spin="alpha")
    solver_job._write_dets_bin(t / "BetaDets.bin", sb, norb, spin="beta")
    _run(
        TPB_UHF_EXE,
        t,
        TOL
        + [
            "--carryover_ratio",
            "0.5",
            "--carryover_type",
            "1",
            "--adetfile",
            "AlphaDets.bin",
            "--bdetfile",
            "BetaDets.bin",
        ],
    )
    res_t = solver_job._read_files(work_dir=t, norb=norb, method="uhf", do_rdm=1)
    res_g, _ = _solve(tmp_path / "gdb", sys_, np.repeat(sa, sb.size), np.tile(sb, sa.size))
    assert abs(res_g.energy - res_t.energy) <= 1e-9 * abs(res_t.energy)
    for x, y in (
        (res_g.rdm1, res_t.rdm1),
        (res_g.rdm1_b, res_t.rdm1_b),
        (res_g.rdm2, res_t.rdm2),
        (res_g.rdm2_ab, res_t.rdm2_ab),
        (res_g.rdm2_bb, res_t.rdm2_bb),
    ):
        assert np.abs(x - y).max() < 1e-6


@uhf
def test_davidson_starts_from_the_open_shell_hf_determinant(tmp_path):
    sys_ = _system("triplet")  # N_alpha - N_beta = 2
    a, b = _subset(sys_, frac=0.3, seed=7)
    _, log = _solve(tmp_path / "with", sys_, a, b)
    assert "HF determinant is not in the basis" not in log
    a2, b2 = _subset(sys_, frac=0.3, seed=7, hf=False)
    _, log2 = _solve(tmp_path / "without", sys_, a2, b2)
    assert "HF determinant is not in the basis" in log2


@uhf
def test_wrong_sector_is_refused(tmp_path):
    sys_ = _system("triplet")
    a, b = _subset(sys_)
    cwd = tmp_path / "bad"
    cwd.mkdir()
    h1a, h1b, gaa, gab, gbb = sys_["ints"]
    solver_job._write_uhf_fcidump(
        cwd / "fcidump.txt",
        h1_a=h1a,
        h1_b=h1b,
        h2_aa=gaa,
        h2_ab=gab,
        h2_bb=gbb,
        norb=sys_["norb"],
        nelec=(3, 3),
    )  # MS2 = 0
    gb.write_dets(cwd / "dets.bin", a, b)
    out = subprocess.run(
        [UHF_EXE, *TOL, "--b_comm_size", "1", "--t_comm_size", "1", *GDB_ARGS],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode != 0 and "wrong electron count" in out.stdout + out.stderr


@uhf
def test_solver_job_drives_the_uhf_binary(tmp_path):
    sys_ = _system("doublet")
    a, b = _subset(sys_, seed=3)
    h1a, h1b, gaa, gab, gbb = sys_["ints"]
    job = solver_job.SBDSolverJob(
        root_dir=str(tmp_path),
        basis="gdb",
        method="uhf",
        block=30,
        iteration=40,
        tolerance=1e-11,
        do_rdm=1,
    )
    assert solver_job._executable_key(job) == "sbd_diag_uhf_gdb"
    args = solver_job._build_solver_args(job)
    assert "--bdetfile" not in args and "--adetfile" not in args
    solver_job._prep_files(
        work_dir=tmp_path,
        ci_strings=(np.unique(a), np.unique(b)),
        one_body_tensor=h1a,
        two_body_tensor=gaa,
        norb=sys_["norb"],
        nelec=sys_["nelec"],
        method="uhf",
        one_body_tensor_b=h1b,
        two_body_tensor_ab=gab,
        two_body_tensor_bb=gbb,
        dets=(a, b),
    )
    _run(UHF_EXE, tmp_path, args)
    res = solver_job._read_files_gdb(work_dir=tmp_path, norb=sys_["norb"], method="uhf", do_rdm=1)
    e_ref, _ = _projected(sys_, a, b)
    assert res.energy == pytest.approx(e_ref, abs=1e-8)
    assert res.gdb_dim == a.size and res.rdm2_ab is not None and res.spin_square is None
    wa, wb, wc = gb.read_wf(res.gdb_wf_path, sys_["norb"])
    assert wc @ wc == pytest.approx(1.0, abs=1e-8) and wa.size == a.size


def test_uhf_blocks_are_required_for_the_gdb_files(tmp_path):
    sys_ = _system("doublet")
    a, b = _subset(sys_)
    with pytest.raises(ValueError, match="one_body_tensor_b"):
        solver_job._prep_files(
            work_dir=tmp_path,
            ci_strings=(a, b),
            one_body_tensor=sys_["ints"][0],
            two_body_tensor=sys_["ints"][2],
            norb=sys_["norb"],
            nelec=sys_["nelec"],
            method="uhf",
            dets=(a, b),
        )


# ── several processes ─────────────────────────────────────────────────────────


@_have(MULTI_EXE)
@pytest.mark.parametrize("dist", ["balanced-bra-a", "equal-bra-a"])
@pytest.mark.parametrize("kind", ["bs_singlet", "triplet"])
def test_ranks_agree_with_one_rank(tmp_path, dist, kind):
    sys_ = _system(kind)
    a, b = _subset(sys_, frac=0.5, seed=4)
    a, b = (np.asarray(x) for x in gb.deinterleave(*gb.sorted_unique_rows(a, b).T))
    ref, _ = _solve(tmp_path / "p1", sys_, a, b, exe=MULTI_EXE)
    for ranks in (2, 4):
        d = tmp_path / f"p{ranks}"
        d.mkdir()
        h1a, h1b, gaa, gab, gbb = sys_["ints"]
        solver_job._write_uhf_fcidump(
            d / "fcidump.txt",
            h1_a=h1a,
            h1_b=h1b,
            h2_aa=gaa,
            h2_ab=gab,
            h2_bb=gbb,
            norb=sys_["norb"],
            nelec=sys_["nelec"],
        )
        gb.write_dets(d / "dets.bin", a, b)
        _run(
            MULTI_EXE,
            d,
            TOL
            + [
                "--b_comm_size",
                str(ranks),
                "--t_comm_size",
                "1",
                *GDB_ARGS,
                "--determinant_distribution",
                dist,
            ],
        )
        out = solver_job._read_files_gdb(work_dir=d, norb=sys_["norb"], method="uhf", do_rdm=1)
        assert abs(out.energy - ref.energy) <= 1e-10
        for x, y in (
            (out.rdm1, ref.rdm1),
            (out.rdm1_b, ref.rdm1_b),
            (out.rdm2, ref.rdm2),
            (out.rdm2_ab, ref.rdm2_ab),
            (out.rdm2_bb, ref.rdm2_bb),
        ):
            assert np.abs(x - y).max() <= 1e-10
        assert len(out.gdb_wf_paths) == ranks and out.gdb_dim == a.size
