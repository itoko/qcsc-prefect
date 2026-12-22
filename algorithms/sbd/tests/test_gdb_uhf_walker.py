"""walker_sqd with SBD_BASIS=gdb and unrestricted integrals.

The solvers are replaced by an exact diagonalization of H projected on the given determinants
(pyscf.fci.direct_uhf), which writes the solved vector in the sbd::SaveWavefunction layout and the
RDMs in the layout of the native solvers
the Prefect tasks run through ``.fn``. Checks that with
the same alpha and beta integrals the unrestricted path builds the same subspaces as the restricted
one, that the first trim solve without exchange closure is the TPB product of the same draw, and
that the trim and pair arms run on a broken-symmetry singlet and on a triplet.
"""

from __future__ import annotations

import os
import re

import numpy as np
import pytest
from pyscf import ao2mo, fci, gto, scf
from pyscf.fci import cistring
from qcsc_workflow_utility import chem
from sbd import gdb_basis as gb
from sbd import solver_job, sqd


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, msg, *args, **kw):
        self.lines.append(msg % args if args else msg)

    warning = debug = error = info

    def exception(self, msg, *args, **kw):
        raise AssertionError(msg % args if args else msg)


def _projected(ints, a, b, norb, nelec):
    """Ground state of H projected on the determinants (a, b); (energy, vector, full CI array)."""
    h1a, h1b, gaa, gab, gbb = ints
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
    return ev[0], vec[:, 0], full


def _ints(h1, g, h1b=None, gab=None, gbb=None):
    return (h1, h1 if h1b is None else h1b, g, g if gab is None else gab, g if gbb is None else gbb)


def _result(e, full, norb, nelec, unrestricted, **kw):
    (d1a, d1b), (d2aa, d2ab, d2bb) = fci.direct_uhf.make_rdm12s(full, norb, nelec)
    prqs = [x.transpose(0, 2, 1, 3).copy() for x in (d2aa, d2ab, d2bb)]
    rdm = dict(rdm1=d1a, rdm1_b=d1b)
    if unrestricted:
        rdm.update(rdm2=prqs[0], rdm2_ab=prqs[1], rdm2_bb=prqs[2])
    else:
        rdm.update(rdm2_spin_summed=prqs[0] + prqs[1] + prqs[1].transpose(1, 0, 3, 2) + prqs[2])
    return solver_job.SBDResult(
        energy=float(e),
        orbital_occupancies=(np.diag(d1a).copy(), np.diag(d1b).copy()),
        carryover_bitstrings=np.zeros((0, norb), bool),
        **rdm,
        **kw,
    )


class _FakeGdbSolver:
    basis = "gdb"

    def __init__(self, root_dir):
        self.root_dir = str(root_dir)
        self.dets = []
        self.blocks = []

    async def run(
        self,
        ci_strings,
        one_body_tensor,
        two_body_tensor,
        norb,
        nelec,
        dets=None,
        one_body_tensor_b=None,
        two_body_tensor_ab=None,
        two_body_tensor_bb=None,
    ):
        assert dets is not None
        rows = gb.sorted_unique_rows(*dets)
        a, b = gb.deinterleave(rows[:, 0], rows[:, 1])
        unrestricted = one_body_tensor_b is not None
        self.blocks.append(unrestricted)
        ints = _ints(
            one_body_tensor,
            two_body_tensor,
            one_body_tensor_b,
            two_body_tensor_ab,
            two_body_tensor_bb,
        )
        e, vec, full = _projected(ints, a, b, norb, tuple(nelec))
        job = os.path.join(self.root_dir, f"job_{len(self.dets):03d}")
        os.makedirs(job)
        wf = os.path.join(job, "wf000000.bin")
        gb.write_wf(wf, a, b, vec, norb)
        open(os.path.join(job, "dets.bin"), "wb").close()
        self.dets.append(rows)
        s2 = None if unrestricted else float(fci.spin_op.spin_square0(full, norb, nelec)[0])
        return _result(
            e,
            full,
            norb,
            tuple(nelec),
            unrestricted,
            gdb_dim=int(a.size),
            spin_square=s2,
            gdb_wf_path=wf,
        )


class _FakeTpbSolver:
    basis = "tpb"

    def __init__(self, root_dir):
        self.root_dir = str(root_dir)

    async def run(
        self,
        ci_strings,
        one_body_tensor,
        two_body_tensor,
        norb,
        nelec,
        one_body_tensor_b=None,
        two_body_tensor_ab=None,
        two_body_tensor_bb=None,
    ):
        ca, cb = (np.asarray(x, dtype=np.int64) for x in ci_strings)
        a, b = np.repeat(ca, cb.size), np.tile(cb, ca.size)
        ints = _ints(
            one_body_tensor,
            two_body_tensor,
            one_body_tensor_b,
            two_body_tensor_ab,
            two_body_tensor_bb,
        )
        e, _, full = _projected(ints, a, b, norb, tuple(nelec))
        res = _result(e, full, norb, tuple(nelec), one_body_tensor_b is not None)
        return res


def _molecule(kind):
    """(mol, nelec, broken-symmetry guess): a stretched H6 chain, singlet or triplet."""
    if kind == "bs_singlet":
        mol = gto.M(
            atom="; ".join(f"H 0 0 {1.9 * k}" for k in range(6)), basis="sto-3g", spin=0, verbose=0
        )
        return mol, (3, 3), True
    mol = gto.M(
        atom="H 0 0 0; H 0 0 1.4; H 0 0 3.1; H 0 0 4.4; H 0 0 6.2; H 0 0 7.5",
        basis="sto-3g",
        spin=2,
        verbose=0,
    )
    return mol, (4, 2), False


def _props(kind, restricted_copy=False):
    """Unrestricted ElectronicProperties of the molecule; restricted_copy: the RHF integrals,
    given once as restricted and once as (separate copies of) unrestricted blocks."""
    mol, nelec, bs = _molecule(kind)
    norb = mol.nao
    if restricted_copy:
        mf = scf.RHF(mol).run()
        c = mf.mo_coeff
        h1 = c.T @ mf.get_hcore() @ c
        g = ao2mo.restore(1, ao2mo.kernel(mol, c), norb)
        base = dict(
            t2=np.zeros((0, 0, 0, 0)),
            initial_occupancy=chem.hf_occupancy(norb, nelec),
            nuclear_repulsion_energy=float(mol.energy_nuc()),
            num_orbitals=norb,
            num_electrons=nelec,
            open_shell=False,
            spin_sq=0.0,
        )
        rhf = chem.ElectronicProperties(one_body_tensor=h1, two_body_tensor=g, **base)
        uhf = chem.ElectronicProperties(
            one_body_tensor=h1.copy(),
            two_body_tensor=g.copy(),
            one_body_tensor_b=h1.copy(),
            two_body_tensor_ab=g.copy(),
            two_body_tensor_bb=g.copy(),
            unrestricted=True,
            **base,
        )
        return rhf, uhf
    mf = scf.UHF(mol)
    dm = mf.get_init_guess()
    if bs:
        for k in range(0, norb, 2):
            dm[0][k, k] += 0.3
            dm[1][k + 1, k + 1] += 0.3
    mf.kernel(dm)
    ca, cb = mf.mo_coeff
    h = mf.get_hcore()
    gaa = ao2mo.restore(1, ao2mo.kernel(mol, ca), norb)
    gbb = ao2mo.restore(1, ao2mo.kernel(mol, cb), norb)
    gab = ao2mo.general(mol, (ca, ca, cb, cb), compact=False).reshape((norb,) * 4)
    s_ab = ca.T @ mf.get_ovlp() @ cb
    return chem.ElectronicProperties(
        one_body_tensor=ca.T @ h @ ca,
        two_body_tensor=gaa,
        one_body_tensor_b=cb.T @ h @ cb,
        two_body_tensor_ab=gab,
        two_body_tensor_bb=gbb,
        t2=np.zeros((0, 0, 0, 0)),
        initial_occupancy=chem.hf_occupancy(norb, nelec),
        nuclear_repulsion_energy=float(mol.energy_nuc()),
        num_orbitals=norb,
        num_electrons=nelec,
        open_shell=nelec[0] != nelec[1],
        unrestricted=True,
        spin_sq=0.0,
        ab_overlap=s_ab,
    )


def _fci_energy(props):
    ints = _ints(
        props.one_body_tensor,
        props.two_body_tensor,
        props.one_body_tensor_b,
        props.two_body_tensor_ab,
        props.two_body_tensor_bb,
    )
    e, _ = fci.direct_uhf.kernel(ints[:2], ints[2:], props.num_orbitals, props.num_electrons)
    return e + props.nuclear_repulsion_energy


@pytest.fixture
def run(monkeypatch, tmp_path):
    for k in list(os.environ):
        if k.startswith(("SBD_", "FE4S4_", "GDB_")):
            monkeypatch.delenv(k)
    log = _Log()
    monkeypatch.setattr(sqd, "get_run_logger", lambda: log)
    monkeypatch.setattr(
        sqd.Variable, "get", staticmethod(lambda *a, **k: {"params": {"shots": 3000}})
    )
    monkeypatch.setattr(sqd, "save_ndarray", lambda **kw: "mem://unused")
    for name in (
        "recover_configurations",
        "postselect_bitstrings",
        "subsample_close_shell",
        "subsample_open_shell",
    ):
        monkeypatch.setattr(sqd, name, getattr(sqd, name).fn)

    def _run(props, n_steps, *, gdb=True, sqd_dim=100, seed=11, tag="a", gdb_carry=None):
        root = tmp_path / tag
        root.mkdir(exist_ok=True)
        solver = _FakeGdbSolver(root) if gdb else _FakeTpbSolver(root)
        monkeypatch.setattr(sqd.SBDSolverJob, "load", staticmethod(lambda name: solver))
        if gdb:
            monkeypatch.setenv("SBD_BASIS", "gdb")
            monkeypatch.setenv("GDB_STATE_DIR", str(root / "carry"))
        else:
            monkeypatch.delenv("SBD_BASIS", raising=False)
        log.lines.clear()
        norb = props.num_orbitals
        width = 2 * norb if props.unrestricted else norb
        (best, carryover, res), tel = sqd.walker_sqd.fn(
            trial_index=0,
            walker_index=0,
            ucj_parameter=np.zeros(1),
            circuit_params=None,
            elec_props=props,
            aa_indices=[],
            ab_indices=[],
            carryover=np.zeros((0, width), bool),
            sqd_dim=sqd_dim,
            solver_block_name="fake",
            quantum_source="random",
            random_seed=seed,
            n_recovery_steps=n_steps,
            gdb_carry=gdb_carry,
        )
        trace = tel["recovery_trace"]
        return dict(
            energies=[t["energy"] for t in trace],
            dims=[t["net_dim"] for t in trace],
            result=res,
            carryover=carryover,
            lines=list(log.lines),
            root=root,
            solver=solver,
        )

    return _run


@pytest.mark.parametrize("cr, fock", [("trim", "none"), ("trim", "det"), ("pair", "det")])
def test_same_alpha_beta_integrals_reproduce_the_restricted_subspaces(run, monkeypatch, cr, fock):
    """Restricted integrals given as unrestricted blocks (default closure: swap / 2x2): every
    subspace and every energy are those of the restricted path."""
    rhf, uhf = _props("bs_singlet", restricted_copy=True)
    monkeypatch.setenv("GDB_CR", cr)
    monkeypatch.setenv("GDB_FOCK", fock)
    monkeypatch.setenv("GDB_NEW_STRINGS", "4")
    dim = 120 if cr == "trim" else 10**6
    r = run(rhf, 4, sqd_dim=dim, tag="rhf")
    u = run(uhf, 4, sqd_dim=dim, tag="uhf")
    assert r["solver"].blocks == [False] * 4 and u["solver"].blocks == [True] * 4
    assert len(r["solver"].dets) == len(u["solver"].dets) == 4
    for x, y in zip(r["solver"].dets, u["solver"].dets):
        assert np.array_equal(x, y)
    assert u["energies"] == r["energies"]
    # carryover rows: the restricted strings, on both spin halves
    norb = rhf.num_orbitals
    assert u["carryover"].shape[1] == 2 * norb
    assert np.array_equal(u["carryover"][:, :norb], r["carryover"])
    assert np.array_equal(u["carryover"][:, norb:], r["carryover"])


@pytest.mark.parametrize("kind", ["bs_singlet", "triplet"])
def test_first_trim_solve_without_closure_is_the_tpb_product(run, monkeypatch, kind):
    props = _props(kind)
    monkeypatch.setenv("GDB_CLOSURE", "none")
    t = run(props, 1, gdb=False, tag="tpb")
    g = run(props, 1, tag="gdb")
    assert g["dims"] == t["dims"]
    assert g["energies"][0] == pytest.approx(t["energies"][0], abs=1e-10)
    assert any("trim basis" in x and "product of" in x and " x " in x for x in g["lines"])
    assert g["energies"][0] >= _fci_energy(props) - 1e-9


@pytest.mark.parametrize("kind", ["bs_singlet", "triplet"])
@pytest.mark.parametrize("fock", ["none", "det"])
def test_trim_steps_without_closure(run, monkeypatch, kind, fock):
    props = _props(kind)
    if kind == "bs_singlet":
        monkeypatch.setenv("GDB_CLOSURE", "none")
    monkeypatch.setenv("GDB_FOCK", fock)
    monkeypatch.setenv("GDB_NEW_STRINGS", "3")
    out = run(props, 4, sqd_dim=120)
    dims, lines = out["dims"], out["lines"]
    assert dims[0] <= 120 and all(110 <= d <= 120 for d in dims[1:])  # the budget is filled
    gl = [x for x in lines if "trim basis" in x]
    assert len(gl) == 4 and "product of" in gl[0] and all("kept" in x for x in gl[1:])
    assert all("no exchange closure" in x for x in gl)
    fock_counts = [int(re.search(r"fock (\d+)", x).group(1)) for x in gl[1:]]
    assert all(c > 0 for c in fock_counts) if fock == "det" else fock_counts == [0, 0, 0]
    # every determinant in the (N_alpha, N_beta) sector
    na, nb = props.num_electrons
    for rows in out["solver"].dets:
        a, b = gb.deinterleave(rows[:, 0], rows[:, 1])
        assert all(bin(x).count("1") == na for x in a.tolist())
        assert all(bin(y).count("1") == nb for y in b.tolist())
    # <S^2> from the per-spin RDMs with the alpha-beta orbital overlap
    s2 = [
        float(m.group(1)) for x in lines for m in [re.search(r"<S\^2> = ([-\d.]+) \(S =", x)] if m
    ]
    assert len(s2) == 4 and all(s > 0.0 for s in s2)
    assert min(out["energies"]) >= _fci_energy(props) - 1e-9
    carry = gb.load_carry(out["result"].gdb_carry_path)
    assert carry.strings_a is not None and carry.strings_b is not None
    assert sorted(os.listdir(out["root"] / "carry")) == [
        os.path.basename(out["result"].gdb_carry_path)
    ]
    assert out["carryover"].shape[1] == 2 * props.num_orbitals


def test_pair_arm_without_closure(run, monkeypatch):
    props = _props("triplet")
    monkeypatch.setenv("GDB_CR", "pair")
    monkeypatch.setenv("GDB_FOCK", "det")
    out = run(props, 3, sqd_dim=10**6)
    gl = [x for x in out["lines"] if "pair basis" in x]
    assert len(gl) == 3 and all(d > 0 for d in out["dims"])
    assert any(re.search(r"fock [1-9]", x) for x in gl[1:])
    assert min(out["energies"]) >= _fci_energy(props) - 1e-9


def test_trial_carry_without_closure_is_used(run, monkeypatch):
    props = _props("triplet")
    monkeypatch.setenv("GDB_FOCK", "det")
    first = run(props, 1, tag="t0")
    nxt = run(props, 1, tag="t1", gdb_carry=first["result"].gdb_carry_path)
    assert any("trim basis" in x and "kept" in x for x in nxt["lines"])
    assert nxt["dims"][0] >= 90


def test_exchange_closure_with_unequal_counts_is_refused(run, monkeypatch):
    monkeypatch.setenv("GDB_CLOSURE", "swap")
    with pytest.raises(ValueError, match="N_alpha = N_beta"):
        run(_props("triplet"), 1)
