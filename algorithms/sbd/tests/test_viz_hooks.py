"""sbd.viz_hooks: the initial rotation, the cumulative rotation and the recorded orbital gradient,
on a broken-symmetry hydrogen chain against PySCF."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg
from pyscf import ao2mo, fci, gto, scf
from qcsc_workflow_utility.chem import ElectronicProperties
from qcsc_workflow_utility.orbital_opt import rotate_electronic_properties
from sbd import viz_hooks

LOG = logging.getLogger("test_viz_hooks")


def _bs_chain():
    mol = gto.M(atom="; ".join(f"H 0 0 {z}" for z in [0.0, 1.7, 3.6, 5.2, 7.1, 8.7]),
                basis="sto-3g", verbose=0)
    norb = mol.nao
    mf = scf.UHF(mol)
    dm = mf.get_init_guess()
    for k in range(0, norb, 2):
        dm[0][k, k] += 0.3
        dm[1][k + 1, k + 1] += 0.3
    mf.kernel(dm)
    ca, cb = mf.mo_coeff
    h = scf.hf.get_hcore(mol)
    s = mol.intor("int1e_ovlp")
    nelec = (3, 3)
    ep = ElectronicProperties(
        one_body_tensor=ca.T @ h @ ca,
        two_body_tensor=ao2mo.restore(1, ao2mo.kernel(mol, ca), norb),
        t2=np.zeros((nelec[0], nelec[0], norb - nelec[0], norb - nelec[0])),
        initial_occupancy=(np.r_[np.ones(3), np.zeros(3)], np.r_[np.ones(3), np.zeros(3)]),
        nuclear_repulsion_energy=float(mol.energy_nuc()),
        num_orbitals=norb,
        num_electrons=nelec,
        open_shell=False,
        spin_sq=0.0,
        unrestricted=True,
        one_body_tensor_b=cb.T @ h @ cb,
        two_body_tensor_ab=ao2mo.general(mol, (ca, ca, cb, cb), compact=False).reshape((norb,) * 4),
        two_body_tensor_bb=ao2mo.restore(1, ao2mo.kernel(mol, cb), norb),
        ab_overlap=ca.T @ s @ cb,
    )
    return ep, (ca, cb), s


def _rot(n, seed, scale=0.3):
    a = np.random.default_rng(seed).normal(size=(n, n)) * scale
    return scipy.linalg.expm(a - a.T)


def _ints(ep):
    return (ep.one_body_tensor, ep.one_body_tensor_b), (
        ep.two_body_tensor, ep.two_body_tensor_ab, ep.two_body_tensor_bb)


def _energy(ep, civec):
    h1, h2 = _ints(ep)
    return fci.direct_uhf.energy(h1, h2, civec, ep.num_orbitals, ep.num_electrons) + \
        ep.nuclear_repulsion_energy


def _solver_rdms(civec, norb, nelec):
    """PySCF RDMs in the solver's layout (rdm1 transposed, 2-RDMs in prqs storage)."""
    (d1a, d1b), (d2aa, d2ab, d2bb) = fci.direct_uhf.make_rdm12s(civec, norb, nelec)
    return (d1a.T, d1b.T, d2aa.transpose(0, 2, 1, 3), d2ab.transpose(0, 2, 1, 3),
            d2bb.transpose(0, 2, 1, 3))


def test_no_hooks_by_default(monkeypatch, tmp_path):
    for k in ("VIZ_INIT_ROT", "VIZ_DUMP_DIR", "OO_DISABLE"):
        monkeypatch.delenv(k, raising=False)
    ep, _, _ = _bs_chain()
    ep2, rec = viz_hooks.setup(ep, SimpleNamespace(oo_resolve_rdms=False), LOG)
    assert ep2 is ep and not rec.enabled and not viz_hooks.oo_disabled()
    rec.record_trial(0, None, ep)  # no-op
    assert list(tmp_path.iterdir()) == []


def test_initial_rotation_matches_rotate_electronic_properties(monkeypatch, tmp_path):
    ep, _, _ = _bs_chain()
    ua, ub = _rot(6, 1), _rot(6, 2)
    f = tmp_path / "rot.npz"
    np.savez(f, Ua=ua, Ub=ub)
    monkeypatch.setenv("VIZ_INIT_ROT", str(f))
    got, ua_got, ub_got = viz_hooks.apply_initial_rotation(ep, LOG)
    ref = rotate_electronic_properties(ep, ua, ub)
    for x, y in zip(_ints(got)[0] + _ints(got)[1], _ints(ref)[0] + _ints(ref)[1]):
        assert np.abs(x - y).max() < 1e-13
    assert np.abs(got.ab_overlap - ua.T @ ep.ab_overlap @ ub).max() < 1e-13
    assert np.array_equal(ua_got, ua) and np.array_equal(ub_got, ub)
    np.testing.assert_array_equal(got.initial_occupancy[0], ep.initial_occupancy[0])
    # one matrix -> both spins
    np.savez(f, Ua=ua)
    _, ua1, ub1 = viz_hooks.apply_initial_rotation(ep, LOG)
    assert np.array_equal(ua1, ub1)
    # not orthogonal -> refused
    np.savez(f, Ua=ua * 1.01, Ub=ub)
    with pytest.raises(ValueError, match="not orthogonal"):
        viz_hooks.apply_initial_rotation(ep, LOG)


def test_cumulative_rotation_and_restart_file(monkeypatch, tmp_path):
    """Two OO steps after an initial rotation: latest_rot.npz, read back as VIZ_INIT_ROT,
    reproduces the integrals and occupancies of the sequentially rotated run."""
    ep, _, _ = _bs_chain()
    u0 = (_rot(6, 3), _rot(6, 4))
    np.savez(tmp_path / "r0.npz", Ua=u0[0], Ub=u0[1])
    monkeypatch.setenv("VIZ_INIT_ROT", str(tmp_path / "r0.npz"))
    monkeypatch.setenv("VIZ_DUMP_DIR", str(tmp_path / "dump"))
    run, rec = viz_hooks.setup(ep, SimpleNamespace(oo_resolve_rdms=False), LOG)
    g = (np.diag(np.r_[0.9, 0.8, 0.7, 0.3, 0.2, 0.1]), np.diag(np.r_[0.95, 0.85, 0.6, 0.4, 0.1, 0.1]))
    run = run.model_copy(update={"occupancy_rdm1": g,
                                 "initial_occupancy": (np.diag(g[0]), np.diag(g[1]))})
    for t, seed in enumerate((5, 7)):
        step = (_rot(6, seed, 0.1), _rot(6, seed + 1, 0.1))
        run = rotate_electronic_properties(run, *step)
        rec.record_oo(t, *step, -1.0, 0.0, run)
    z = np.load(tmp_path / "dump" / "latest_rot.npz")
    assert int(z["after_trial"]) == 1
    monkeypatch.setenv("VIZ_INIT_ROT", str(tmp_path / "dump" / "latest_rot.npz"))
    monkeypatch.setenv("VIZ_INIT_OCC", "1")
    again, _, _ = viz_hooks.apply_initial_rotation(ep, LOG)
    for x, y in zip(_ints(again)[0] + _ints(again)[1], _ints(run)[0] + _ints(run)[1]):
        assert np.abs(x - y).max() < 1e-12
    assert np.abs(again.ab_overlap - run.ab_overlap).max() < 1e-12
    for s in (0, 1):
        assert np.abs(again.occupancy_rdm1[s] - run.occupancy_rdm1[s]).max() < 1e-12
        assert np.abs(again.initial_occupancy[s] - run.initial_occupancy[s]).max() < 1e-12
    assert set(p.name for p in (tmp_path / "dump").iterdir()) >= {"oo_0000.npz", "oo_0001.npz"}


def test_recorded_gradient_is_the_energy_derivative_under_rotation(monkeypatch, tmp_path):
    """grad from the RDMs of a fixed CI vector = d/dt of that vector's energy in the integrals
    rotated by expm(t A) (rotate_electronic_properties), with dE = 0.5 sum(grad * A); <S^2> with
    the alpha-beta overlap matches PySCF."""
    ep, mo, s = _bs_chain()
    norb, nelec = 6, (3, 3)
    e0, civec = fci.direct_uhf.kernel(*_ints(ep), norb, nelec, conv_tol=1e-12)
    rng = np.random.default_rng(0)
    civec = civec + 0.2 * rng.normal(size=civec.shape)  # not stationary in the orbitals
    civec /= np.linalg.norm(civec)
    rdms = _solver_rdms(civec, norb, nelec)
    monkeypatch.delenv("VIZ_INIT_ROT", raising=False)
    monkeypatch.setenv("VIZ_DUMP_DIR", str(tmp_path / "dump"))
    _, rec = viz_hooks.setup(ep, SimpleNamespace(oo_resolve_rdms=False), LOG)
    res = SimpleNamespace(
        energy=_energy(ep, civec) - ep.nuclear_repulsion_energy,
        orbital_occupancies=(np.diag(rdms[0]), np.diag(rdms[1])), rdm1=rdms[0], rdm1_b=rdms[1],
        rdm2=rdms[2], rdm2_ab=rdms[3], rdm2_bb=rdms[4], gdb_dim=civec.size, spin_square=None,
    )
    rec.record_trial(0, res, ep)
    z = np.load(tmp_path / "dump" / "step_0000.npz")
    ga, gb = z["grad_a"], z["grad_b"]
    assert np.abs(ga + ga.T).max() < 1e-12 and np.linalg.norm(ga) > 1e-3
    for seed in (11, 12):
        a = rng.normal(size=(norb, norb)) * (seed - 10)
        b = rng.normal(size=(norb, norb))
        a, b = a - a.T, b - b.T
        h = 1e-5
        ep_p = rotate_electronic_properties(ep, scipy.linalg.expm(h * a), scipy.linalg.expm(h * b))
        ep_m = rotate_electronic_properties(ep, scipy.linalg.expm(-h * a), scipy.linalg.expm(-h * b))
        de_fd = (_energy(ep_p, civec) - _energy(ep_m, civec)) / (2 * h)
        de = 0.5 * (np.sum(ga * a) + np.sum(gb * b))
        assert de == pytest.approx(de_fd, rel=1e-6, abs=1e-8)
    (d1a, d1b), (d2aa, d2ab, d2bb) = fci.direct_uhf.make_rdm12s(civec, norb, nelec)
    s2_ref = fci.spin_op.spin_square_general(d1a, d1b, d2aa, d2ab, d2bb, mo, s)[0]
    assert float(z["spin_square"]) == pytest.approx(s2_ref, abs=1e-8)
    assert float(z["energy"]) == pytest.approx(_energy(ep, civec), abs=1e-12)
    assert np.array_equal(z["U_a"], np.eye(norb)) and int(z["gdb_dim"]) == civec.size


def test_oo_disable_flag(monkeypatch):
    monkeypatch.setenv("OO_DISABLE", "1")
    assert viz_hooks.oo_disabled()
    monkeypatch.setenv("OO_DISABLE", "0")
    assert not viz_hooks.oo_disabled()


def test_oo_warmup(monkeypatch):
    monkeypatch.delenv("VIZ_OO_WARMUP", raising=False)
    assert viz_hooks.oo_warmup_trials() == 0 and not viz_hooks.oo_held(0)
    monkeypatch.setenv("VIZ_OO_WARMUP", "")
    assert viz_hooks.oo_warmup_trials() == 0
    monkeypatch.setenv("VIZ_OO_WARMUP", "3")
    assert [viz_hooks.oo_held(i) for i in range(5)] == [True, True, True, False, False]
    monkeypatch.setenv("VIZ_OO_WARMUP", "0")
    assert not viz_hooks.oo_held(0)
    monkeypatch.setenv("VIZ_OO_WARMUP", "3")
    assert [viz_hooks.oo_first_after_warmup(i) for i in range(5)] == [False, False, False, True, False]
    monkeypatch.setenv("VIZ_OO_WARMUP", "0")
    assert not any(viz_hooks.oo_first_after_warmup(i) for i in range(3))
    for bad in ("-1", "two", "1.5"):
        monkeypatch.setenv("VIZ_OO_WARMUP", bad)
        with pytest.raises(ValueError, match="VIZ_OO_WARMUP"):
            viz_hooks.oo_warmup_trials()


def test_main_holds_oo_during_warmup():
    """The OO block in sbd.main is guarded by viz_hooks.oo_held (no orbital step while held)."""
    import inspect
    from sbd import main
    src = inspect.getsource(main)
    assert "_oo_held = do_orbital_opt and viz_hooks.oo_held(i)" in src
    assert "if do_orbital_opt and best_sbd_result is not None and not _oo_held:" in src
    assert "if _skip_nonbest and not _is_new_best and viz_hooks.oo_first_after_warmup(i):" in src


def test_resolve_path_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("VIZ_DUMP_DIR", str(tmp_path))
    monkeypatch.delenv("VIZ_INIT_ROT", raising=False)
    ep, _, _ = _bs_chain()
    with pytest.raises(ValueError, match="oo_resolve_rdms"):
        viz_hooks.setup(ep, SimpleNamespace(oo_resolve_rdms=True), LOG)


@pytest.mark.parametrize("flag", ["0", "1"])
def test_rdm2_dump_is_opt_in(monkeypatch, tmp_path, flag):
    ep, _, _ = _bs_chain()
    norb, nelec = 6, (3, 3)
    _, civec = fci.direct_uhf.kernel(*_ints(ep), norb, nelec, conv_tol=1e-12)
    rdms = _solver_rdms(civec, norb, nelec)
    monkeypatch.delenv("VIZ_INIT_ROT", raising=False)
    monkeypatch.setenv("VIZ_DUMP_DIR", str(tmp_path / "dump"))
    monkeypatch.setenv("VIZ_DUMP_RDM2", flag)
    _, rec = viz_hooks.setup(ep, SimpleNamespace(oo_resolve_rdms=False), LOG)
    res = SimpleNamespace(
        energy=-1.0, orbital_occupancies=(np.diag(rdms[0]), np.diag(rdms[1])), rdm1=rdms[0],
        rdm1_b=rdms[1], rdm2=rdms[2], rdm2_ab=rdms[3], rdm2_bb=rdms[4], gdb_dim=civec.size,
        spin_square=None,
    )
    rec.record_trial(0, res, ep)
    f = tmp_path / "dump" / "rdm2_0000.npz"
    assert f.exists() == (flag == "1")
    if flag == "1":
        z = np.load(f)
        assert z["rdm2_ab"].dtype == np.float32 and str(z["storage"]) == "prqs"
        for k, r in zip(("rdm2_aa", "rdm2_ab", "rdm2_bb"), rdms[2:]):
            assert np.abs(z[k] - r).max() < 1e-6
