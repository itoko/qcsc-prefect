"""Orbital-trajectory hooks for orbital-landscape studies (experiment branch only).

Every hook is off unless its environment variable is set, so a run without them is unchanged.

``VIZ_INIT_ROT=<npz>``
    Rotate the integrals read from the FCIDUMP by ``(Ua, Ub)`` before the first trial, with the
    convention of :func:`rotate_electronic_properties` (new orbitals = old orbitals @ U). A file
    with only ``Ua`` uses it for both spins. With ``VIZ_INIT_OCC=1`` the optional keys
    ``occ_rdm1_a`` / ``occ_rdm1_b`` (1-RDMs in the rotated orbitals) replace the HF occupancies
    that seed the first configuration recovery.
``VIZ_DUMP_DIR=<dir>``
    Write ``meta.json`` once, then per DE trial ``step_XXXX.npz`` (the orbitals the trial was
    solved in, its energy, RDM-derived quantities and the orbital gradient) and, when orbital
    optimization rotates the integrals, ``oo_XXXX.npz`` (the step) and ``latest_rot.npz`` (the
    orbitals of the next trial, in the ``VIZ_INIT_ROT`` format, to continue a run from).
``VIZ_DUMP_RDM2=1``
    With ``VIZ_DUMP_DIR``, also write ``rdm2_XXXX.npz`` per trial: the 2-RDM blocks ``rdm2_aa``,
    ``rdm2_ab``, ``rdm2_bb`` of the trial in the solver's prqs storage, as float32 (about 20 MB for
    36 orbitals), in the orbitals of that trial (``U_a`` / ``U_b`` of ``step_XXXX.npz``).
``VIZ_DUMP_DETS=1``
    With ``VIZ_DUMP_DIR`` and ``SBD_BASIS=gdb``, also write ``dets_XXXX.npz`` per trial: the
    determinants ``a`` / ``b`` (int strings, bit p = orbital p) and the coefficients ``c`` of the
    solution the trial recorded (the best recovery step), with ``energy_elec``, ``norb`` and
    ``nelec``. About 24 bytes per determinant (240 MB for 1e7).
``VIZ_FIXED_DETS=<npz>``
    With ``SBD_BASIS=gdb``: every solve diagonalizes exactly the determinants of that file (a
    ``dets_XXXX.npz``) instead of building a basis, in the current orbitals. Used with
    ``VIZ_INIT_ROT`` and one recovery step to evaluate E(orbitals of one run, determinants of
    another). With ``GDB_INIT_FROM_CARRY=1`` the Davidson starts from the heaviest determinant of
    the file.
``OO_DISABLE=1``
    Keep the solver RDMs (``do_rdm != 0``) but skip orbital optimization, so the orbitals stay
    fixed while ``<S^2>``, the RDMs and the gradient are still recorded.
``VIZ_OO_WARMUP=<n>``
    Hold the orbital optimization for the first ``n`` trials (trials ``0 .. n-1``): those trials
    only refine the determinant set and the occupancies in the starting orbitals, so the first
    orbital step uses a converged wavefunction. The first trial of a job starts without a carried
    subspace and can lie far above the converged energy; an orbital step from its RDMs can move
    good starting orbitals away. The first orbital step after the hold (after trial ``n``) is
    taken even if that trial did not set a new best energy (at fixed orbitals the converged
    energy only scatters by the recovery noise). Default 0 (no hold).

All orbital matrices are relative to the orbitals of the FCIDUMP the run read: a trial solved
with ``U_a``, ``U_b`` used the orbitals ``C_fcidump_a @ U_a`` and ``C_fcidump_b @ U_b``.

The gradient ``grad_a`` / ``grad_b`` is the derivative of the energy of the trial's RDMs with
respect to a rotation of the trial orbitals by ``expm(A)``, A antisymmetric: for p < q,
``grad[p, q] = dE / dA[p, q]`` with ``A[q, p] = -A[p, q]``, and ``grad`` is antisymmetric, so
``dE = 0.5 * sum(grad * dA)``. It is the gradient the orbital optimizer starts from.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

_ENV_PREFIXES = ("SBD_", "GDB_", "OO_", "VIZ_", "SQD_", "CR_", "N_RECOVERY", "ITERS", "SEED",
                 "FCIDUMP", "POOL", "QSOURCE", "DATASET", "NUM_WALKERS", "MODE", "SLURM_JOB_ID",
                 "SLURM_ARRAY")


def oo_disabled() -> bool:
    """True when ``OO_DISABLE=1`` asks for fixed orbitals with RDM output kept."""
    return os.environ.get("OO_DISABLE", "0") == "1"


def oo_warmup_trials() -> int:
    """Number of leading trials without orbital optimization (``VIZ_OO_WARMUP``, default 0)."""
    raw = os.environ.get("VIZ_OO_WARMUP", "").strip()
    if not raw:
        return 0
    try:
        n = int(raw)
    except ValueError:
        raise ValueError(f"VIZ_OO_WARMUP={raw!r}: expected a non-negative integer") from None
    if n < 0:
        raise ValueError(f"VIZ_OO_WARMUP={raw!r}: expected a non-negative integer")
    return n


def oo_held(trial_index: int) -> bool:
    """True when ``VIZ_OO_WARMUP`` holds the orbital optimization after trial ``trial_index``."""
    return trial_index < oo_warmup_trials()


def oo_first_after_warmup(trial_index: int) -> bool:
    """True for the trial right after a ``VIZ_OO_WARMUP`` hold (its orbital step is not gated)."""
    n = oo_warmup_trials()
    return n > 0 and trial_index == n


def dump_dets_enabled() -> bool:
    """True when ``VIZ_DUMP_DETS=1`` and ``VIZ_DUMP_DIR`` ask for the solved determinants."""
    return (os.environ.get("VIZ_DUMP_DETS", "0") == "1"
            and bool(os.environ.get("VIZ_DUMP_DIR", "").strip()))


def dets_sibling(carry_path: str) -> str:
    """The determinant file written next to a carried-determinant file (``VIZ_DUMP_DETS``)."""
    root = carry_path[:-4] if carry_path.endswith(".npz") else carry_path
    return root + "_dets.npz"


def write_dets_file(path: str, a, b, c, *, energy_elec: float, norb: int, nelec) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, a=np.asarray(a, dtype=np.int64), b=np.asarray(b, dtype=np.int64),
                 c=np.asarray(c, dtype=np.float64), energy_elec=np.float64(energy_elec),
                 norb=np.int64(norb), nelec=np.asarray(nelec, dtype=np.int64))
    os.replace(tmp, path)


def _popcount(x: np.ndarray) -> np.ndarray:
    """Number of set bits of non-negative int64 values (SWAR; no numpy 2 bitwise_count)."""
    v = np.asarray(x, dtype=np.int64).astype(np.uint64)
    v = v - ((v >> np.uint64(1)) & np.uint64(0x5555555555555555))
    v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((v * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)


def fixed_dets(norb: int, num_elec) -> tuple[np.ndarray, np.ndarray, np.ndarray, str] | None:
    """``VIZ_FIXED_DETS``: (a, b, c, path) of the file, checked against the run; None if unset."""
    path = os.environ.get("VIZ_FIXED_DETS", "").strip()
    if not path:
        return None
    with np.load(path) as z:
        a, b, c = (np.asarray(z[k]) for k in ("a", "b", "c"))
        f_norb = int(z["norb"]) if "norb" in z.files else norb
    if f_norb != norb:
        raise ValueError(f"VIZ_FIXED_DETS {path}: norb {f_norb} != {norb}")
    if not (a.shape == b.shape == c.shape and a.ndim == 1 and a.size > 0):
        raise ValueError(f"VIZ_FIXED_DETS {path}: a, b, c must be 1-D of one length")
    for name, s, n_el in (("alpha", a, num_elec[0]), ("beta", b, num_elec[1])):
        if np.any(s < 0) or np.any(s >> norb):
            raise ValueError(f"VIZ_FIXED_DETS {path}: {name} strings outside {norb} orbitals")
        if np.any(_popcount(s) != int(n_el)):
            raise ValueError(f"VIZ_FIXED_DETS {path}: {name} strings without {n_el} electrons")
    return a.astype(np.int64), b.astype(np.int64), c.astype(np.float64), os.path.abspath(path)


def _sha1(path: str | os.PathLike) -> str | None:
    try:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _git_commit() -> str | None:
    try:
        here = Path(__file__).resolve().parent
        out = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True,
            timeout=10, check=False,
        )
        commit = out.stdout.strip() or None
        dirty = subprocess.run(
            ["git", "-C", str(here), "diff", "--quiet", "HEAD"], capture_output=True, timeout=10,
            check=False,
        ).returncode != 0
        return f"{commit}+dirty" if commit and dirty else commit
    except Exception:
        return None


def _antisym_from_triu(x: np.ndarray, n: int) -> np.ndarray:
    a = np.zeros((n, n), dtype=np.float64)
    a[np.triu_indices(n, k=1)] = x
    return a - a.T


def apply_initial_rotation(elec_props, logger):
    """Apply ``VIZ_INIT_ROT`` to the integrals. Returns ``(elec_props, Ua, Ub)``.

    ``Ua`` / ``Ub`` are the identity when the variable is unset.
    """
    from qcsc_workflow_utility.orbital_opt import rotate_electronic_properties

    n = elec_props.num_orbitals
    path = os.environ.get("VIZ_INIT_ROT", "").strip()
    if not path:
        return elec_props, np.eye(n), np.eye(n)
    with np.load(path) as z:
        ua = np.asarray(z["Ua"], dtype=np.float64)
        ub = np.asarray(z["Ub"], dtype=np.float64) if "Ub" in z.files else ua.copy()
        occ = None
        if os.environ.get("VIZ_INIT_OCC", "0") == "1":
            if "occ_rdm1_a" not in z.files:
                raise ValueError(f"VIZ_INIT_OCC=1 but {path} has no occ_rdm1_a / occ_rdm1_b")
            occ = (np.asarray(z["occ_rdm1_a"], dtype=np.float64),
                   np.asarray(z["occ_rdm1_b"], dtype=np.float64))
    for name, u in (("Ua", ua), ("Ub", ub)):
        if u.shape != (n, n):
            raise ValueError(f"VIZ_INIT_ROT {name} shape {u.shape} != ({n}, {n})")
        dev = float(np.max(np.abs(u.T @ u - np.eye(n))))
        if dev > 1e-8:
            raise ValueError(f"VIZ_INIT_ROT {name} is not orthogonal (max |U^T U - 1| = {dev:.2e})")
    if not elec_props.unrestricted and float(np.max(np.abs(ua - ub))) > 1e-12:
        raise ValueError("VIZ_INIT_ROT: RHF integrals take one rotation (Ua == Ub)")
    elec_props = rotate_electronic_properties(elec_props, ua, ub)
    if occ is not None:
        elec_props = elec_props.model_copy(update={
            "occupancy_rdm1": occ,
            "initial_occupancy": (np.diag(occ[0]).copy(), np.diag(occ[1]).copy()),
        })
    logger.info(
        "[viz] initial rotation from %s (sha1 %s): |Ua - 1|=%.4f |Ub - 1|=%.4f |Ua - Ub|=%.4f, "
        "occupancy seed=%s",
        os.path.abspath(path), _sha1(path), float(np.linalg.norm(ua - np.eye(n))),
        float(np.linalg.norm(ub - np.eye(n))), float(np.linalg.norm(ua - ub)),
        "file" if occ is not None else "HF",
    )
    return elec_props, ua, ub


def orbital_gradient(elec_props, rdm1_a, rdm1_b, rdm2_aa, rdm2_ab, rdm2_bb):
    """Orbital gradient (grad_a, grad_b) of the fixed-RDM energy at U = 1 (see module doc).

    The RDMs are in the solver's prqs storage. Returns ``(None, None)`` without JAX.
    """
    from qcsc_workflow_utility.orbital_opt import _make_jax_uhf_obj_and_grad

    n = elec_props.num_orbitals
    n_p = n * (n - 1) // 2
    _, grad = _make_jax_uhf_obj_and_grad(
        n, n_p, rdm1_a, rdm1_b, rdm2_aa, rdm2_ab, rdm2_bb,
        elec_props.one_body_tensor, elec_props.one_body_tensor_b,
        elec_props.two_body_tensor, elec_props.two_body_tensor_ab, elec_props.two_body_tensor_bb,
        float(elec_props.nuclear_repulsion_energy), False,
    )
    if grad is None:
        return None, None
    g = np.asarray(grad(np.zeros(2 * n_p, dtype=np.float64)), dtype=np.float64)
    return _antisym_from_triu(g[:n_p], n), _antisym_from_triu(g[n_p:], n)


class TrajectoryRecorder:
    """Writes the ``VIZ_DUMP_DIR`` files and tracks the cumulative orbital rotation."""

    def __init__(self, dump_dir: str | None, ua: np.ndarray, ub: np.ndarray, logger):
        self.dir = Path(dump_dir) if dump_dir else None
        self.ua = np.array(ua, dtype=np.float64)
        self.ub = np.array(ub, dtype=np.float64)
        self.logger = logger
        self.t0 = time.time()
        self.t_last = self.t0
        if self.dir is not None:
            self.dir.mkdir(parents=True, exist_ok=True)

    @property
    def enabled(self) -> bool:
        return self.dir is not None

    def write_meta(self, parameters, elec_props, *, oo_method: str, do_orbital_opt: bool) -> None:
        if not self.enabled:
            return
        try:
            params = parameters.model_dump(mode="json")
        except Exception:
            params = {"repr": repr(parameters)}
        meta = {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "fcidump": os.path.abspath(parameters.fcidump),
            "fcidump_sha1": _sha1(parameters.fcidump),
            "init_rot": os.environ.get("VIZ_INIT_ROT") or None,
            "init_rot_sha1": _sha1(os.environ["VIZ_INIT_ROT"]) if os.environ.get("VIZ_INIT_ROT") else None,
            "pool_sha1": _sha1(os.environ["POOL"]) if os.environ.get("POOL") else None,
            "qcsc_commit": _git_commit(),
            "norb": int(elec_props.num_orbitals),
            "nelec": [int(n) for n in elec_props.num_electrons],
            "unrestricted": bool(elec_props.unrestricted),
            "oo_method": oo_method,
            "orbital_optimization": bool(do_orbital_opt),
            "oo_disable": oo_disabled(),
            "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith(_ENV_PREFIXES)},
            "parameters": params,
        }
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        np.savez(self.dir / "init_rot.npz", Ua=self.ua, Ub=self.ub)

    def record_trial(self, trial: int, sbd_result, elec_props) -> None:
        """Write step_XXXX.npz for the trial just solved with the current orbitals."""
        if not self.enabled:
            return
        now = time.time()
        data = {
            "trial": trial, "U_a": self.ua, "U_b": self.ub,
            "wall_trial_s": now - self.t_last, "wall_total_s": now - self.t0,
            "nuc": float(elec_props.nuclear_repulsion_energy),
        }
        self.t_last = now
        if sbd_result is None:
            data["energy"] = np.nan
        else:
            data["energy"] = float(sbd_result.energy) + data["nuc"]
            data["energy_elec"] = float(sbd_result.energy)
            if sbd_result.gdb_dim is not None:
                data["gdb_dim"] = int(sbd_result.gdb_dim)
            if sbd_result.spin_square is not None:
                data["spin_square_solver"] = float(sbd_result.spin_square)
            data["occ_a"], data["occ_b"] = (np.asarray(o, dtype=np.float64)
                                            for o in sbd_result.orbital_occupancies)
            rdms = (sbd_result.rdm1, sbd_result.rdm1_b, sbd_result.rdm2, sbd_result.rdm2_ab,
                    sbd_result.rdm2_bb)
            if all(r is not None for r in rdms):
                data["rdm1_a"], data["rdm1_b"] = np.asarray(rdms[0]), np.asarray(rdms[1])
                if elec_props.ab_overlap is not None:
                    data["ab_overlap"] = np.asarray(elec_props.ab_overlap)
                try:
                    from qcsc_workflow_utility.orbital_opt import spin_square_from_rdms

                    data["spin_square"] = spin_square_from_rdms(
                        *rdms, ab_overlap=elec_props.ab_overlap)
                except Exception as exc:
                    self.logger.warning("[viz] trial %d: <S^2> skipped (%s)", trial, exc)
                if elec_props.unrestricted:
                    try:
                        ga, gb = orbital_gradient(elec_props, *rdms)
                        if ga is not None:
                            data["grad_a"], data["grad_b"] = ga, gb
                    except Exception as exc:
                        self.logger.warning("[viz] trial %d: orbital gradient skipped (%s)",
                                            trial, exc)
        np.savez(self.dir / f"step_{trial:04d}.npz", **data)
        carry_path = getattr(sbd_result, "gdb_carry_path", None) if sbd_result is not None else None
        if dump_dets_enabled() and carry_path:
            src = dets_sibling(carry_path)
            dst = self.dir / f"dets_{trial:04d}.npz"
            if os.path.exists(src):
                shutil.move(src, dst)
                self.logger.info("[viz] trial %d: determinants of the recorded solve -> %s",
                                 trial, dst)
            else:
                self.logger.warning("[viz] trial %d: VIZ_DUMP_DETS=1 but %s is missing",
                                    trial, src)
        if (os.environ.get("VIZ_DUMP_RDM2", "0") == "1" and sbd_result is not None
                and all(r is not None for r in (sbd_result.rdm2, sbd_result.rdm2_ab, sbd_result.rdm2_bb))):
            np.savez(self.dir / f"rdm2_{trial:04d}.npz",
                     rdm2_aa=np.asarray(sbd_result.rdm2, dtype=np.float32),
                     rdm2_ab=np.asarray(sbd_result.rdm2_ab, dtype=np.float32),
                     rdm2_bb=np.asarray(sbd_result.rdm2_bb, dtype=np.float32), storage="prqs")
        self.logger.info(
            "[viz] trial %d: E=%.10f dim=%s <S^2>=%s |grad|=%s -> %s",
            trial, data["energy"], data.get("gdb_dim", "n/a"),
            f"{data['spin_square']:.6f}" if "spin_square" in data else "n/a",
            f"{np.linalg.norm(np.concatenate([data['grad_a'], data['grad_b']])) / np.sqrt(2):.3e}"
            if "grad_a" in data else "n/a",
            self.dir / f"step_{trial:04d}.npz",
        )

    def record_oo(self, trial: int, ua_step, ub_step, e_oo: float, grad_norm: float,
                  elec_props) -> None:
        """Compose the OO step into the cumulative rotation; write oo_XXXX.npz, latest_rot.npz."""
        self.ua = self.ua @ np.asarray(ua_step, dtype=np.float64)
        self.ub = self.ub @ np.asarray(ub_step, dtype=np.float64)
        if not self.enabled:
            return
        np.savez(self.dir / f"oo_{trial:04d}.npz", trial=trial, Ua_step=ua_step, Ub_step=ub_step,
                 e_oo=float(e_oo), grad_norm=float(grad_norm), U_a=self.ua, U_b=self.ub)
        latest = {"Ua": self.ua, "Ub": self.ub, "after_trial": trial}
        if elec_props.occupancy_rdm1 is not None:
            latest["occ_rdm1_a"], latest["occ_rdm1_b"] = (np.asarray(g)
                                                          for g in elec_props.occupancy_rdm1)
        tmp = self.dir / "latest_rot.tmp.npz"
        np.savez(tmp, **latest)
        os.replace(tmp, self.dir / "latest_rot.npz")


def setup(elec_props, parameters, logger):
    """Apply ``VIZ_INIT_ROT`` and build the recorder. Returns ``(elec_props, recorder)``."""
    elec_props, ua, ub = apply_initial_rotation(elec_props, logger)
    dump_dir = os.environ.get("VIZ_DUMP_DIR", "").strip() or None
    if dump_dir and getattr(parameters, "oo_resolve_rdms", False):
        raise ValueError("VIZ_DUMP_DIR does not track the oo_resolve_rdms rotation path")
    return elec_props, TrajectoryRecorder(dump_dir, ua, ub, logger)
