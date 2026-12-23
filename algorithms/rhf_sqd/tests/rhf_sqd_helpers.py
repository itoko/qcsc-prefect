"""Helpers of the RHF-SQD tests: determinant encodings, a fake closed-shell solver, a walker runner.

The walker runs without a Prefect server: its tasks are called directly and the logger and the
array storage are replaced.
"""

from __future__ import annotations

import dataclasses
import itertools
from types import SimpleNamespace

import numpy as np
from qcsc_prefect.integrations.qiskit.sources.random import RandomSource
from qcsc_prefect_sbd import SBDResult
from rhf_sqd import sqd
from rhf_sqd.flow_params import CircuitParameters, SamplerParameters
from rhf_sqd.sampling import walker_seed

NORB, NELEC = 6, 3
SHA = "ab" * 32


def ints_to_rows(ints, norb):
    """CI-string ints -> (n, norb) bool rows (bit 0 = most significant), the carryover layout."""
    return np.array(
        [[(int(x) >> (norb - 1 - i)) & 1 for i in range(norb)] for x in ints], dtype=bool
    ).reshape(-1, norb)


def rows_to_ints(rows):
    rows = np.asarray(rows, dtype=bool)
    return [int("".join("1" if b else "0" for b in row), 2) for row in rows] if rows.size else []


def all_strings(norb, nelec):
    return sorted(sum(1 << p for p in c) for c in itertools.combinations(range(norb), nelec))


@dataclasses.dataclass
class Call:
    alpha: list
    beta: list
    kwargs: dict


class FakeSolver:
    """Stands in for SBDSolverJob.run. Like the real binary, the carryover it returns is a subset
    of the determinants it was given, and it records every call."""

    root_dir = None
    integrals = "restricted"
    solver_mode = "cpu"

    def __init__(self, n_co=4, energies=None):
        self.calls: list[Call] = []
        self.n_co = n_co
        self.energies = list(energies) if energies is not None else None

    async def run(self, *, ci_strings, nelec, norb, **kwargs):
        a, b = np.asarray(ci_strings[0]), np.asarray(ci_strings[1])
        self.calls.append(Call(a.tolist(), b.tolist(), kwargs))
        n = len(self.calls)
        energy = self.energies[n - 1] if self.energies is not None else -1.0 - 0.01 * n
        # Non-Hartree-Fock carryover, so that it can be told apart from the forced HF string.
        carried = [x for x in sorted(a.tolist()) if x != (1 << nelec[0]) - 1][: self.n_co]
        return SBDResult(
            energy=energy,
            orbital_occupancies=(np.full(norb, 0.1 * n), np.full(norb, 0.1 * n)),
            carryover_bitstrings=ints_to_rows(carried, norb),
        )


def fake_props(norb=NORB, nelec=NELEC):
    return SimpleNamespace(
        num_orbitals=norb,
        num_electrons=(nelec, nelec),
        one_body_tensor=np.diag(np.arange(norb, dtype=float)),
        two_body_tensor=np.zeros((norb,) * 4),
        nuclear_repulsion_energy=0.5,
        initial_occupancy=(np.full(norb, nelec / norb), np.full(norb, nelec / norb)),
        fcidump_sha256=SHA,
    )


class Logger:
    def __init__(self):
        self.warnings = []
        self.infos = []

    def info(self, message="", *args, **kwargs):
        self.infos.append((message, args))

    debug = exception = info

    def warning(self, message, *args, **kwargs):
        self.warnings.append(message % args)


def prepare_walker(monkeypatch, *, solver, source=None, saved=None, real_storage=False):
    """Replace the walker's Prefect calls, solver, source and (unless ``real_storage``) storage."""
    logger = Logger()
    monkeypatch.setattr(sqd, "get_run_logger", lambda: logger)
    monkeypatch.setattr(sqd.SBDSolverJob, "load", classmethod(lambda cls, name: solver))
    for name in ("recover_configurations", "postselect_bitstrings", "subsample_close_shell"):
        # Idempotent: a test may prepare a second walker after the first.
        task = getattr(sqd, name)
        monkeypatch.setattr(sqd, name, getattr(task, "fn", task))

    def load_source(quantum_source, *, num_orbitals, random_seed, trial_index, walker_index, **kw):
        if source is not None:
            return source
        return RandomSource(
            num_bits=2 * num_orbitals, seed=walker_seed(random_seed, trial_index, walker_index)
        )

    monkeypatch.setattr(sqd, "load_quantum_source", load_source)

    def save_ndarray(file_prefix, **arrays):
        if saved is not None:
            saved.append((file_prefix, arrays))
        return f"file:///stored/{file_prefix}.npz"

    if not real_storage:
        monkeypatch.setattr(sqd, "save_ndarray", save_ndarray)
    return logger


def run_walker(
    *,
    n_steps=1,
    carryover=None,
    ep=None,
    sqd_dim=100,
    shots=400,
    n_batches=1,
    use_reset_mitigation=True,
    ucj_parameter=None,
    saved_samples=(),
    allow_pool_mismatch=False,
    checkpoint_dir=None,
):
    return sqd.walker_sqd.fn(
        trial_index=0,
        walker_index=0,
        ucj_parameter=np.zeros(3) if ucj_parameter is None else ucj_parameter,
        circuit_params=CircuitParameters(use_reset_mitigation=use_reset_mitigation),
        elec_props=ep or fake_props(),
        aa_indices=[],
        ab_indices=[],
        carryover=np.full((0, NORB), False) if carryover is None else carryover,
        sqd_dim=sqd_dim,
        solver_block_name="x",
        quantum_source="test-source",
        random_seed=1,
        n_recovery_steps=n_steps,
        n_batches=n_batches,
        sampler_params=SamplerParameters(
            shots=shots,
            saved_samples=list(saved_samples),
            allow_pool_mismatch=allow_pool_mismatch,
        ),
        checkpoint_dir=checkpoint_dir,
    )
