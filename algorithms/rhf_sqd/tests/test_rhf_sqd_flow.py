"""The RHF-SQD flow body runs to the end with a random source and a fake solver.

It runs without a Prefect server: its tasks are called directly, walkers run one after another,
and artifacts are recorded instead of uploaded. The reference is the real RHF reference of the
H2O FCIDUMP (7 orbitals, 5 + 5 electrons).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qcsc_prefect.integrations.qiskit.sources import QuantumSourceBlock, QuantumSourceConfig
from qcsc_prefect_sbd import SBDResult, SBDSolverJob
from rhf_sqd import main, reference, sqd
from rhf_sqd.flow_params import FlowParameters

H2O = str(Path(__file__).resolve().parents[1] / "data/fcidump_H2O_STO3G.txt")
NELEC, NORB = 5, 7


class Done:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


class DoneList(list):
    def result(self):
        return [future.result() for future in self]


@pytest.fixture
def flow(monkeypatch, tmp_path):
    monkeypatch.setattr(
        QuantumSourceBlock,
        "load",
        classmethod(
            lambda cls, name, **kwargs: QuantumSourceBlock(config=QuantumSourceConfig("random"))
        ),
    )
    logger = SimpleNamespace(
        **{k: (lambda *a, **kw: None) for k in ("info", "debug", "exception", "warning")}
    )
    telemetry = []
    for module in (main, sqd, reference):
        monkeypatch.setattr(module, "get_run_logger", lambda: logger)
    monkeypatch.setattr(main, "create_table_artifact", lambda **kwargs: None)
    monkeypatch.setattr(
        main, "extend_table_artifact", lambda artifact_key, new_table: telemetry.extend(new_table)
    )
    monkeypatch.setattr(
        main, "compute_rhf_reference_from_fcidump", reference.compute_rhf_reference_from_fcidump.fn
    )
    for name in (
        "differential_evolution_trial",
        "mutation_and_crossover",
        "selection",
        "initialize_ucj_parameters",
    ):
        monkeypatch.setattr(main, name, getattr(main, name).fn)
    monkeypatch.setattr(main, "PrefectFutureList", DoneList)
    monkeypatch.setattr(
        main, "walker_sqd", SimpleNamespace(submit=lambda **kw: Done(sqd.walker_sqd.fn(**kw)))
    )
    monkeypatch.setattr(sqd, "save_ndarray", lambda **arrays: f"file://{tmp_path}/data.npz")
    for name in ("recover_configurations", "postselect_bitstrings", "subsample_close_shell"):
        monkeypatch.setattr(sqd, name, getattr(sqd, name).fn)

    def run(solver_block_ref="sbd_solver_job/sbd-rhf-solver", iterations=2, walkers=4, **extra):
        parameters = FlowParameters(
            **{
                "fcidump": H2O,
                "sqd_dim": 100,
                "quantum_source": "rhf-sqd-random",
                "solver_block_ref": solver_block_ref,
                "sampler": {"shots": 2000},
                "de_params": {"num_walkers": walkers, "iterations": iterations},
                **extra,
            }
        )
        return main.rhf_sqd_de.fn(parameters=parameters)

    run.telemetry = telemetry
    return run


# A non-Hartree-Fock determinant, so that it reaches the next generation as carryover.
CARRIED = int("1110110", 2)


def fake_solver(monkeypatch, integrals="restricted"):
    inputs = []

    class Fake:
        solver_mode = "cpu"

        def __init__(self):
            self.integrals = integrals

        async def run(self, **kwargs):
            inputs.append(kwargs)
            n = len(inputs)
            return SBDResult(
                energy=-80.0 - 0.001 * n,
                orbital_occupancies=(np.full(NORB, n / 100.0), np.full(NORB, n / 100.0)),
                carryover_bitstrings=np.array([[True] * 3 + [False, True, True, False]]),
            )

    monkeypatch.setattr(SBDSolverJob, "load", classmethod(lambda c, name: Fake()))
    return inputs


def test_closed_loop_passes_carryover_and_occupancies_to_the_next_generation(flow, monkeypatch):
    inputs = fake_solver(monkeypatch)
    recovered = []
    real = sqd.recover_configurations

    def spy(**kwargs):
        recovered.append(kwargs["avg_occupancies"])
        return real(**kwargs)

    monkeypatch.setattr(sqd, "recover_configurations", spy)
    energy = flow()
    assert len(inputs) == 8  # four walkers in each of two generations
    energies = [row["energy"] for row in flow.telemetry]
    assert energy == min(energies)
    # The carryover follows the Hartree-Fock string in the next generation.
    assert all(call["ci_strings"][0][1] == CARRIED for call in inputs[4:])
    for call in inputs:
        a, b = call["ci_strings"]
        assert a is b and a[0] == (1 << NELEC) - 1
        assert "one_body_tensor_b" not in call and call["nelec"] == (NELEC, NELEC)
    # Trial 0 recovers from the Hartree-Fock occupancies; trial 1 from the occupancies of the
    # best solve of trial 0 (the last walker's, whose energy is the lowest).
    hf = np.array([1.0] * NELEC + [0.0] * (NORB - NELEC))
    for occ in recovered[:4]:
        np.testing.assert_array_equal(occ[0], hf)
    for occ in recovered[4:]:
        np.testing.assert_array_equal(occ[0], np.full(NORB, 4 / 100.0))
    assert len(flow.telemetry) == 8


def test_closed_loop_refuses_an_unrestricted_solver_block_before_any_walker(flow, monkeypatch):
    inputs = fake_solver(monkeypatch, integrals="unrestricted")
    with pytest.raises(ValueError, match="integrals='restricted'"):
        flow()
    assert inputs == [] and flow.telemetry == []


def test_closed_loop_rejects_an_unknown_solver_before_any_walker(flow, monkeypatch):
    fake_solver(monkeypatch)
    with pytest.raises(ValueError, match="solver_block_ref"):
        flow("other_solver/x")
    assert flow.telemetry == []


def test_one_walker_reevaluates_the_same_population(flow, monkeypatch):
    inputs = fake_solver(monkeypatch)
    flow(walkers=1, iterations=3)
    assert len(inputs) == 3 and len(flow.telemetry) == 3


def test_the_flow_uses_an_explicit_thread_pool_task_runner():
    from prefect.task_runners import ThreadPoolTaskRunner

    assert isinstance(main.rhf_sqd_de.task_runner, ThreadPoolTaskRunner)
    assert main.rhf_sqd_de.name == "rhf_sqd_de"


def test_the_flow_hands_saved_pools_and_checkpoints_to_every_walker(flow, monkeypatch, tmp_path):
    fake_solver(monkeypatch)
    seen = []
    real = sqd.walker_sqd.fn

    def spy(**kwargs):
        seen.append((kwargs["sampler_params"].saved_samples, kwargs["checkpoint_dir"]))
        return real(**{**kwargs, "sampler_params": sqd.SamplerParameters(shots=200)})

    monkeypatch.setattr(main, "walker_sqd", SimpleNamespace(submit=lambda **kw: Done(spy(**kw))))
    flow(
        iterations=1,
        sampler={"shots": 200, "saved_samples": ["file:///pool.npz"]},
        checkpoint_dir=str(tmp_path / "ckpt"),
    )
    assert seen == [(["file:///pool.npz"], str(tmp_path / "ckpt"))] * 4
