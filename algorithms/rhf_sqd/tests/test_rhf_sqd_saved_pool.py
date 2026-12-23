"""The sample pool of device runs, saved pools and the recovery checkpoint of walker_sqd.

The walker runs without a Prefect server, with the real array storage in a temporary directory.
The solver is a stand-in whose results depend only on the determinants it receives, so that two
runs can be compared call for call.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from qcsc_prefect_sbd import SBDResult
from qiskit.primitives import PrimitiveResult, SamplerPubResult
from qiskit.primitives.containers import BitArray, DataBin
from rhf_sqd import checkpoint, data_io, sqd
from rhf_sqd_helpers import NELEC, NORB, SHA, fake_props, ints_to_rows, prepare_walker, run_walker


class DeviceSource:
    """A QuantumSource that needs a circuit and returns fixed meas and test registers."""

    backend_name = "fake-device"
    requires_circuit = True

    def __init__(self, meas: np.ndarray, test: np.ndarray):
        self.meas, self.test = meas, test
        self.circuits = []

    def sample(self, circuit=None, *, shots):
        self.circuits.append(circuit)
        data = DataBin(
            meas=BitArray.from_bool_array(self.meas), test=BitArray.from_bool_array(self.test)
        )
        return PrimitiveResult([SamplerPubResult(data, metadata={})], metadata={})


def device_samples(n=300, n_rejected=60, seed=0):
    rng = np.random.default_rng(seed)
    meas = rng.integers(2, size=(n, 2 * NORB), dtype=bool)
    test = np.zeros((n, 2 * NORB), dtype=bool)
    test[rng.choice(n, n_rejected, replace=False), 0] = True
    return meas, test


class InputSolver:
    """A stand-in for SBDSolverJob.run whose result is a function of its input only."""

    root_dir = None
    integrals = "restricted"
    solver_mode = "cpu"

    # The settings that enter a checkpoint's resume key, as on SBDSolverJob.
    block, iteration, tolerance, carryover_ratio, carryover_type = 4, 1, 1e-2, 0.1, 0
    user_args: list = []

    def __init__(self, fail_on_call: int | None = None, **settings):
        self.calls: list[list[int]] = []
        self.fail_on_call = fail_on_call
        self.__dict__.update(settings)

    async def run(self, *, ci_strings, nelec, norb, **kwargs):
        a = sorted(int(x) for x in np.asarray(ci_strings[0]))
        self.calls.append(a)
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("solver job killed")
        rows = ints_to_rows(a, norb)
        return SBDResult(
            energy=-1.0 - 1e-3 * len(a) ** 2 - 1e-9 * sum(a),
            orbital_occupancies=(rows.mean(axis=0), rows.mean(axis=0)),
            carryover_bitstrings=rows[1 : min(4, len(a))],
        )


@pytest.fixture
def storage(monkeypatch, tmp_path):
    monkeypatch.setattr(data_io, "S3Bucket", None)
    monkeypatch.setenv("SBD_LOCAL_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setattr(sqd, "create_lucj_circuit", lambda **kwargs: "lucj-circuit")
    return tmp_path


def _no_source(*args, **kwargs):
    raise AssertionError("this walker must not load the quantum source")


def device_run(monkeypatch, solver=None, samples=None, **kwargs):
    """A device walker; returns its result, its telemetry, the solver and the source."""
    solver = solver or InputSolver()
    source = DeviceSource(*(samples or device_samples()))
    logger = prepare_walker(monkeypatch, solver=solver, source=source, real_storage=True)
    (energy, carryover, result), telemetry = run_walker(**kwargs)
    return energy, carryover, result, telemetry, solver, source, logger


def saved_run(monkeypatch, pools, solver=None, **kwargs):
    solver = solver or InputSolver()
    logger = prepare_walker(monkeypatch, solver=solver, real_storage=True)
    monkeypatch.setattr(sqd, "load_quantum_source", _no_source)
    (energy, carryover, result), telemetry = run_walker(saved_samples=pools, **kwargs)
    return energy, carryover, result, telemetry, solver, logger


def _pool(telemetry):
    path = telemetry["raw_samples_path"].removeprefix("file://")
    with np.load(path, allow_pickle=False) as z:
        return path, {k: z[k] for k in z.files}


# ---- the pool of a device run -------------------------------------------------------------


def test_the_pool_keeps_the_mitigated_shots_and_the_reference_record(storage, monkeypatch):
    meas, test = device_samples()
    *_, telemetry, _, _, _ = device_run(monkeypatch, samples=(meas, test))
    path, arrays = _pool(telemetry)
    kept = meas[~test.any(axis=1)]
    assert arrays["num_shots"].tolist() == [len(kept)] == [telemetry["reset_test_passed_shots"]]
    assert arrays["num_bits"].tolist() == [2 * NORB]
    np.testing.assert_array_equal(
        BitArray(arrays["packed_bits"], 2 * NORB).array,
        BitArray.from_bool_array(kept).array,
    )
    meta = json.loads(str(arrays["ref_meta"][0]))
    assert meta == {
        "norb": NORB,
        "nelec": [NELEC, NELEC],
        "fcidump_sha256": SHA,
        "reference_tag": None,
        "method": "rhf",
        "bit_layout": sqd.BIT_LAYOUT,
    }
    assert arrays["ref_meta"].dtype.itemsize // 4 >= 2048


def test_a_failed_pool_save_does_not_stop_the_walker(storage, monkeypatch):
    def fail(**arrays):
        if arrays["file_prefix"].startswith("raw_samples_"):
            raise OSError("disk full")
        return "file:///stored.npz"

    solver = InputSolver()
    prepare_walker(monkeypatch, solver=solver, source=DeviceSource(*device_samples()))
    monkeypatch.setattr(sqd, "save_ndarray", fail)
    (energy, _, _), telemetry = run_walker()
    assert np.isfinite(energy) and "raw_samples_path" not in telemetry and solver.calls


# ---- saved pools ---------------------------------------------------------------------------


def test_a_reloaded_pool_gives_the_device_run_again(storage, monkeypatch):
    energy, carryover, _, telemetry, solver, _, _ = device_run(monkeypatch, n_steps=2, n_batches=2)
    pool = telemetry["raw_samples_path"]
    energy2, carryover2, _, telemetry2, solver2, _ = saved_run(
        monkeypatch, [pool], n_steps=2, n_batches=2
    )
    assert solver2.calls == solver.calls and len(solver.calls) == 4
    assert energy2 == energy and np.array_equal(carryover2, carryover)
    assert telemetry2["recovery_trace"] == telemetry["recovery_trace"]
    assert telemetry2["saved_samples_path"] == pool
    # A saved pool is diagonalized as it is: no new pool, no reset-mitigation record.
    for key in ("raw_samples_path", "shot_retention_rate", "reset_test_passed_shots"):
        assert key not in telemetry2


def test_a_pool_is_read_from_a_plain_path_too(storage, monkeypatch):
    *_, telemetry, solver, _, _ = device_run(monkeypatch)
    path = telemetry["raw_samples_path"].removeprefix("file://")
    *_, solver2, _ = saved_run(monkeypatch, [path])
    assert solver2.calls == solver.calls


def _write_pool(path, bits, ref_meta=None, **overrides):
    arrays = {
        "packed_bits": np.packbits(bits, axis=1),
        "num_bits": np.array([bits.shape[1]], dtype=np.int64),
        "num_shots": np.array([len(bits)], dtype=np.int64),
    }
    if ref_meta is not None:
        text = json.dumps(ref_meta)
        arrays["ref_meta"] = np.array([text], dtype=f"<U{len(text)}")
    arrays.update(overrides)
    np.savez(path, **arrays)
    return str(path)


def _bits(n=200, width=2 * NORB, seed=3):
    return np.random.default_rng(seed).integers(2, size=(n, width), dtype=np.uint8)


def test_a_pool_without_a_reference_record_is_used_with_a_warning(storage, monkeypatch):
    pool = _write_pool(storage / "pool.npz", _bits())
    energy, *_, solver, logger = saved_run(monkeypatch, [pool])
    assert solver.calls and np.isfinite(energy)
    assert any("has no reference record" in w for w in logger.warnings)


def test_a_pool_of_another_width_is_refused(storage, monkeypatch):
    pool = _write_pool(storage / "pool.npz", _bits(width=2 * NORB + 2))
    with pytest.raises(ValueError, match="num_bits=14"):
        saved_run(monkeypatch, [pool])


def _meta(**changes):
    meta = sqd._pool_ref_meta(fake_props())
    meta.update(changes)
    return meta


@pytest.mark.parametrize(
    "changes, what",
    [
        ({"fcidump_sha256": "cd" * 32}, "fcidump_sha256"),
        ({"nelec": [NELEC + 1, NELEC - 1]}, "nelec"),
        ({"method": "uhf"}, "method"),
    ],
)
def test_a_pool_of_another_reference_is_refused_unless_allowed(storage, monkeypatch, changes, what):
    pool = _write_pool(storage / "pool.npz", _bits(), ref_meta=_meta(**changes))
    with pytest.raises(ValueError, match=what):
        saved_run(monkeypatch, [pool])
    *_, solver, logger = saved_run(monkeypatch, [pool], allow_pool_mismatch=True)
    assert solver.calls and any("allow_pool_mismatch" in w for w in logger.warnings)


def test_a_pool_with_another_bit_layout_is_always_refused(storage, monkeypatch):
    pool = _write_pool(storage / "pool.npz", _bits(), ref_meta=_meta(bit_layout="little"))
    with pytest.raises(ValueError, match="bit_layout"):
        saved_run(monkeypatch, [pool], allow_pool_mismatch=True)


def test_a_damaged_pool_is_refused(storage, monkeypatch):
    pool = _write_pool(storage / "pool.npz", _bits(), num_shots=np.array([5]))
    with pytest.raises(ValueError, match="num_shots=5"):
        saved_run(monkeypatch, [pool])


def test_walkers_past_the_list_reuse_the_first_pool(storage, monkeypatch):
    first = _write_pool(storage / "a.npz", _bits(seed=1))
    second = _write_pool(storage / "b.npz", _bits(seed=2))
    prepare_walker(monkeypatch, solver=InputSolver(), real_storage=True)
    monkeypatch.setattr(sqd, "load_quantum_source", _no_source)
    used = []
    for walker in range(3):
        _, telemetry = sqd.walker_sqd.fn(
            trial_index=0,
            walker_index=walker,
            ucj_parameter=np.zeros(3),
            circuit_params=sqd.CircuitParameters(),
            elec_props=fake_props(),
            aa_indices=[],
            ab_indices=[],
            carryover=np.zeros((0, NORB), bool),
            sqd_dim=100,
            solver_block_name="x",
            quantum_source="unused",
            random_seed=1,
            sampler_params=sqd.SamplerParameters(saved_samples=[first, second]),
        )
        used.append(telemetry["saved_samples_path"])
    assert used == [first, second, first]


# ---- checkpoints ---------------------------------------------------------------------------


def test_a_resumed_run_makes_the_same_solves_as_an_uninterrupted_one(storage, monkeypatch):
    pool = _write_pool(storage / "pool.npz", _bits(), ref_meta=_meta())
    whole = saved_run(monkeypatch, [pool], n_steps=3, n_batches=2)
    ckpt = storage / "ckpt"
    killed = InputSolver(fail_on_call=4)  # the second batch of the second step
    with pytest.raises(RuntimeError, match="killed"):
        saved_run(monkeypatch, [pool], solver=killed, n_steps=3, n_batches=2, checkpoint_dir=ckpt)
    resumed = saved_run(monkeypatch, [pool], n_steps=3, n_batches=2, checkpoint_dir=ckpt)
    assert killed.calls[:2] + resumed[4].calls == whole[4].calls
    assert resumed[0] == whole[0] and np.array_equal(resumed[1], whole[1])
    assert resumed[3]["recovery_trace"] == whole[3]["recovery_trace"]
    assert resumed[3]["resumed_from_checkpoint"].endswith("ckpt_t00_w0.npz")


def test_a_fully_resumed_walker_returns_the_best_solve(storage, monkeypatch):
    pool = _write_pool(storage / "pool.npz", _bits(), ref_meta=_meta())
    ckpt = storage / "ckpt"
    energy, carryover, result, *_ = saved_run(monkeypatch, [pool], n_steps=2, checkpoint_dir=ckpt)
    energy2, carryover2, result2, _, solver2, _ = saved_run(
        monkeypatch, [pool], n_steps=2, checkpoint_dir=ckpt
    )
    assert solver2.calls == []
    assert energy2 == energy and np.array_equal(carryover2, carryover)
    # What the next trial takes from it: the occupancies of the best solve.
    for a, b in zip(result2.orbital_occupancies, result.orbital_occupancies, strict=True):
        np.testing.assert_array_equal(a, b)
    assert result2.energy == pytest.approx(result.energy, abs=1e-12)


def test_a_run_can_add_steps_to_a_finished_checkpoint(storage, monkeypatch):
    pool = _write_pool(storage / "pool.npz", _bits(), ref_meta=_meta())
    whole = saved_run(monkeypatch, [pool], n_steps=3)
    ckpt = storage / "ckpt"
    first = saved_run(monkeypatch, [pool], n_steps=2, checkpoint_dir=ckpt)
    more = saved_run(monkeypatch, [pool], n_steps=3, checkpoint_dir=ckpt)
    assert first[4].calls + more[4].calls == whole[4].calls
    assert more[0] == whole[0]


def test_a_checkpoint_of_more_steps_than_asked_is_refused(storage, monkeypatch):
    pool = _write_pool(storage / "pool.npz", _bits(), ref_meta=_meta())
    ckpt = storage / "ckpt"
    saved_run(monkeypatch, [pool], n_steps=3, checkpoint_dir=ckpt)
    with pytest.raises(ValueError, match="completed 3 recovery steps"):
        saved_run(monkeypatch, [pool], n_steps=2, checkpoint_dir=ckpt)


@pytest.mark.parametrize(
    "change, what", [({"sqd_dim": 64}, "sqd_dim"), ({"n_batches": 2}, "n_batches")]
)
def test_a_checkpoint_of_other_settings_is_refused(storage, monkeypatch, change, what):
    pool = _write_pool(storage / "pool.npz", _bits(), ref_meta=_meta())
    ckpt = storage / "ckpt"
    saved_run(monkeypatch, [pool], checkpoint_dir=ckpt)
    with pytest.raises(ValueError, match=what):
        saved_run(monkeypatch, [pool], checkpoint_dir=ckpt, **change)


def test_a_checkpoint_of_other_samples_is_refused(storage, monkeypatch):
    ckpt = storage / "ckpt"
    saved_run(monkeypatch, [_write_pool(storage / "a.npz", _bits(seed=1))], checkpoint_dir=ckpt)
    with pytest.raises(ValueError, match="samples_sha256"):
        saved_run(monkeypatch, [_write_pool(storage / "b.npz", _bits(seed=2))], checkpoint_dir=ckpt)


@pytest.mark.parametrize("setting", ["block", "tolerance", "carryover_type", "user_args"])
def test_a_checkpoint_of_other_solver_settings_is_refused(storage, monkeypatch, setting):
    pool = _write_pool(storage / "pool.npz", _bits(), ref_meta=_meta())
    ckpt = storage / "ckpt"
    saved_run(monkeypatch, [pool], checkpoint_dir=ckpt)
    other = {"block": 30, "tolerance": 1e-10, "carryover_type": 1, "user_args": ["--x"]}
    with pytest.raises(ValueError, match="solver"):
        saved_run(
            monkeypatch,
            [pool],
            solver=InputSolver(**{setting: other[setting]}),
            checkpoint_dir=ckpt,
        )


def test_where_the_solver_runs_may_change(storage, monkeypatch):
    pool = _write_pool(storage / "pool.npz", _bits(), ref_meta=_meta())
    ckpt = storage / "ckpt"
    saved_run(monkeypatch, [pool], n_steps=1, checkpoint_dir=ckpt)
    gpu = InputSolver(solver_mode="gpu", root_dir="/elsewhere")
    *_, solver, _ = saved_run(monkeypatch, [pool], solver=gpu, n_steps=2, checkpoint_dir=ckpt)
    assert len(solver.calls) == 1


def test_a_checkpoint_of_another_initial_carryover_is_refused(storage, monkeypatch):
    pool = _write_pool(storage / "pool.npz", _bits(), ref_meta=_meta())
    ckpt = storage / "ckpt"
    saved_run(monkeypatch, [pool], checkpoint_dir=ckpt)
    with pytest.raises(ValueError, match="initial"):
        saved_run(
            monkeypatch, [pool], carryover=ints_to_rows([0b001011], NORB), checkpoint_dir=ckpt
        )


@pytest.mark.parametrize("delta, resumes", [(2e-11, True), (1e-5, False)])
def test_initial_occupancies_are_compared_to_the_tolerance(storage, monkeypatch, delta, resumes):
    pool = _write_pool(storage / "pool.npz", _bits(), ref_meta=_meta())
    ckpt = storage / "ckpt"
    saved_run(monkeypatch, [pool], n_steps=1, checkpoint_dir=ckpt)
    props = fake_props()
    props.initial_occupancy = tuple(o + delta for o in props.initial_occupancy)
    if resumes:
        *_, solver, logger = saved_run(
            monkeypatch, [pool], ep=props, n_steps=1, checkpoint_dir=ckpt
        )
        assert solver.calls == []
        assert any("differs" in m and args[0] == "initial.occupancy" for m, args in logger.infos)
    else:
        with pytest.raises(ValueError, match="initial"):
            saved_run(monkeypatch, [pool], ep=props, n_steps=1, checkpoint_dir=ckpt)


def test_an_unreadable_checkpoint_starts_the_walker_again(storage, monkeypatch):
    pool = _write_pool(storage / "pool.npz", _bits(), ref_meta=_meta())
    ckpt = storage / "ckpt"
    ckpt.mkdir()
    (ckpt / "ckpt_t00_w0.npz").write_bytes(b"not a checkpoint")
    *_, solver, logger = saved_run(monkeypatch, [pool], checkpoint_dir=ckpt)
    assert solver.calls and any("ignoring unreadable checkpoint" in w for w in logger.warnings)


def test_a_device_walker_resumes_from_its_saved_pool_without_sampling(storage, monkeypatch):
    ckpt = storage / "ckpt"
    whole = device_run(monkeypatch, n_steps=2)
    killed = InputSolver(fail_on_call=2)
    with pytest.raises(RuntimeError, match="killed"):
        device_run(monkeypatch, solver=killed, n_steps=2, checkpoint_dir=ckpt)
    solver = InputSolver()
    prepare_walker(monkeypatch, solver=solver, real_storage=True)
    monkeypatch.setattr(sqd, "load_quantum_source", _no_source)
    (energy, _, _), telemetry = run_walker(n_steps=2, checkpoint_dir=ckpt)
    assert killed.calls[:1] + solver.calls == whole[4].calls
    assert energy == whole[0]
    # The resumed walker read the pool that the killed run saved.
    assert "raw_samples_t00_w0" in telemetry["raw_samples_path"]
    assert telemetry["resumed_from_checkpoint"].endswith("ckpt_t00_w0.npz")


def test_a_device_checkpoint_without_a_pool_stops_before_sampling(storage, monkeypatch):
    ckpt = storage / "ckpt"
    pool = _write_pool(storage / "pool.npz", _bits(), ref_meta=_meta())
    saved_run(monkeypatch, [pool], checkpoint_dir=ckpt)
    # Rewrite the checkpoint as if the device run's pool had not been saved.
    path = checkpoint.checkpoint_path(ckpt, 0, 0)
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["samples_uri"] = checkpoint._text(None)
    np.savez(path, **arrays)
    source = DeviceSource(*device_samples())
    prepare_walker(monkeypatch, solver=InputSolver(), source=source, real_storage=True)
    with pytest.raises(ValueError, match="names no saved pool"):
        run_walker(checkpoint_dir=ckpt)
    assert source.circuits == []


def test_writers_use_temporary_files_of_their_own(tmp_path, monkeypatch):
    names = []
    real = checkpoint.tempfile.mkstemp

    def spy(**kwargs):
        fd, name = real(**kwargs)
        names.append(name)
        return fd, name

    monkeypatch.setattr(checkpoint.tempfile, "mkstemp", spy)
    state = checkpoint.RecoveryState(
        next_step=1,
        avg_occ=(np.zeros(NORB), np.zeros(NORB)),
        carryover=np.zeros((0, NORB), bool),
        rng_state=np.random.default_rng(0).bit_generator.state,
    )
    log = type("L", (), {"info": lambda *a: None, "warning": lambda *a: None})()
    path = tmp_path / "ckpt_t00_w0.npz"
    for _ in range(2):
        checkpoint.save_checkpoint(path, {"norb": NORB}, state, log)
    assert len(set(names)) == 2 and path.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]
