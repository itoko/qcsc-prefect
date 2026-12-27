# Workflow for observability demo on Miyabi

import asyncio
import dataclasses
import itertools
import json
from datetime import datetime, timezone
from time import perf_counter
from typing import Any

import os
import numpy as np
from prefect import get_run_logger, task
from prefect.variables import Variable
from prefect_qiskit import QuantumRuntime
from qcsc_workflow_utility.chem import ElectronicProperties, NpStrict1DArrayF64
from qiskit.primitives.containers import BitArray
from qiskit_addon_sqd.configuration_recovery import (
    post_select_by_hamming_weight,
)
from qiskit_addon_sqd.configuration_recovery import (
    recover_configurations as _recover_configurations,
)
from qiskit_addon_sqd.counts import bit_array_to_arrays, generate_bit_array_uniform

from .data_io import load_ndarray, save_ndarray
from .flow_params import CircuitParameters
from .lucj import create_lucj_circuit
from .np_type_extension import (
    NpStrict1DArrayLL,
    NpStrict2DArrayBool,
)
from .solver_job import SBDResult, SBDSolverJob
from . import gdb_basis
from . import viz_hooks
from .prefect_qiskit_patch import apply_twirling_patch
from .hw_mitigation import apply_measure_flip, flip_bitarray, prepare_isa
from .transpile_custom import (
    find_optimal_layout,
    transpile_circuit,
    transpile_lucj_error_aware,
)

# prefect_qiskit 0.2.0's sampler Options schema silently drops the `twirling` block (no field +
# extra="ignore"), so --measure-twirling never reached the device. Patch the schema at import so the
# twirling option survives validation in the sampler process (this module runs the sampler call).
apply_twirling_patch()

# Convert Addon function into Prefect Task
def _recover_configurations_selected(**kwargs):
    """qiskit_addon_sqd's recover_configurations, or the vectorized one with SQD_FAST_RECOVERY=1
    (sbd.fast_recovery; same rule and distribution, different random draws)."""
    if os.environ.get("SQD_FAST_RECOVERY", "0") == "1":
        from .fast_recovery import recover_configurations_vectorized

        return recover_configurations_vectorized(**kwargs)
    return _recover_configurations(**kwargs)


recover_configurations = task(_recover_configurations_selected, name="recover_configurations")

MODULE_RNG = np.random.default_rng(seed=1333)


def _backend_from_runtime(runtime: QuantumRuntime):
    """Reconstruct the real IBM BackendV2 (with calibration) from the runtime's credentials.

    prefect_qiskit's QuantumRuntime exposes only a Target via get_target(), but ffsim's
    generate_lucj_pass_manager needs a BackendV2 to read per-qubit/per-edge error rates for the
    error-aware layout. The runtime already holds the IBM api_key + crn, so we build a
    QiskitRuntimeService from those and fetch the backend by resource_name -- no new credential
    path, same instance the sampler uses.
    """
    from qiskit_ibm_runtime import QiskitRuntimeService

    creds = runtime.credentials
    service = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token=creds.api_key.get_secret_value()
        if hasattr(creds.api_key, "get_secret_value")
        else str(creds.api_key),
        instance=creds.crn,
    )
    return service.backend(runtime.resource_name)


def _spin_halves_as_ints(
    bitstrings: np.ndarray, norb: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split (beta-left, alpha-right) bool bitstrings into per-spin integer strings.

    Layout matches subsample_open_shell / recover_configurations: bits [:norb] are beta,
    bits [norb:] are alpha; bit 0 is the most-significant in the printed string.
    """
    weights = (1 << np.arange(norb - 1, -1, -1)).astype(np.int64)
    beta = (bitstrings[:, :norb].astype(np.int64) * weights).sum(axis=1)
    alpha = (bitstrings[:, norb:].astype(np.int64) * weights).sum(axis=1)
    return alpha, beta


def _comprehensive_summary(
    logger,
    *,
    raw_bitstrings: np.ndarray,
    raw_probs: np.ndarray,
    norb: int,
    num_elec_a: int,
    num_elec_b: int,
    sqd_dim: int,
    n_batches: int,
    n_recovery_steps: int,
    best_energy: float,
    best_net_dim: int,
    work_dir: str | None = None,
    walker_tag: str = "",
) -> None:
    """Emit a comprehensive end-of-walker diagnostic: distinct-string counts, the sqd_dim mapping,
    per-spin probability-weighted frequencies, a top-20 table, and (if matplotlib is available) a
    saved bar plot of the top-20 string probabilities.

    All quantities are derived from the raw measured pool (raw_bitstrings / raw_probs), so this
    documents exactly what the device produced and how it maps into the diagonalized subspace.
    """
    n_total = int(raw_bitstrings.shape[0])
    if n_total == 0:
        logger.info("[summary]%s empty raw pool; nothing to summarize.", walker_tag)
        return

    probs = np.asarray(raw_probs, dtype=np.float64)
    alpha_ints, beta_ints = _spin_halves_as_ints(raw_bitstrings, norb)
    hf_a = (1 << num_elec_a) - 1

    # Aggregate probability per distinct spin-half string (a half repeats across many full configs).
    def _agg(ints: np.ndarray):
        uniq, inv = np.unique(ints, return_inverse=True)
        pw = np.zeros(uniq.size, dtype=np.float64)
        np.add.at(pw, inv, probs)
        order = np.argsort(pw)[::-1]
        return uniq[order], pw[order]

    a_uniq, a_pw = _agg(alpha_ints)
    b_uniq, b_pw = _agg(beta_ints)

    import math as _math

    full_a = _math.comb(norb, num_elec_a)
    full_b = _math.comb(norb, num_elec_b)
    dets_per_spin = int(sqd_dim**0.5)

    def _exc(x: int, ne: int) -> int:
        hf = (1 << ne) - 1
        return bin(int(x) ^ hf).count("1") // 2

    logger.info("[summary]%s ================= COMPREHENSIVE WALKER SUMMARY =================",
                walker_tag)
    logger.info("[summary]%s system: norb=%d nelec=(%d,%d)  |  best_energy=%.6f",
                walker_tag, norb, num_elec_a, num_elec_b, best_energy)
    logger.info("[summary]%s raw pool: %d measured configs, %d distinct full configs",
                walker_tag, n_total, int(np.unique(raw_bitstrings, axis=0).shape[0]))
    logger.info(
        "[summary]%s distinct ALPHA strings seen: %d / %d possible (%.3f%%)  |  "
        "distinct BETA strings seen: %d / %d possible (%.3f%%)",
        walker_tag, a_uniq.size, full_a, 100.0 * a_uniq.size / full_a,
        b_uniq.size, full_b, 100.0 * b_uniq.size / full_b,
    )
    logger.info(
        "[summary]%s sqd_dim=%d -> sqrt=%d dets/spin -> net CI matrix = %d x %d = %d "
        "(kept top %d of %d distinct alpha, top %d of %d distinct beta per batch); "
        "n_batches=%d, n_recovery_steps=%d, achieved net_dim=%d",
        walker_tag, sqd_dim, dets_per_spin, dets_per_spin, dets_per_spin,
        dets_per_spin * dets_per_spin,
        min(dets_per_spin, a_uniq.size), a_uniq.size,
        min(dets_per_spin, b_uniq.size), b_uniq.size,
        n_batches, n_recovery_steps, best_net_dim,
    )
    # Probability mass captured by the top dets_per_spin strings (what one batch can hold).
    a_top_mass = float(a_pw[:dets_per_spin].sum())
    b_top_mass = float(b_pw[:dets_per_spin].sum())
    logger.info(
        "[summary]%s probability mass in top-%d strings: alpha=%.4f beta=%.4f  "
        "(alpha p: max=%.2e median=%.2e min=%.2e)",
        walker_tag, dets_per_spin, a_top_mass, b_top_mass,
        float(a_pw[0]), float(np.median(a_pw)), float(a_pw[-1]),
    )

    # Top-20 ALPHA strings table.
    top = min(20, a_uniq.size)
    logger.info("[summary]%s top-%d ALPHA strings by probability:", walker_tag, top)
    logger.info("[summary]%s   rank  bitstring%s  prob       exc  (HF=%0*d)",
                walker_tag, " " * max(0, norb - 9), norb, hf_a)
    for i in range(top):
        s = format(int(a_uniq[i]), f"0{norb}b")
        logger.info("[summary]%s   %4d  %s  %.4e  %3d", walker_tag, i + 1, s,
                    float(a_pw[i]), _exc(int(a_uniq[i]), num_elec_a))
    # Top-20 BETA strings table.
    topb = min(20, b_uniq.size)
    logger.info("[summary]%s top-%d BETA strings by probability:", walker_tag, topb)
    for i in range(topb):
        s = format(int(b_uniq[i]), f"0{norb}b")
        logger.info("[summary]%s   %4d  %s  %.4e  %3d", walker_tag, i + 1, s,
                    float(b_pw[i]), _exc(int(b_uniq[i]), num_elec_b))

    # Optional plot of the top-20 alpha/beta probabilities, saved next to the work dir.
    try:
        import os

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, uniq, pw, label, ne in (
            (axes[0], a_uniq, a_pw, "alpha", num_elec_a),
            (axes[1], b_uniq, b_pw, "beta", num_elec_b),
        ):
            k = min(20, uniq.size)
            labels = [format(int(uniq[i]), f"0{norb}b") for i in range(k)]
            colors = [
                "#2c3e50" if _exc(int(uniq[i]), ne) == 0
                else ("#27ae60" if _exc(int(uniq[i]), ne) <= 2 else "#c0392b")
                for i in range(k)
            ]
            ax.bar(range(k), pw[:k], color=colors)
            ax.set_xticks(range(k))
            ax.set_xticklabels(labels, rotation=90, fontsize=5, family="monospace")
            ax.set_ylabel("aggregated probability")
            ax.set_title(f"top-{k} {label} strings (HF=navy, S/D=green, >2exc=red)")
        fig.tight_layout()
        out_dir = work_dir if work_dir and os.path.isdir(work_dir) else "."
        out = os.path.join(out_dir, f"summary_top20{walker_tag.replace(' ', '_') or ''}.png")
        fig.savefig(out, dpi=130)
        plt.close(fig)
        logger.info("[summary]%s top-20 probability plot saved: %s", walker_tag, out)
    except Exception as exc:  # plotting is best-effort; never fail the run on it
        logger.info("[summary]%s plot skipped (%s: %s)", walker_tag,
                    type(exc).__name__, str(exc)[:120])

    logger.info("[summary]%s ===============================================================",
                walker_tag)


def _compute_excitation_counts(ci_strings: np.ndarray, num_elec: int) -> dict[str, int]:
    """Compute excitation-level counts from Hartree-Fock.

    Returns dict with keys: HF, S, D, T, Q, high5 (>=5 excitations), max_exc, n_total, n_unique.
    """
    ci = np.asarray(ci_strings, dtype=np.int64).reshape(-1)
    if ci.size == 0:
        return {"HF": 0, "S": 0, "D": 0, "T": 0, "Q": 0, "high5": 0,
                "max_exc": 0, "n_total": 0, "n_unique": 0}
    hf = (1 << num_elec) - 1
    exc = np.array([bin(int(x) ^ hf).count("1") // 2 for x in ci])
    return {
        "HF": int(np.sum(exc == 0)),
        "S": int(np.sum(exc == 1)),
        "D": int(np.sum(exc == 2)),
        "T": int(np.sum(exc == 3)),
        "Q": int(np.sum(exc == 4)),
        "high5": int(np.sum(exc >= 5)),
        "max_exc": int(exc.max()),
        "n_total": int(ci.size),
        "n_unique": len(set(ci.tolist())),
    }


def _excitation_summary(ci_strings: np.ndarray, num_elec: int) -> str:
    """Summarize a determinant list by excitation level from Hartree-Fock.

    The Hamiltonian only couples HF to single/double excitations (Slater-Condon), so a subspace
    dominated by high (>2) excitations cannot lower the energy below HF. This is the key diagnostic
    for why a large subspace can still collapse to the SCF energy. Returns a compact histogram.
    """
    counts = _compute_excitation_counts(ci_strings, num_elec)
    if counts["n_total"] == 0:
        return "empty"
    n_sd = counts["S"] + counts["D"]              # singles+doubles (the terms that couple to HF)
    n_high = counts["n_total"] - counts["HF"] - n_sd  # >2 (triples and above)
    return (
        f"n={counts['n_total']} unique={counts['n_unique']} HF={counts['HF']} "
        f"S={counts['S']} D={counts['D']} T={counts['T']} singles+doubles={n_sd} "
        f"higher(>2)={n_high} max_exc={counts['max_exc']}"
    )


@task(
    task_run_name="run_sqd_#{trial_index:02d}-{walker_index}",
)
def walker_sqd(
    trial_index: int,
    walker_index: int,
    ucj_parameter: NpStrict1DArrayF64,
    circuit_params: CircuitParameters,
    elec_props: ElectronicProperties,
    aa_indices: list[tuple[int, int]],
    ab_indices: list[tuple[int, int]],
    carryover: NpStrict2DArrayBool,
    sqd_dim: int,
    solver_block_name: str,
    quantum_source: str,
    random_seed: int,
    n_recovery_steps: int = 1,
    n_batches: int = 1,
    seed_cisd: int = 0,
    seed_budget_frac: float = 1.0,
    hci_boost: int = 0,
    hci_boost_max: int = 20000,
    hci_boost_ncore: int = 200,
    recomb_boost: bool = False,
    recomb_max_parents: int = 250,
    gdb_carry: str | None = None,
) -> tuple[tuple[float, NpStrict2DArrayBool, "SBDResult | None"], dict[str, Any]]:
    logger = get_run_logger()
    davidson_solver = SBDSolverJob.load(solver_block_name)

    # General determinant basis (SBD_BASIS=gdb; sbd/gdb_basis.py): the subspace is a determinant
    # list, and the determinants carried to the next solve live in a file (gdb_carry: the previous
    # trial's best one, or None for the first solve).
    _gdb_cfg = None
    if gdb_basis.gdb_enabled():
        if getattr(davidson_solver, "basis", "tpb") != "gdb":
            raise ValueError("SBD_BASIS=gdb needs a solver block with basis='gdb'")
        _gdb_cfg = gdb_basis.gdb_config()
    _gdb_files: list[str] = []      # carried-determinant files this walker wrote

    # Opt-in same-spin recombination candidate booster (see _recombine_same_spin_candidates).
    # Env-var override lets existing env-var-driven launcher scripts opt in without new CLI/flow
    # parameter plumbing, matching the FE4S4_CKPT_DIR convention.
    recomb_boost = recomb_boost or os.environ.get("FE4S4_RECOMB_BOOST", "0") == "1"
    recomb_max_parents = int(os.environ.get("FE4S4_RECOMB_MAX_PARENTS", str(recomb_max_parents)))
    seed_budget_frac = float(os.environ.get("FE4S4_SEED_BUDGET_FRAC", str(seed_budget_frac)))

    telemetry = {
        "trial_index": trial_index,
        "walker_index": walker_index,
    }

    options = Variable.get("sqd_options", default={"params": {"shots": 100_000}})
    runtime = None

    if quantum_source == "real-device":
        try:
            runtime = QuantumRuntime.load("ibm-runner")
        except ValueError as exc:
            raise RuntimeError(
                "Quantum source 'real-device' requested but QuantumRuntime block "
                "'ibm-runner' is not defined. Set quantum_source='random' to use "
                "deterministic random sampling instead."
            ) from exc

    if runtime is not None:
        logger.info("Preparing quantum sampling on backend %s.", runtime.resource_name)
        target_start = perf_counter()
        target = runtime.get_target()
        logger.info(
            "Loaded backend target for %s in %.2fs.",
            runtime.resource_name,
            perf_counter() - target_start,
        )
        vir_circuit = create_lucj_circuit(
            ucj_parameter=ucj_parameter,
            elec_props=elec_props,
            aa_indices=aa_indices,
            ab_indices=ab_indices,
            n_lucj_layers=circuit_params.n_lucj_layers,
            use_reset_mitigation=circuit_params.use_reset_mitigation,
        )
        if circuit_params.fixed_layout_file:
            # Opt-in (sbd/hw_mitigation.py): the given layout kept as is, broken edges dropped,
            # optionally rzz/cz chosen per edge. Replaces the error-aware / Sabre layout below.
            transpile_start = perf_counter()
            isa_circuit = prepare_isa(
                vir_circuit,
                target,
                circuit_params,
                norb=elec_props.num_orbitals,
                logger=logger,
            )
            logger.info(
                "Completed fixed-layout ISA transpilation for %s in %.2fs.",
                runtime.resource_name,
                perf_counter() - transpile_start,
            )
        elif circuit_params.use_error_aware_layout:
            # LUCJ-aware, error-aware mapping (ffsim generate_lucj_pass_manager): requests the
            # alpha-beta coupling pairs in priority order + drops high-2q/readout-error qubits.
            # Replaces the noise-only Sabre search below.
            logger.info(
                "Using error-aware LUCJ layout for backend %s "
                "(connectivity=%s, 2q_err_thr=%s, readout_err_thr=%s, ab_pairs=%s).",
                runtime.resource_name,
                circuit_params.layout_connectivity,
                circuit_params.two_qubit_error_threshold,
                circuit_params.readout_error_threshold,
                len(ab_indices),
            )
            transpile_start = perf_counter()
            isa_circuit = transpile_lucj_error_aware(
                circuit=vir_circuit,
                backend=_backend_from_runtime(runtime),
                norb=elec_props.num_orbitals,
                aa_indices=aa_indices,
                ab_indices=ab_indices,
                bb_indices=None,
                connectivity=circuit_params.layout_connectivity,
                two_qubit_error_threshold=circuit_params.two_qubit_error_threshold,
                readout_error_threshold=circuit_params.readout_error_threshold,
                optimization_level=circuit_params.optimization_level,
            )
            logger.info(
                "Completed error-aware ISA transpilation for %s in %.2fs.",
                runtime.resource_name,
                perf_counter() - transpile_start,
            )
        else:
            logger.info(
                "Searching ISA layout for backend %s "
                "(max_iterations=%s, swap_trials=%s, layout_trials=%s).",
                runtime.resource_name,
                circuit_params.sabre_max_iterations,
                circuit_params.sabre_swap_trials,
                circuit_params.sabre_layout_trials,
            )
            layout = find_optimal_layout(
                test_circuit=vir_circuit,
                target=target,
                optimization_level=circuit_params.optimization_level,
                max_iterations=circuit_params.sabre_max_iterations,
                swap_trials=circuit_params.sabre_swap_trials,
                layout_trials=circuit_params.sabre_layout_trials,
            )
            logger.info("Transpiling ISA circuit for backend %s.", runtime.resource_name)
            transpile_start = perf_counter()
            isa_circuit = transpile_circuit(
                circuit=vir_circuit,
                target=target,
                layout=layout,
                optimization_level=circuit_params.optimization_level,
            )
            logger.info(
                "Completed ISA transpilation for %s in %.2fs.",
                runtime.resource_name,
                perf_counter() - transpile_start,
            )
        # Opt-in measure flip (sbd/hw_mitigation.py): only when the HF state has more 1s than 0s.
        # The sampled meas bits are flipped back below, after reset mitigation.
        isa_circuit, measure_flipped = apply_measure_flip(
            isa_circuit,
            circuit_params,
            norb=elec_props.num_orbitals,
            nelec=elec_props.num_electrons,
            logger=logger,
        )
        # Shot batching: reach a large effective shot count by submitting K smaller sampler jobs
        # and mixing them, instead of one huge job (which times out / can exceed IBM's per-job
        # cap). n_shot_batches lives at the TOP LEVEL of the options dict (not inside params, which
        # hits the IBM REST schema). K=1 (default) is byte-for-byte the original single submission.
        total_shots = int(options.get("params", {}).get("shots", 100_000))
        n_shot_batches = max(1, int(options.get("n_shot_batches", 1)))
        per_batch_shots = max(1, total_shots // n_shot_batches)

        # Per-call options must carry only the IBM params; strip the harness-only n_shot_batches.
        batch_options = {k: v for k, v in options.items() if k != "n_shot_batches"}
        batch_options = {**batch_options, "params": {**batch_options.get("params", {})}}
        batch_options["params"]["shots"] = per_batch_shots

        logger.info(
            "Submitting sampler workload to %s (shots=%s = %d batch(es) x %d).",
            runtime.resource_name,
            total_shots,
            n_shot_batches,
            per_batch_shots,
        )
        sampling_start = perf_counter()
        batch_arrays = []
        raw_shot_total = 0
        kept_shot_total = 0
        for shot_batch in range(n_shot_batches):
            try:
                pub_result = runtime.sampler(
                    sampler_pubs=[(isa_circuit,)],
                    options=batch_options,
                    tags=["res: quantum"],
                )
            except Exception:
                logger.exception(
                    "Sampler submission or execution failed for backend %s (shot batch %d/%d).",
                    runtime.resource_name,
                    shot_batch + 1,
                    n_shot_batches,
                )
                raise
            # Reset mitigation is applied per batch (the test register is per submission).
            meas_bits = pub_result[0].data.meas
            if circuit_params.use_reset_mitigation:
                test_bits = pub_result[0].data.test
                kept = meas_bits.get_bitstrings(test_bits.bitcount() == 0)
                if len(kept) == 0:
                    # The reset-test register rejected every shot in this batch. This is expected on
                    # mock/simulator backends that do not model the reset ancilla; on real hardware
                    # it would mean a wholly failed batch. Either way, an empty batch must not crash
                    # the flow (BitArray.from_samples([]) raises), so fall back to the unmitigated
                    # shots for this batch and warn.
                    logger.warning(
                        "Reset mitigation kept 0/%d shots on %s (shot batch %d/%d); "
                        "falling back to unmitigated shots for this batch.",
                        meas_bits.num_shots,
                        runtime.resource_name,
                        shot_batch + 1,
                        n_shot_batches,
                    )
                    batch_array = meas_bits
                else:
                    batch_array = BitArray.from_samples(kept, num_bits=meas_bits.num_bits)
            else:
                batch_array = meas_bits
            if measure_flipped:
                batch_array = flip_bitarray(batch_array)
            batch_arrays.append(batch_array)
            raw_shot_total += int(meas_bits.num_shots)
            kept_shot_total += int(batch_array.num_shots)
            if n_shot_batches > 1:
                logger.info(
                    "[diag] shot batch %d/%d: %d kept / %d shots",
                    shot_batch + 1, n_shot_batches, batch_array.num_shots, meas_bits.num_shots,
                )

        # Mix the batches into a single pool (sum of shots); K=1 just uses the lone array.
        bit_array = (
            batch_arrays[0] if n_shot_batches == 1 else BitArray.concatenate_shots(batch_arrays)
        )
        logger.info(
            "Completed %d sampler batch(es) on %s in %.2fs (merged %d kept shots).",
            n_shot_batches,
            runtime.resource_name,
            perf_counter() - sampling_start,
            kept_shot_total,
        )
        # Update application telemetry (aggregate retention over all batches).
        telemetry.update(
            shot_retention_rate=float(kept_shot_total / raw_shot_total) if raw_shot_total else 0.0,
        )

        # Persist the merged sample pool ONCE, before any diagonalization, so this (expensive,
        # real-hardware) sample can be re-diagonalized later without re-sampling. Best-effort:
        # a failed save must never abort a hardware run. Reload with quantum_source="saved".
        try:
            pool_path = save_ndarray(
                file_prefix=f"raw_samples_t{trial_index:02d}_w{walker_index}",
                packed_bits=bit_array.array,
                num_bits=np.array([bit_array.num_bits], dtype=np.int64),
                num_shots=np.array([bit_array.num_shots], dtype=np.int64),
            )
            telemetry["raw_samples_path"] = pool_path
            logger.info(
                "[persist] merged %d-shot pool (trial %d walker %d) saved: %s",
                int(bit_array.num_shots), trial_index, walker_index, pool_path,
            )
        except Exception:
            logger.exception("[persist] failed to save merged sample pool (continuing).")
    elif quantum_source == "saved":
        # Reload a previously persisted merged pool and diagonalize from it — no IBM call, no
        # credentials. options["saved_samples"] is a per-walker list of saved-artifact paths (the
        # file://... or S3 keys returned by the persist step above).
        saved_paths = options.get("saved_samples")
        if not saved_paths:
            raise RuntimeError(
                "quantum_source='saved' but no saved_samples path (got "
                f"{saved_paths!r}). Set --saved-samples-dir / SBD_SAVED_SAMPLES_DIR to the "
                "persisted pool(s)."
            )
        # One pool per walker when provided; otherwise all walkers reuse the same saved pool. A
        # reused saved sample is the molecule's single sampled distribution -- differential-evolution
        # walkers vary only the LUCJ parameters, so diagonalizing every walker from the shared pool
        # is correct (and required for num_walkers > 1 with a single persisted pool, e.g. the
        # orbital-optimization DE runs).
        pool_path = saved_paths[walker_index] if walker_index < len(saved_paths) else saved_paths[0]
        logger.info("Loading saved sample pool for walker %d: %s", walker_index, pool_path)
        packed = load_ndarray(pool_path, "packed_bits")
        num_bits = int(load_ndarray(pool_path, "num_bits")[0])
        bit_array = BitArray(packed, num_bits)
        logger.info(
            "[saved] loaded %d-shot pool (%d bits) from %s",
            int(bit_array.num_shots), num_bits, pool_path,
        )
    else:
        # Random sampling
        # Isolate bitstring seed from the module seed for equivalent control with real device path.
        seed = int(
            random_seed
            + ((trial_index + walker_index) * (trial_index + walker_index + 1) // 2 + walker_index)
        )
        logger.info("Sampling bitstrings with RNG seed %s", seed)
        bit_array = generate_bit_array_uniform(
            num_samples=options.get("params", {}).get("shots", 100_000),
            num_bits=elec_props.num_orbitals * 2,
            rand_seed=seed,
        )

    logger.debug("Starting configuration recovery and diagonalization.")
    raw_bitstrings, raw_probs = bit_array_to_arrays(bit_array)
    norb = elec_props.num_orbitals
    num_elec_a, num_elec_b = elec_props.num_electrons

    # SQD self-consistency configuration-recovery loop.
    #
    # Canonical SQD iterates: recover configurations using the current average orbital
    # occupancies -> postselect -> subsample -> exactly diagonalize the subspace -> read updated
    # occupancies from the solver -> recover again. Recovery always re-uses the SAME raw quantum
    # samples (no re-sampling of the device); only the occupancies, and hence the recovered/
    # subsampled subspace, evolve. We keep the best (lowest-energy) pass.
    #
    # avg_occ starts from elec_props.initial_occupancy (per-spin): the HF 1/0 occupancies in trial
    # 0, the previous trial's SQD 1-RDM diagonal afterwards (main._carry_sqd_occupancy). It is
    # refreshed each pass from the SBD solver's orbital_occupancies. n_recovery_steps=1 reproduces
    # the previous single-pass behavior exactly.
    avg_occ = elec_props.initial_occupancy

    # ---- checkpoint / resume ----------------------------------------------------------------
    # A long (many-step) recovery run can be killed (wall-clock, node fault, or a native-solver
    # wedge) and lose everything, since the only inter-step state is the occupancy `avg_occ` that
    # steers the next pass (+ best energy + carryover). Persist that state after every step so the
    # run can restart mid-trajectory. Opt-in via FE4S4_CKPT_DIR; per-(trial,walker) file so
    # multi-walker runs don't clobber each other. Absent env -> exact previous behavior.
    _ckpt_dir = os.environ.get("FE4S4_CKPT_DIR", "").strip()
    _ckpt_path = None
    _resume_step = 0
    _resume_best = None
    if _ckpt_dir:
        os.makedirs(_ckpt_dir, exist_ok=True)
        _ckpt_path = os.path.join(_ckpt_dir, f"ckpt_t{trial_index:02d}_w{walker_index}.npz")
        if os.path.exists(_ckpt_path):
            try:
                _ck = np.load(_ckpt_path, allow_pickle=False)
                avg_occ = (_ck["occ_a"], _ck["occ_b"])
                _resume_step = int(_ck["next_step"])
                _resume_best = float(_ck["best_energy"])
                _co = _ck["carryover"]
                if _co.size:
                    carryover = _co.astype(bool)
                if "next_gdb_carry" in _ck.files and str(_ck["next_gdb_carry"]):
                    gdb_carry = str(_ck["next_gdb_carry"])
                logger.info(
                    "[ckpt] RESUME from %s: completed %d step(s), best_energy so far=%.6f",
                    _ckpt_path, _resume_step, float(_ck["best_energy"]),
                )
            except Exception as _cexc:  # a corrupt ckpt must never block a fresh start
                logger.info("[ckpt] ignoring unreadable checkpoint %s (%s)", _ckpt_path, _cexc)
                _resume_step = 0
                _resume_best = None
    # -----------------------------------------------------------------------------------------

    # Per-walker random generator. recover_configurations and the subsample routines must draw
    # INDEPENDENT subspaces for each walker, otherwise differential evolution / multi-walker
    # averaging sees correlated draws and loses its diversity. A module-global Generator also races
    # under the threaded (concurrent) task runner. Derive a deterministic, per-(trial, walker)
    # seed -- reusing the same Cantor-pairing offset as the random-source path above -- so runs stay
    # reproducible while every walker is independent.
    walker_seed = int(
        random_seed
        + ((trial_index + walker_index) * (trial_index + walker_index + 1) // 2 + walker_index)
    )
    walker_rng = np.random.default_rng(seed=walker_seed)

    best_energy: float | None = None
    if _resume_best is not None:
        best_energy = _resume_best  # resumed best floor; a worse new step won't overwrite it
    best_carryover: NpStrict2DArrayBool | None = None
    best_sbd_result: "SBDResult | None" = None  # SBDResult (RDMs) of the best pass, for orbital opt
    best_report_s3: str | None = None
    best_num_post = 0
    best_net_dim = 0

    # Per-recovery-step trajectory for offline analysis / presentation plots. telemetry otherwise
    # keeps only the single best pass, so the per-iteration curve (energy, subspace dim, spin
    # density, useful-det fraction, occupancies) would be unrecoverable except by log-scraping.
    # Purely diagnostic; appended once per pass and never read back inside the loop.
    recovery_trace: list[dict] = []
    # Previous step's carryover set (as a set of row-bytes) for the carryover-acquisition metric
    # |chi_co,g \ chi_co,g-1| -- the number of NEW carryover determinants introduced at step g
    # (arXiv:2405.05068 / the observability study arXiv:2512.05484 Fig. 4b). A decreasing trend
    # means the high-weight determinants are found early and then persist -> carryover working.
    prev_carryover_keys: set[bytes] | None = None

    # One-time diagnostics on the raw quantum samples (before any recovery).
    logger.info(
        "[diag] raw samples: %d bitstrings, %d unique (norb=%d, nelec=(%d,%d))",
        raw_bitstrings.shape[0],
        len({row.tobytes() for row in raw_bitstrings}),
        norb,
        num_elec_a,
        num_elec_b,
    )

    for recovery_step in range(n_recovery_steps):
        if recovery_step < _resume_step:
            continue  # already completed in a prior run (checkpoint resume)
        # [diag] occupancies feeding this recovery pass (per-spin); fractional values are what
        # configuration recovery needs to bias toward correlated configs.
        occ_a_arr, occ_b_arr = np.asarray(avg_occ[0]), np.asarray(avg_occ[1])
        n_frac = int(np.sum((occ_a_arr > 0.01) & (occ_a_arr < 0.99))) + int(
            np.sum((occ_b_arr > 0.01) & (occ_b_arr < 0.99))
        )
        logger.info(
            "[diag] recovery %d/%d input occ: sum_a=%.3f sum_b=%.3f fractional=%d",
            recovery_step + 1,
            n_recovery_steps,
            float(occ_a_arr.sum()),
            float(occ_b_arr.sum()),
            n_frac,
        )

        bitstrings, probs = recover_configurations(
            bitstring_matrix=raw_bitstrings,
            probabilities=raw_probs,
            avg_occupancies=avg_occ,
            num_elec_a=num_elec_a,
            num_elec_b=num_elec_b,
            rand_seed=walker_rng,
        )
        bitstrings_post, probs_post = postselect_bitstrings(
            bitstring_matrix=bitstrings,
            probabilities=probs,
            hamming_right=num_elec_a,
            hamming_left=num_elec_b,
        )
        # [diag] how many configs survive Hamming-weight post-selection (the usable subspace seed).
        logger.info(
            "[diag] recovery %d/%d post-select: %d / %d configs survived (%d unique)",
            recovery_step + 1,
            n_recovery_steps,
            bitstrings_post.shape[0],
            bitstrings.shape[0],
            len({row.tobytes() for row in bitstrings_post}) if bitstrings_post.shape[0] else 0,
        )

        # [diag] chemistry sanity: every post-selected config must sit in exactly the
        # (num_elec_a alpha, num_elec_b beta) sector, which fixes Sz = (na - nb)/2 exactly. The
        # bitstring layout is (beta-left [:norb], alpha-right [norb:]); see subsample_open_shell.
        if bitstrings_post.shape[0]:
            beta_pop = bitstrings_post[:, :norb].sum(axis=1)
            alpha_pop = bitstrings_post[:, norb:].sum(axis=1)
            sector_ok = bool(
                np.all(alpha_pop == num_elec_a) and np.all(beta_pop == num_elec_b)
            )
            if not sector_ok:
                logger.warning(
                    "[diag] recovery %d/%d post-select LEAKED wrong (Na,Nb) sector: "
                    "alpha in %s, beta in %s (expected %d, %d)",
                    recovery_step + 1, n_recovery_steps,
                    sorted(set(alpha_pop.tolist())), sorted(set(beta_pop.tolist())),
                    num_elec_a, num_elec_b,
                )

        if bitstrings_post.shape[0]:
            _alpha_i, _beta_i = _spin_halves_as_ints(bitstrings_post, norb)
            _hf_a = (1 << num_elec_a) - 1
            _hf_b = (1 << num_elec_b) - 1
            _tot = np.array([
                bin(int(a) ^ _hf_a).count("1") // 2 + bin(int(b) ^ _hf_b).count("1") // 2
                for a, b in zip(_alpha_i, _beta_i)
            ])
            _p = np.asarray(probs_post, dtype=np.float64)
            _psum = float(_p.sum())
            _p = _p / _psum if _psum > 0 else _p
            logger.info(
                "[exc-pop] recovery %d/%d prob-weighted population: "
                "HF=%.4f {1-2}=%.4f {3}=%.4f {4}=%.4f {>4}=%.4f",
                recovery_step + 1, n_recovery_steps,
                float(_p[_tot == 0].sum()),
                float(_p[(_tot >= 1) & (_tot <= 2)].sum()),
                float(_p[_tot == 3].sum()),
                float(_p[_tot == 4].sum()),
                float(_p[_tot > 4].sum()),
            )
            logger.info(
                "[exc-cnt] recovery %d/%d post-select config counts: "
                "HF=%d {1-2}=%d {3}=%d {4}=%d {>4}=%d  total=%d",
                recovery_step + 1, n_recovery_steps,
                int((_tot == 0).sum()),
                int(((_tot >= 1) & (_tot <= 2)).sum()),
                int((_tot == 3).sum()),
                int((_tot == 4).sum()),
                int((_tot > 4).sum()),
                int(_tot.size),
            )

        # K-batch SQD (arXiv:2405.05068): draw n_batches independent subspaces from the SAME
        # recovered distribution, diagonalize each, then take the MINIMUM energy as the variational
        # estimate and the MEAN occupancy across batches to feed the next recovery pass. A single
        # batch's occupancy is too noisy to steer recovery; averaging over batches stabilizes it.
        if elec_props.unrestricted:
            carryover_b = carryover[:, :norb]
            carryover_a = (
                carryover[:, norb:] if carryover.shape[1] >= 2 * norb else carryover[:, :norb]
            )

        batch_energy: float | None = None  # min over batches (the variational estimate)
        batch_carryover = None  # carryover of the best (lowest-energy) batch
        batch_sbd_result = None  # SBDResult of the best (lowest-energy) batch (for orbital opt)
        batch_net_dim = 0
        batch_save_kwargs: dict = {}
        batch_energies: list[float] = []  # every batch's total energy, for a min/mean/std summary
        occ_a_accum = np.zeros(norb, dtype=np.float64)
        occ_b_accum = np.zeros(norb, dtype=np.float64)

        for batch in range(n_batches):
            if _gdb_cfg is not None:
                sbd_result, this_carryover, this_net_dim = _gdb_solve(
                    _gdb_cfg, davidson_solver, gdb_carry, _gdb_files,
                    bitstrings_post=bitstrings_post, probs_post=probs_post, carryover=carryover,
                    sqd_dim=sqd_dim, norb=norb, num_elec=(num_elec_a, num_elec_b),
                    elec_props=elec_props, rng=walker_rng, seed_cisd=seed_cisd,
                    seed_budget_frac=seed_budget_frac, recomb_boost=recomb_boost,
                    recomb_max_parents=recomb_max_parents, trial_index=trial_index,
                    walker_index=walker_index, recovery_step=recovery_step,
                    n_recovery_steps=n_recovery_steps, batch=batch, logger=logger,
                )
                # the subspace is not a string product: no alphadets, so the in-process
                # re-diagonalizations (OO_RESOLVE / OO_CHECK) skip
                this_save_kwargs = {}
            elif elec_props.unrestricted:
                ci_a, ci_b = subsample_open_shell(
                    bitstring_matrix=bitstrings_post,
                    probabilities=probs_post,
                    carryover_a=carryover_a,
                    carryover_b=carryover_b,
                    subspace_dim=sqd_dim,
                    norb=norb,
                    num_elec_a=num_elec_a,
                    num_elec_b=num_elec_b,
                    rng=walker_rng,
                    seed_cisd=seed_cisd,
                    seed_budget_frac=seed_budget_frac,
                    recomb_boost=recomb_boost,
                    recomb_max_parents=recomb_max_parents,
                )
                if batch == 0:
                    # [diag] excitation profile of batch 0 (make-or-break: a subspace dominated by
                    # >2 excitations cannot couple to HF and the energy stays at SCF).
                    logger.info("[diag] recovery %d/%d alpha dets: %s", recovery_step + 1,
                                n_recovery_steps, _excitation_summary(ci_a, num_elec_a))
                    logger.info("[diag] recovery %d/%d beta  dets: %s", recovery_step + 1,
                                n_recovery_steps, _excitation_summary(ci_b, num_elec_b))
                sbd_result = asyncio.run(
                    davidson_solver.run(
                        ci_strings=(ci_a, ci_b),
                        one_body_tensor=elec_props.one_body_tensor,
                        two_body_tensor=elec_props.two_body_tensor,
                        norb=norb,
                        nelec=elec_props.num_electrons,
                        one_body_tensor_b=elec_props.one_body_tensor_b,
                        two_body_tensor_ab=elec_props.two_body_tensor_ab,
                        two_body_tensor_bb=elec_props.two_body_tensor_bb,
                    )
                )
                this_carryover = _stack_spin_carryover(
                    carryover_a=sbd_result.carryover_bitstrings,
                    carryover_b=sbd_result.carryover_bitstrings_b,
                    norb=norb,
                )
                this_net_dim = int(len(ci_a) * len(ci_b))
                this_save_kwargs = dict(alphadets=ci_a, betadets=ci_b)
            else:
                ci_strings = subsample_close_shell(
                    bitstring_matrix=bitstrings_post,
                    probabilities=probs_post,
                    carryover=carryover,
                    subspace_dim=sqd_dim,
                    norb=norb,
                    num_elec_a=num_elec_a,
                    rng=walker_rng,
                    seed_cisd=seed_cisd,
                    seed_budget_frac=seed_budget_frac,
                    recomb_boost=recomb_boost,
                    recomb_max_parents=recomb_max_parents,
                )
                if batch == 0:
                    logger.info("[diag] recovery %d/%d dets: %s", recovery_step + 1,
                                n_recovery_steps, _excitation_summary(ci_strings, num_elec_a))
                sbd_result = asyncio.run(
                    davidson_solver.run(
                        ci_strings=(ci_strings, ci_strings),
                        one_body_tensor=elec_props.one_body_tensor,
                        two_body_tensor=elec_props.two_body_tensor,
                        norb=norb,
                        nelec=elec_props.num_electrons,
                    )
                )
                this_carryover = sbd_result.carryover_bitstrings
                this_net_dim = int(len(ci_strings) ** 2)
                this_save_kwargs = dict(alphadets=ci_strings)

            # --- HCI importance booster (OPT-IN, hci_boost>0; default OFF => this block is skipped) ---
            # After the solve, take the high-weight core (carryover ~ large-|c| dets), generate its
            # single+double connected children (=> triples/quads by IMPORTANCE, not sampling frequency),
            # augment the subspace and re-solve ONCE, keeping the lower energy. Addresses the recovery
            # limitation (frequency/occupancy selection can't surface strongly-coupled high-rank dets).
            if hci_boost > 0:
                try:
                    core_a = _spin_halves_as_ints(this_carryover, norb)[1] if this_carryover.size else np.empty(0, dtype=np.longlong)
                    if elec_props.unrestricted:
                        cur_a = np.asarray(this_save_kwargs["alphadets"], dtype=np.longlong)
                        cur_b = np.asarray(this_save_kwargs["betadets"], dtype=np.longlong)
                        core_b = _spin_halves_as_ints(this_carryover, norb)[0] if this_carryover.size else np.empty(0, dtype=np.longlong)
                        # aug may exceed the base subspace by up to OVERSHOOT (re-solve cost ~ aug^2, so
                        # 1.3x base => ~1.7x solve cost -- bounded, unlike the old uncapped 1.7e9 blowup).
                        # A hard clamp to sqrt(d) disabled the booster entirely once cur filled to sqrt(d).
                        _overshoot = float(os.environ.get("HCI_BOOST_OVERSHOOT", "1.3"))
                        _ceil = int(_overshoot * max(int(sqd_dim ** 0.5), int(cur_a.size), int(cur_b.size)))
                        _mn = max(0, min(hci_boost_max, _ceil - int(cur_a.size)))
                        new_a = _hci_boost_strings(core_a, cur_a, norb, num_elec_a, _mn, hci_boost_ncore,
                                                   h1=elec_props.one_body_tensor, h2=elec_props.two_body_tensor)
                        new_b = _hci_boost_strings(core_b, cur_b, norb, num_elec_b, _mn, hci_boost_ncore,
                                                   h1=(elec_props.one_body_tensor_b if elec_props.one_body_tensor_b is not None else elec_props.one_body_tensor),
                                                   h2=(elec_props.two_body_tensor_bb if elec_props.two_body_tensor_bb is not None else elec_props.two_body_tensor))
                        if new_a.size or new_b.size:
                            aug_a = np.unique(np.concatenate([cur_a, new_a])) if new_a.size else cur_a
                            aug_b = np.unique(np.concatenate([cur_b, new_b])) if new_b.size else cur_b
                            r2 = asyncio.run(davidson_solver.run(
                                ci_strings=(aug_a, aug_b),
                                one_body_tensor=elec_props.one_body_tensor,
                                two_body_tensor=elec_props.two_body_tensor,
                                norb=norb, nelec=elec_props.num_electrons,
                                one_body_tensor_b=elec_props.one_body_tensor_b,
                                two_body_tensor_ab=elec_props.two_body_tensor_ab,
                                two_body_tensor_bb=elec_props.two_body_tensor_bb,
                            ))
                            if r2.energy < sbd_result.energy:
                                logger.info("[diag] recovery %d/%d batch %d HCI-boost: +%d/%d dets a/b, "
                                            "dE=%.6f", recovery_step + 1, n_recovery_steps, batch + 1,
                                            int(new_a.size), int(new_b.size), r2.energy - sbd_result.energy)
                                sbd_result = r2; this_carryover = _stack_spin_carryover(
                                    carryover_a=r2.carryover_bitstrings, carryover_b=r2.carryover_bitstrings_b, norb=norb)
                                this_net_dim = int(len(aug_a) * len(aug_b))
                                this_save_kwargs = dict(alphadets=aug_a, betadets=aug_b)
                    else:
                        cur = np.asarray(this_save_kwargs["alphadets"], dtype=np.longlong)
                        _overshoot = float(os.environ.get("HCI_BOOST_OVERSHOOT", "1.3"))
                        _ceil = int(_overshoot * max(int(sqd_dim ** 0.5), int(cur.size)))
                        _mn = max(0, min(hci_boost_max, _ceil - int(cur.size)))
                        new = _hci_boost_strings(core_a, cur, norb, num_elec_a, _mn, hci_boost_ncore,
                                                 h1=elec_props.one_body_tensor, h2=elec_props.two_body_tensor)
                        if new.size:
                            aug = np.unique(np.concatenate([cur, new]))
                            r2 = asyncio.run(davidson_solver.run(
                                ci_strings=(aug, aug), one_body_tensor=elec_props.one_body_tensor,
                                two_body_tensor=elec_props.two_body_tensor, norb=norb,
                                nelec=elec_props.num_electrons))
                            if r2.energy < sbd_result.energy:
                                logger.info("[diag] recovery %d/%d batch %d HCI-boost: +%d dets, dE=%.6f",
                                            recovery_step + 1, n_recovery_steps, batch + 1,
                                            int(new.size), r2.energy - sbd_result.energy)
                                sbd_result = r2; this_carryover = r2.carryover_bitstrings
                                this_net_dim = int(len(aug) ** 2); this_save_kwargs = dict(alphadets=aug)
                except Exception as _hci_e:  # booster must never break a run
                    logger.warning("[diag] recovery %d/%d batch %d HCI-boost skipped (%s)",
                                   recovery_step + 1, n_recovery_steps, batch + 1, _hci_e)

            this_energy = sbd_result.energy + elec_props.nuclear_repulsion_energy
            batch_energies.append(float(this_energy))
            # Accumulate occupancies (averaged over batches -> next recovery pass).
            occ_a_accum += np.asarray(sbd_result.orbital_occupancies[0], dtype=np.float64)
            occ_b_accum += np.asarray(sbd_result.orbital_occupancies[1], dtype=np.float64)
            logger.info(
                "[diag] recovery %d/%d batch %d/%d: energy = %.6f (net dim = %d)",
                recovery_step + 1, n_recovery_steps, batch + 1, n_batches,
                this_energy, this_net_dim,
            )
            # Keep the lowest-energy batch as this step's variational estimate.
            if batch_energy is None or this_energy < batch_energy:
                batch_energy = this_energy
                batch_carryover = this_carryover
                # Attach the CI subspace (alpha/beta determinant lists) to the SBDResult so a
                # self-consistent orbital optimization can re-diagonalize this fixed subspace in a
                # rotated basis in-process. betadets defaults to alphadets for RHF/closed-shell.
                batch_sbd_result = dataclasses.replace(
                    sbd_result,
                    alphadets=this_save_kwargs.get("alphadets"),
                    betadets=this_save_kwargs.get("betadets", this_save_kwargs.get("alphadets")),
                )
                batch_net_dim = this_net_dim
                batch_save_kwargs = this_save_kwargs

        # [diag] report BOTH the reported (min) energy and the across-batch spread. The min is the
        # variational estimate we keep; the spread shows how lucky the best draw was and the K-batch
        # variance (large std => more batches / larger sqd_dim would likely help).
        if batch_energies:
            _be = np.asarray(batch_energies, dtype=np.float64)
            logger.info(
                "[diag] recovery %d/%d batch energies: min=%.6f mean=%.6f max=%.6f std=%.6f "
                "spread=%.1f mHa (n=%d)",
                recovery_step + 1, n_recovery_steps,
                float(_be.min()), float(_be.mean()), float(_be.max()), float(_be.std()),
                float((_be.max() - _be.min()) * 1000.0), _be.size,
            )

        energy = batch_energy
        step_carryover = batch_carryover
        step_sbd_result = batch_sbd_result  # best-batch SBDResult (RDMs) of this recovery step
        net_dim = batch_net_dim
        save_kwargs = batch_save_kwargs
        # Mean occupancy across batches -> the occupancies that steer the NEXT recovery pass.
        step_occ_a = occ_a_accum / n_batches
        step_occ_b = occ_b_accum / n_batches

        # [diag] per-orbital spin density (n_alpha - n_beta) of the diagonalized state. Large
        # localized values indicate the spin polarization UHF is meant to capture; the sum equals
        # 2*Sz = (Na - Nb). This is the cheap, RDM-free spin check (full <S^2> needs the 2-RDM).
        spin_density = step_occ_a - step_occ_b
        logger.info(
            "[diag] recovery %d/%d spin density (n_a-n_b): sum=%.3f (=2Sz=%d) per-orb=%s",
            recovery_step + 1,
            n_recovery_steps,
            float(spin_density.sum()),
            num_elec_a - num_elec_b,
            np.array2string(spin_density, precision=3, max_line_width=200),
        )

        # [diag] <S^2> of the best batch's state from its RDMs (only when the solver wrote them,
        # do_rdm != 0). UHF orbitals: alpha/beta overlap from elec_props.ab_overlap (identity if
        # unset). Parsed by the analysis tooling; a failure here must never stop the run.
        if elec_props.unrestricted and step_sbd_result is not None and step_sbd_result.rdm2_ab is not None:
            try:
                from qcsc_workflow_utility.orbital_opt import spin_square_from_rdms

                _s2 = spin_square_from_rdms(
                    step_sbd_result.rdm1, step_sbd_result.rdm1_b,
                    step_sbd_result.rdm2, step_sbd_result.rdm2_ab, step_sbd_result.rdm2_bb,
                    ab_overlap=elec_props.ab_overlap,
                )
                logger.info(
                    "[diag] recovery %d/%d <S^2> = %.6f (S = %.4f; ab_overlap=%s)",
                    recovery_step + 1, n_recovery_steps, _s2,
                    float(np.sqrt(max(_s2, 0.0) + 0.25) - 0.5),
                    "identity" if elec_props.ab_overlap is None else "file/rotated",
                )
            except Exception as _s2_exc:
                logger.warning("[diag] recovery %d/%d <S^2> skipped (%s)",
                               recovery_step + 1, n_recovery_steps, _s2_exc)
        if step_sbd_result is not None and step_sbd_result.spin_square is not None:
            logger.info("[diag] recovery %d/%d <S^2> = %.6f (general determinant basis)",
                        recovery_step + 1, n_recovery_steps, step_sbd_result.spin_square)

        logger.info(
            "Recovery step %d/%d: best energy = %.6f over %d batch(es) (net subspace dim = %d)",
            recovery_step + 1,
            n_recovery_steps,
            energy,
            n_batches,
            net_dim,
        )

        # SQD_SAVE_BITSTRINGS=0 leaves the raw and recovered bitstrings out of this per-step file:
        # with a pool of millions of shots, compressing them takes minutes per recovery step.
        _bits = ({} if os.environ.get("SQD_SAVE_BITSTRINGS", "1") == "0"
                 else dict(raw_bitstrings=raw_bitstrings, recovered_bitstrings=bitstrings))
        report_s3 = save_ndarray(
            file_prefix="sqd_data",
            ucj_parameter=ucj_parameter,
            **_bits,
            avg_occupancy=step_occ_a,
            avg_occupancy_b=step_occ_b,
            carryover=step_carryover,
            **save_kwargs,
        )

        # Keep the best (lowest-energy) pass.
        if best_energy is None or energy < best_energy:
            best_energy = energy
            best_carryover = step_carryover
            best_sbd_result = step_sbd_result  # carry best SBDResult (RDMs) for orbital optimization
            best_report_s3 = report_s3
            best_num_post = len(bitstrings_post)
            best_net_dim = net_dim

        # Record this pass's trajectory point. net_dim / sqd_dim is the "useful determinant
        # fraction": how much of the requested subspace actually survived recovery + post-selection
        # into the diagonalized CI matrix (a subspace-quality proxy, see qcsc-bigdim memory). All
        # quantities are already computed above; this is a cheap dict append.
        _be = np.asarray(batch_energies, dtype=np.float64) if batch_energies else np.empty(0)

        # Carryover-acquisition metric |chi_co,g \ chi_co,g-1|: how many carryover determinants at
        # this step are NEW vs the previous step's carryover set. Each carryover row is a boolean
        # occupation vector; hash by its raw bytes to build sets. carryover_total = |chi_co,g|.
        if step_carryover is not None and len(step_carryover):
            cur_keys = {np.asarray(row, dtype=bool).tobytes() for row in step_carryover}
        else:
            cur_keys = set()
        carryover_total = len(cur_keys)
        if prev_carryover_keys is None:
            carryover_acquisition = carryover_total  # step 0: all carryover is "new"
        else:
            carryover_acquisition = len(cur_keys - prev_carryover_keys)
        prev_carryover_keys = cur_keys

        # Compute excitation counts (S/D/T/Q/higher) from the best batch's determinant lists.
        # For UHF: compute separately for alpha and beta. For RHF: alpha only (beta=alpha).
        exc_a = _compute_excitation_counts(save_kwargs.get("alphadets", np.array([])), num_elec_a)
        if "betadets" in save_kwargs and save_kwargs["betadets"] is not None:
            exc_b = _compute_excitation_counts(save_kwargs["betadets"], num_elec_b)
        else:
            exc_b = exc_a  # RHF: beta = alpha

        recovery_trace.append(
            {
                "step": int(recovery_step),
                "energy": float(energy),
                "net_dim": int(net_dim),
                "n_post": int(len(bitstrings_post)),
                "sum_2Sz": float(spin_density.sum()),
                "useful_frac": float(net_dim / sqd_dim) if sqd_dim else 0.0,
                "batch_min": float(_be.min()) if _be.size else float(energy),
                "batch_mean": float(_be.mean()) if _be.size else float(energy),
                "batch_std": float(_be.std()) if _be.size else 0.0,
                "carryover_total": int(carryover_total),
                "carryover_acquisition": int(carryover_acquisition),
                "occ_a": step_occ_a.tolist(),
                "occ_b": step_occ_b.tolist(),
                # Excitation counts per spin (HF/S/D/T/Q/>=5) for per-step plotting.
                "exc_a": exc_a,
                "exc_b": exc_b,
            }
        )
        logger.info(
            "[diag] recovery %d/%d carryover: total=%d acquisition(new vs prev)=%d",
            recovery_step + 1, n_recovery_steps, carryover_total, carryover_acquisition,
        )

        # Feed the batch-averaged occupancies into the next recovery pass (self-consistency).
        avg_occ = (step_occ_a, step_occ_b)

        # Persist checkpoint AFTER updating avg_occ so a resume re-enters at the NEXT step with the
        # occupancies this step produced. Atomic (tmp + replace) so a kill mid-write can't corrupt
        # it. best_energy/best_carryover are the running best across all steps so far.
        if _ckpt_path is not None:
            try:
                _co_save = (best_carryover if best_carryover is not None
                            else np.empty((0, 0), dtype=bool))
                # NB: np.savez appends ".npz" to a *string* path -> writing to a file HANDLE
                # instead keeps the exact tmp name so os.replace() finds it (atomic rename).
                _tmp = _ckpt_path + ".tmp"
                with open(_tmp, "wb") as _fh:
                    np.savez(
                        _fh,
                        occ_a=np.asarray(step_occ_a, dtype=np.float64),
                        occ_b=np.asarray(step_occ_b, dtype=np.float64),
                        next_step=np.int64(recovery_step + 1),
                        best_energy=np.float64(best_energy if best_energy is not None else 0.0),
                        carryover=np.asarray(_co_save, dtype=bool),
                        next_gdb_carry=np.array(
                            (step_sbd_result.gdb_carry_path or "") if _gdb_cfg is not None
                            and step_sbd_result is not None else ""),
                    )
                os.replace(_tmp, _ckpt_path)
                logger.info("[ckpt] wrote %s (next_step=%d, best=%.6f)",
                            _ckpt_path, recovery_step + 1, float(best_energy or 0.0))
            except Exception as _sexc:  # checkpointing must never break the calculation
                logger.info("[ckpt] save skipped (%s: %s)", type(_sexc).__name__, str(_sexc)[:160])
        # Feed the best batch's carryover determinants forward too. Without this the loop re-uses
        # the ORIGINAL `carryover` argument every step (empty on a fresh walker), so with
        # carryover_type>0 the high-weight determinants found in step N are discarded at step N+1
        # and multi-step self-consistency loses the carryover half of its signal. The UHF split at
        # the top of the loop (carryover[:, :norb] / [:, norb:]) and the RHF pass-through both accept
        # this stacked/flat shape, matching what _stack_spin_carryover / the RHF branch produced.
        if step_carryover is not None:
            carryover = step_carryover
        if _gdb_cfg is not None and step_sbd_result is not None:
            gdb_carry = step_sbd_result.gdb_carry_path
            _keep = {gdb_carry, getattr(best_sbd_result, "gdb_carry_path", None)}
            for _f in [f for f in _gdb_files if f not in _keep]:
                for _g in (_f, viz_hooks.dets_sibling(_f)):
                    try:
                        os.remove(_g)
                    except FileNotFoundError:
                        pass
                _gdb_files.remove(_f)

        # Persist checkpoint AFTER updating avg_occ so a resume re-enters at the NEXT step with the
        # occupancies this step produced. Atomic (tmp + replace) so a kill mid-write can't corrupt
        # it. best_energy/best_carryover are the running best across all steps so far.
        if _ckpt_path is not None:
            try:
                _co_save = (best_carryover if best_carryover is not None
                            else np.empty((0, 0), dtype=bool))
                # NB: np.savez appends ".npz" to a *string* path -> writing to a file HANDLE
                # instead keeps the exact tmp name so os.replace() finds it (atomic rename).
                _tmp = _ckpt_path + ".tmp"
                with open(_tmp, "wb") as _fh:
                    np.savez(
                        _fh,
                        occ_a=np.asarray(step_occ_a, dtype=np.float64),
                        occ_b=np.asarray(step_occ_b, dtype=np.float64),
                        next_step=np.int64(recovery_step + 1),
                        best_energy=np.float64(best_energy if best_energy is not None else 0.0),
                        carryover=np.asarray(_co_save, dtype=bool),
                        next_gdb_carry=np.array(
                            (step_sbd_result.gdb_carry_path or "") if _gdb_cfg is not None
                            and step_sbd_result is not None else ""),
                    )
                os.replace(_tmp, _ckpt_path)
                logger.info("[ckpt] wrote %s (next_step=%d, best=%.6f)",
                            _ckpt_path, recovery_step + 1, float(best_energy or 0.0))
            except Exception as _sexc:  # checkpointing must never break the calculation
                logger.info("[ckpt] checkpoint save failed (non-fatal): %s", _sexc)

    logger.debug("Completed configuration recovery loop.")
    if _gdb_cfg is not None:
        # only the best step's carried determinants leave this walker
        _best_file = getattr(best_sbd_result, "gdb_carry_path", None)
        for _f in [f for f in _gdb_files if f != _best_file]:
            for _g in (_f, viz_hooks.dets_sibling(_f)):
                try:
                    os.remove(_g)
                except FileNotFoundError:
                    pass

    # Comprehensive end-of-walker summary: distinct-string counts, sqd_dim mapping, per-spin
    # probability frequencies, a top-20 table, and a saved top-20 plot. Best-effort; never fails.
    try:
        _comprehensive_summary(
            logger,
            raw_bitstrings=raw_bitstrings,
            raw_probs=raw_probs,
            norb=norb,
            num_elec_a=num_elec_a,
            num_elec_b=num_elec_b,
            sqd_dim=sqd_dim,
            n_batches=n_batches,
            n_recovery_steps=n_recovery_steps,
            best_energy=float(best_energy),
            best_net_dim=best_net_dim,
            work_dir=getattr(davidson_solver, "root_dir", None),
            walker_tag=f" #{trial_index:02d}-{walker_index}",
        )
    except Exception as exc:  # diagnostics must never break the actual calculation
        logger.info("[summary] skipped (%s: %s)", type(exc).__name__, str(exc)[:160])
    telemetry.update(
        num_post_determinants=best_num_post,
        net_subspace_dim=best_net_dim,
        energy=float(best_energy),
        n_recovery_steps=n_recovery_steps,
        n_batches=n_batches,
        seed_cisd=seed_cisd,
        recomb_boost=recomb_boost,
        sqd_data=str(best_report_s3),
        recovery_trace=recovery_trace,
        last_updated=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    )

    return ((best_energy, best_carryover, best_sbd_result), telemetry)


def _gdb_solve(cfg, davidson_solver, carry_path, files, *, bitstrings_post, probs_post, carryover,
               sqd_dim, norb, num_elec, elec_props, rng, seed_cisd, seed_budget_frac, recomb_boost,
               recomb_max_parents, trial_index, walker_index, recovery_step, n_recovery_steps,
               batch, logger):
    """One solve in the general determinant basis (SBD_BASIS=gdb; sbd/gdb_basis.py).

    Builds the determinant list from the carried determinants (``carry_path``, None for the first
    solve) and this step's recovered shots, diagonalizes it, writes the carried determinants for the
    next solve (recorded in ``files``) and removes the solver's determinant / vector files.
    ``num_elec`` = (N_alpha, N_beta); unrestricted integrals (elec_props.unrestricted) go to the
    solver as their alpha / beta blocks. Returns (SBDResult with gdb_carry_path, carryover rows =
    strings by weight (both spins side by side for unrestricted integrals), dimension)."""
    import math

    t0 = perf_counter()
    num_a, num_b = num_elec
    closure = gdb_basis.resolve_closure(cfg, num_a, num_b)
    unrestricted = bool(elec_props.unrestricted)
    carry = gdb_basis.load_carry(carry_path) if carry_path else None
    h1 = np.asarray(elec_props.one_body_tensor)
    eri = np.asarray(elec_props.two_body_tensor)
    if unrestricted:
        ints = (h1, np.asarray(elec_props.one_body_tensor_b), eri,
                np.asarray(elec_props.two_body_tensor_ab),
                np.asarray(elec_props.two_body_tensor_bb))
        carry_rows_b = carryover[:, :norb]
        carry_rows_a = carryover[:, norb:] if carryover.shape[1] >= 2 * norb else carry_rows_b
    else:
        ints = gdb_basis.fock_integrals(h1, eri)
    step = recovery_step + 1
    sub_kw = dict(seed_cisd=seed_cisd, seed_budget_frac=seed_budget_frac,
                  recomb_boost=recomb_boost, recomb_max_parents=recomb_max_parents)
    spin_strings = None
    # VIZ_FIXED_DETS (sbd/viz_hooks.py): diagonalize exactly the determinants of a file
    fixed = viz_hooks.fixed_dets(norb, num_elec)
    if fixed is not None:
        da, db, fixed_c, fixed_path = fixed
        codes = np.zeros(da.size, np.int8)
        string_info = None
        detail = f"VIZ_FIXED_DETS {fixed_path}, the basis is not built"
    elif cfg.cr == "trim" and carry is None and closure == "none":
        # first solve: the product of the alpha and beta string lists the TPB path draws
        ci_a, ci_b = subsample_open_shell(
            bitstring_matrix=bitstrings_post, probabilities=probs_post,
            carryover_a=carry_rows_a if unrestricted else carryover,
            carryover_b=carry_rows_b if unrestricted else carryover, subspace_dim=sqd_dim,
            norb=norb, num_elec_a=num_a, num_elec_b=num_b, rng=rng, **sub_kw,
        )
        ci_a, ci_b = np.asarray(ci_a, dtype=np.int64), np.asarray(ci_b, dtype=np.int64)
        da, db = np.repeat(ci_a, ci_b.size), np.tile(ci_b, ci_a.size)
        codes = np.full(da.size, 2, np.int8)
        string_info = None
        detail = f"product of {ci_a.size} x {ci_b.size} strings"
    elif cfg.cr == "trim" and carry is None:
        # first solve: the product of the string list the TPB path draws
        ci = subsample_close_shell(
            bitstring_matrix=bitstrings_post, probabilities=probs_post,
            carryover=np.concatenate([carry_rows_b, carry_rows_a]) if unrestricted else carryover,
            subspace_dim=sqd_dim, norb=norb, num_elec_a=num_a, rng=rng, **sub_kw,
        )
        ci = np.asarray(ci, dtype=np.int64)
        da, db = np.repeat(ci, ci.size), np.tile(ci, ci.size)
        codes = np.full(da.size, 2, np.int8)
        string_info = None
        detail = f"product of {ci.size} strings"
    elif cfg.cr == "trim":
        n_new = cfg.new_strings if cfg.new_strings >= 0 else math.isqrt(int(sqd_dim))
        fock = None
        if cfg.fock == "det":
            fock = (ints, norb, int(cfg.fmax * (int(sqd_dim) - carry.a.size)))
        if closure == "none":
            # per spin: recovered strings, their weight scale and the new CR strings
            rec = gdb_basis.recovered_spin_strings(bitstrings_post, probs_post, norb)
            lam, new = [], []
            for (u_rec, p_rec), (ref, w), kept, n_el in zip(
                    rec, carry.spin_strings(), (carry.a, carry.b), num_elec):
                lam.append(gdb_basis.weight_scale(u_rec, p_rec, ref, w))
                new.append(gdb_basis.new_cr_strings(
                    u_rec, p_rec, n_el, np.union1d(ref, gdb_basis.par.unique(kept)), n_new, rng)[0])
            da, db, codes, info = gdb_basis.trim_basis(carry, int(sqd_dim), num_elec, new, lam,
                                                       floor=rec, fock=fock, smax=cfg.smax,
                                                       closure=closure)
            spin_strings = info["spin_strings"]
            string_info = None
            lam_text = f"lambda {lam[0]:.3e} / {lam[1]:.3e}"
            n_str = "{} + {}".format(*info["n_strings_ab"])
            cr_of = f"{n_new} per spin"
        else:
            kept_strings = gdb_basis.par.unique(carry.a, carry.b)
            u_rec, p_rec = gdb_basis.recovered_strings(bitstrings_post, probs_post, norb)
            lam = gdb_basis.weight_scale(u_rec, p_rec, carry.strings, carry.weights)
            new, _ = gdb_basis.new_cr_strings(u_rec, p_rec, num_a,
                                              np.union1d(carry.strings, kept_strings), n_new, rng)
            da, db, codes, info = gdb_basis.trim_basis(carry, int(sqd_dim), num_elec, new, lam,
                                                       floor=(u_rec, p_rec), fock=fock,
                                                       smax=cfg.smax, closure=closure)
            string_info = info["strings"]
            lam_text = f"lambda {lam:.3e}"
            n_str = str(info["n_strings"])
            cr_of = str(n_new)
        fi = info["fock_info"] or {}
        detail = (f"kept {info['kept']} (dropped {info['kept_dropped']}), fock {info['fock']} "
                  f"(parents {fi.get('n_parents', 0)}, candidates {fi.get('n_candidates', 0)}, "
                  f"absent {fi.get('n_absent', 0)}, within strings {fi.get('n_allowed', 0)}, "
                  f"amplitude {fi.get('smin', 0.0):.3e}..{fi.get('smax', 0.0):.3e}), pairs {info['pairs']}; "
                  f"strings {n_str} of max {cfg.smax or 'none'} (kept-det strings "
                  f"{info['n_kept_strings']}, old {info['n_old']}, fock {info['n_fock_strings']}, "
                  f"CR {info['n_cr']} of {cr_of}; "
                  f"weighted {info['n_weighted']}, {lam_text})")
    else:
        fock = (ints, cfg.fmax) if cfg.fock == "det" else None
        da, db, codes, info = gdb_basis.pair_basis(bitstrings_post, norb, num_elec, carry,
                                                   dmax=cfg.dmax, fock=fock, rng=rng,
                                                   closure=closure)
        string_info = None
        fi = info["fock_info"] or {}
        detail = (f"sample {info['sample']}, carried {info['carried']}, fock {info['fock']} "
                  f"(parents {fi.get('n_parents', 0)}, absent {fi.get('n_absent', 0)}), "
                  f"dropped {info['dropped']}")
    t_basis = perf_counter() - t0
    if closure == "none":
        ci_strings = (gdb_basis.par.unique(da), gdb_basis.par.unique(db))
        n_strings = f"{ci_strings[0].size} + {ci_strings[1].size}"
    else:
        strings = gdb_basis.par.unique(da, db)
        ci_strings = (strings, strings)
        n_strings = str(strings.size)
    if closure == "none":
        detail += "; no exchange closure"
    logger.info("[gdb] trial %d step %d batch %d: %s basis, %d determinants, %s strings "
                "(%s; %.1f s)", trial_index, step, batch + 1, cfg.cr, da.size, n_strings, detail,
                t_basis)

    blocks = {}
    if unrestricted:
        blocks = dict(one_body_tensor_b=elec_props.one_body_tensor_b,
                      two_body_tensor_ab=elec_props.two_body_tensor_ab,
                      two_body_tensor_bb=elec_props.two_body_tensor_bb)
    # GDB_INIT_FROM_CARRY=1: start Davidson from the heaviest carried determinant (in the basis)
    # instead of the index-aufbau HF one. After large orbital rotations the HF determinant can be
    # nearly decoupled from the basis; its residual is then below the tolerance and the solve
    # stops at iteration 0 with the HF energy. The argument is added for this call only.
    # Without a carry (the first solve of a run), the determinant that best matches the occupancy
    # seed of the run: HF for the HF seed, the dominant configuration when a run is continued from
    # the orbitals and 1-RDMs of another (VIZ_INIT_OCC).
    saved_args = None
    if os.environ.get("GDB_INIT_FROM_CARRY", "0") == "1" and hasattr(davidson_solver, "user_args"):
        if fixed is not None:
            k = int(np.argmax(np.abs(fixed_c)))
            pick = (int(da[k]), int(db[k]), float(fixed_c[k] ** 2))
            how = "the heaviest determinant of VIZ_FIXED_DETS (|c|^2"
        elif carry is not None:
            pick, how = gdb_basis.heaviest_present(carry, da, db), "the heaviest carried determinant (|c|^2"
        else:
            occ = elec_props.initial_occupancy
            pick, how = gdb_basis.best_occupancy_determinant(da, db, occ[0], occ[1]), "the determinant best matching the occupancies (score"
        if pick is not None:
            saved_args = list(davidson_solver.user_args or [])
            davidson_solver.user_args = saved_args + [
                "--initial_determinant_bitstring", gdb_basis.determinant_bitstring(pick[0], pick[1], norb)]
            logger.info("[gdb] trial %d step %d batch %d: Davidson starts from %s = %.4f)",
                        trial_index, step, batch + 1, how, pick[2])
        else:
            logger.info("[gdb] trial %d step %d batch %d: no carried determinant in the basis; "
                        "Davidson starts from HF", trial_index, step, batch + 1)
    try:
        sbd_result = asyncio.run(
            davidson_solver.run(
                ci_strings=ci_strings,
                one_body_tensor=elec_props.one_body_tensor,
                two_body_tensor=elec_props.two_body_tensor,
                norb=norb,
                nelec=elec_props.num_electrons,
                dets=(da, db),
                **blocks,
            )
        )
    finally:
        if saved_args is not None:
            davidson_solver.user_args = saved_args
    del ci_strings
    origin = dict(a=da, b=db, codes=codes, strings=string_info, spin_strings=spin_strings)
    del da, db
    t1 = perf_counter()
    root = cfg.state_dir or os.path.join(str(davidson_solver.root_dir), "gdb_carry")
    os.makedirs(root, exist_ok=True)
    out = os.path.join(root, f"gdb_carry_t{trial_index:03d}_w{walker_index}_r{step:03d}_b{batch}.npz")
    wf_paths = list(sbd_result.gdb_wf_paths or [sbd_result.gdb_wf_path])
    cinfo = gdb_basis.make_carry(wf_paths, norb, cfg.rho, out, closure=closure, origin=origin)
    del origin
    files.append(out)
    if viz_hooks.dump_dets_enabled():
        # VIZ_DUMP_DETS: the solved determinants and coefficients, next to the carried ones; the
        # recorder moves the file of the recorded solve to VIZ_DUMP_DIR, the others are removed
        # with their carried-determinant file
        wa, wb, wc = gdb_basis.read_wf(wf_paths, norb)
        viz_hooks.write_dets_file(viz_hooks.dets_sibling(out), wa, wb, wc,
                                  energy_elec=float(sbd_result.energy), norb=norb,
                                  nelec=num_elec)
        del wa, wb, wc
    job_dir = os.path.dirname(wf_paths[0])
    for path in [os.path.join(job_dir, "dets.bin"), *wf_paths]:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    n_sol = (f"{cinfo['n_strings_a']} + {cinfo['n_strings_b']}" if closure == "none"
             else str(cinfo["n_strings"]))
    logger.info("[gdb] trial %d step %d batch %d: solved %d determinants (%d with c != 0), carried %d "
                "(weight %.6f), %s strings in the solution, <S^2> %s (%.1f s)",
                trial_index, step, batch + 1, cinfo["dim"], cinfo["nonzero"], cinfo["kept"],
                cinfo["kept_weight"], n_sol,
                "n/a" if sbd_result.spin_square is None else f"{sbd_result.spin_square:.6f}",
                perf_counter() - t1)
    ow = cinfo.get("origin") or {}
    logger.info("[gdb-origin] trial %d step %d batch %d: weight by determinant origin %s",
                trial_index, step, batch + 1,
                ", ".join(f"{k} {v:.6f}" for k, v in ow.get("det", {}).items()))
    if ow.get("string"):
        logger.info("[gdb-origin] trial %d step %d batch %d: strings by origin (n, predicted -> actual "
                    "weight, spearman) %s", trial_index, step, batch + 1,
                    "; ".join(f"{k} {n} {pr:.4e} -> {ac:.4e} rho {rho:.3f}"
                              for k, (n, pr, ac, rho) in ow["string"].items()))
    n_rows = math.isqrt(int(sqd_dim))
    if unrestricted:
        top_a = cinfo.get("top_strings_a", cinfo["top_strings"])
        top_b = cinfo.get("top_strings_b", cinfo["top_strings"])
        rows = _stack_spin_carryover(carryover_a=gdb_basis.bool_rows(top_a[:n_rows], norb),
                                     carryover_b=gdb_basis.bool_rows(top_b[:n_rows], norb),
                                     norb=norb)
    else:
        rows = gdb_basis.bool_rows(cinfo["top_strings"][:n_rows], norb)
    sbd_result = dataclasses.replace(sbd_result, gdb_carry_path=out, gdb_wf_path=None,
                                     gdb_wf_paths=None)
    return sbd_result, rows, int(cinfo["dim"])


def _stack_spin_carryover(
    carryover_a: NpStrict2DArrayBool,
    carryover_b: NpStrict2DArrayBool | None,
    norb: int,
) -> NpStrict2DArrayBool:
    """Combine per-spin carryover into one (beta-left, alpha-right) 2*norb-wide bool array.

    Alpha and beta carryover sets can differ in length; the shorter one is zero-padded so the two
    halves line up row-wise. This mirrors the sampled-bitstring layout consumed on the next pass.
    """
    if carryover_b is None:
        carryover_b = np.empty((0, norb), dtype=bool)
    n = max(carryover_a.shape[0], carryover_b.shape[0])
    out = np.zeros((n, 2 * norb), dtype=bool)
    out[: carryover_b.shape[0], :norb] = carryover_b
    out[: carryover_a.shape[0], norb:] = carryover_a
    return out


@task
def postselect_bitstrings(
    bitstring_matrix: NpStrict2DArrayBool,
    probabilities: NpStrict1DArrayF64,
    *,
    hamming_right: int,
    hamming_left: int,
) -> tuple[NpStrict2DArrayBool, NpStrict1DArrayF64]:
    mask_postsel = post_select_by_hamming_weight(
        bitstring_matrix,
        hamming_right=hamming_right,
        hamming_left=hamming_left,
    )
    bs_mat_postsel = bitstring_matrix[mask_postsel]
    probs_postsel = probabilities[mask_postsel]
    probs_postsel = np.abs(probs_postsel) / np.sum(np.abs(probs_postsel))

    return bs_mat_postsel, probs_postsel


def _safe_run_logger():
    """Prefect run logger when inside a task/flow context, else None (e.g. unit tests)."""
    try:
        return get_run_logger()
    except Exception:
        return None


_CISD_CACHE: dict[tuple[int, int, int], NpStrict1DArrayLL] = {}


def _sd_children(det: int, norb: int, num_elec: int) -> set[int]:
    """All singles+doubles CONNECTED to a single-spin determinant `det` (bit-space, popcount conserved).
    Applied to a det that is itself a double/triple this yields triples/quadruples/pentuples relative to
    HF -> importance-based high-rank generation (ASCI/HCI style) from a high-weight parent. Same bit
    convention as _cisd_strings (occupied = set bits)."""
    occ = [p for p in range(norb) if (det >> p) & 1]
    virt = [p for p in range(norb) if not ((det >> p) & 1)]
    out: set[int] = set()
    for i in occ:  # singles
        di = det & ~(1 << i)
        for a in virt:
            out.add(di | (1 << a))
    for xi in range(len(occ)):  # doubles
        i = occ[xi]; di = det & ~(1 << i)
        for xj in range(xi + 1, len(occ)):
            j = occ[xj]; dij = di & ~(1 << j)
            for xa in range(len(virt)):
                a = virt[xa]; da = dij | (1 << a)
                for xb in range(xa + 1, len(virt)):
                    out.add(da | (1 << virt[xb]))
    return out


def _excitation_amplitude(parent: int, child: int, h1, h2) -> float:
    """|H_{child,parent}| proxy for the ONE-SPIN excitation connecting parent->child (same popcount).
    Single (p->q):  |h1[p,q]|. Double (pq->rs): |g_psqt - g_ptqs| antisymmetrized 2e integral.
    The driving-integral magnitude (the |H_ai| in the SHCI/ASCI |H_ai . c_i| criterion), computed
    cheaply from the FCIDUMP tensors. Returns 0.0 if tensors unavailable or rank not 1/2."""
    removed = parent & ~child
    added = child & ~parent
    norb = h1.shape[0]
    r = [p for p in range(norb) if (removed >> p) & 1]
    a = [p for p in range(norb) if (added >> p) & 1]
    if len(r) == 1 and len(a) == 1:
        return abs(float(h1[r[0], a[0]]))
    if len(r) == 2 and len(a) == 2 and h2 is not None:
        p, q = r; s, t = a
        try:
            return abs(float(h2[p, s, q, t]) - float(h2[p, t, q, s]))
        except Exception:
            return 0.0
    return 0.0


def _hci_boost_strings(core_ints: np.ndarray, existing_ints: np.ndarray, norb: int,
                       num_elec: int, max_new: int, n_core: int,
                       h1=None, h2=None) -> NpStrict1DArrayLL:
    """HCI/ASCI importance booster (OPT-IN): from the top-weight 'core' determinants (rank-ordered
    carryover, |c|-proxy), generate single+double connected children and return up to `max_new` NEW
    determinant ints RANKED BY IMPORTANCE:
        score(a) = max over parent cores i of ( w_i * |H_{a,i}| )
    with w_i the parent rank weight (top core highest) and |H_{a,i}| the driving integral
    (_excitation_amplitude). Without h1/h2 the score degrades to parent-rank only (still core-importance,
    better than arbitrary integer-value truncation). Refs: SHCI (Holmes/Tubman/Umrigar 2016), ASCI
    (Tubman 2016), CIPSI (Huron/Malrieu 1973)."""
    if max_new <= 0 or core_ints.size == 0:
        return np.empty(0, dtype=np.longlong)
    existing = set(int(x) for x in existing_ints.tolist())
    core = [int(x) for x in np.atleast_1d(core_ints).tolist()[:max(1, n_core)]]
    core_set = set(core)
    ncore = len(core)
    best = {}
    for idx, dt in enumerate(core):
        w = (ncore - idx) / ncore
        for ch in _sd_children(dt, norb, num_elec):
            if ch in existing or ch in core_set:
                continue
            amp = _excitation_amplitude(dt, ch, h1, h2) if h1 is not None else 1.0
            s = w * amp
            if s > best.get(ch, -1.0):
                best[ch] = s
    if not best:
        return np.empty(0, dtype=np.longlong)
    ranked = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))
    new = [d for d, _ in ranked[:max_new]]
    new.sort()
    return np.array(new, dtype=np.longlong) if new else np.empty(0, dtype=np.longlong)


def _cisd_strings(norb: int, num_elec: int, level: int) -> NpStrict1DArrayLL:
    """Classically generate low-order excitation determinants of the Hartree-Fock reference.

    Returns the sorted-unique CI-string integers (EXCLUDING the HF string itself) for one spin
    channel, to be forced into the SQD subspace regardless of what the noisy quantum sampler
    produced. This implements the QSCI+SD / SCI-augmentation idea: augment the sampled configuration
    set with classically-generated single/double excitations so the low-excitation determinants that
    hardware noise drops or underweights are always present in the diagonalized subspace.

    Encoding matches the subsample routines, which build each CI string as
    ``sum_i occ[i] * 2**(norb-1-i)`` and set ``hartreefock = (1 << num_elec) - 1``. So the HF
    reference is exactly the integer with its lowest ``num_elec`` BITS set (bit positions
    ``0 .. num_elec-1``). We therefore work directly in BIT space: the "occupied" bit positions are
    ``0 .. num_elec-1`` and the "virtual" bit positions are ``num_elec .. norb-1``. Each excitation
    clears occupied bits and sets the same number of virtual bits, so the popcount stays exactly
    ``num_elec`` -> this spin's electron count is conserved, which (done per spin) preserves the
    (Na, Nb) sector and hence Sz exactly. (This bit-space view is equivalent to exciting electrons
    from occupied into virtual orbitals; it just avoids the orbital<->bit index flip.)

    Parameters
    ----------
    norb:
        Number of spatial orbitals for this spin channel.
    num_elec:
        Number of electrons in this spin channel (HF fills the lowest ``num_elec`` orbitals).
    level:
        Which excitations to generate. 0 -> none (empty array); 1 -> singles only;
        2 -> doubles only; 3 -> singles + doubles. Levels 1/2/3 mirror the ``seed_cisd`` flow
        parameter.

    Notes
    -----
    Counts (per spin): singles = ``num_elec * (norb - num_elec)``;
    doubles = ``C(num_elec, 2) * C(norb - num_elec, 2)``.
    Pure integer/bit operations (numpy + itertools) -> identical results on CPU and GPU hosts, no
    device code and no floating point. Results are cached per (norb, num_elec, level) because the
    set is constant across recovery steps and K-batches.

    References
    ----------
    Enhancing Accuracy of Quantum-Selected Configuration Interaction, J. Chem. Theory Comput.
    (PMC12423809); Molecular Quantum Computations on a Protein, arXiv:2512.17130; Auto-regressive
    Neural Quantum State Sampling for Selected Configuration Interaction, arXiv:2603.24728.
    """
    if level <= 0:
        return np.empty(0, dtype=np.longlong)
    key = (int(norb), int(num_elec), int(level))
    cached = _CISD_CACHE.get(key)
    if cached is not None:
        return cached

    hf = (1 << num_elec) - 1        # HF: lowest num_elec BITS set (bits 0 .. num_elec-1)
    occ = list(range(num_elec))     # occupied bit positions in HF
    virt = list(range(num_elec, norb))  # virtual (empty) bit positions in HF
    out: list[int] = []

    if level in (1, 3):  # singles: clear one occupied bit, set one virtual bit
        for i in occ:
            base = hf & ~(1 << i)
            for a in virt:
                out.append(base | (1 << a))
    if level in (2, 3):  # doubles: clear two occupied bits, set two virtual bits
        for i, j in itertools.combinations(occ, 2):
            base = hf & ~(1 << i) & ~(1 << j)
            for a, b in itertools.combinations(virt, 2):
                out.append(base | (1 << a) | (1 << b))

    arr = np.array(sorted(set(out)), dtype=np.longlong) if out else np.empty(0, dtype=np.longlong)
    arr = arr[arr != hf]  # HF is forced at index 0 by the caller; never duplicate it
    _CISD_CACHE[key] = arr
    return arr


def _recombine_same_spin_candidates(
    ci_strs_unique: NpStrict1DArrayLL,
    ci_probs_unique: NpStrict1DArrayF64,
    hartreefock: int,
    existing: set[int],
    max_parent_rank: int = 2,
    max_parents: int = 250,
    max_new: int = 20000,
) -> NpStrict1DArrayLL:
    """Same-spin recombination candidate booster (opt-in, see ``recomb_boost``).

    Synthesizes new rank-3/4 (T/Q) determinant candidates for one spin channel by unioning the
    excitation-delta bitmasks (relative to HF) of pairs of already-sampled, DISJOINT rank<=2 (S/D)
    determinants -- i.e. two independently-observed excitations that don't touch the same orbitals
    combine into one higher-rank candidate. Zero Hamiltonian-matrix-element evaluation and zero new
    quantum sampling: candidates are ranked purely by the product of the parents' already-measured
    sampled frequency (``ci_probs_unique``), a quantum-native importance proxy. ``max_parents``
    keeps only the most frequent rank<=2 determinants before the O(n^2) pair loop, bounding cost.

    Validated locally (real Fe4S4 raw pool + real checkpoint occupancy, controlled same-dimension
    A/B test) to beat plain frequency-weighted sampling for the marginal determinant budget; see
    docs/2026-08-04/README.md.
    """
    order = np.argsort(-ci_probs_unique)
    parents: list[tuple[int, float, int]] = []
    for idx in order:
        d = int(ci_strs_unique[idx])
        if d == hartreefock:
            continue
        delta = d ^ hartreefock
        rank = bin(delta).count("1") // 2
        if 1 <= rank <= max_parent_rank:
            parents.append((d, float(ci_probs_unique[idx]), delta))
        if len(parents) >= max_parents:
            break

    scored: dict[int, float] = {}
    n = len(parents)
    for i in range(n):
        di, wi, deltai = parents[i]
        for j in range(i + 1, n):
            dj, wj, deltaj = parents[j]
            if deltai & deltaj:  # overlapping orbitals -> skip, keep it disjoint-only
                continue
            cand = hartreefock ^ deltai ^ deltaj
            if cand == di or cand == dj or cand in existing:
                continue
            score = wi * wj
            prev = scored.get(cand)
            if prev is None or score > prev:
                scored[cand] = score

    if not scored:
        return np.empty(0, dtype=np.longlong)
    ranked = sorted(scored.items(), key=lambda kv: -kv[1])[:max_new]
    return np.array([d for d, _ in ranked], dtype=np.longlong)


def _augment_seed_with_recombination(
    seed_strings: NpStrict1DArrayLL,
    ci_strs_unique: NpStrict1DArrayLL,
    ci_probs_unique: NpStrict1DArrayF64,
    ci_strs_carryover: NpStrict1DArrayLL,
    hartreefock: int,
    recomb_max_parents: int,
) -> NpStrict1DArrayLL:
    """Append same-spin recombination candidates onto ``seed_strings`` (never raises)."""
    try:
        existing = set(ci_strs_carryover.tolist())
        if seed_strings.size:
            existing.update(seed_strings.tolist())
        existing.add(hartreefock)
        recomb_strings = _recombine_same_spin_candidates(
            ci_strs_unique, ci_probs_unique, hartreefock, existing,
            max_parents=recomb_max_parents,
        )
        if recomb_strings.size:
            return (
                np.concatenate([seed_strings, recomb_strings]) if seed_strings.size else recomb_strings
            )
    except Exception:
        logger = _safe_run_logger()
        if logger is not None:
            logger.warning("[diag] recomb_boost failed; continuing without it", exc_info=True)
    return seed_strings


def _merge_with_seed(
    hartreefock: int,
    ci_strs_carryover: NpStrict1DArrayLL,
    seed_strings: NpStrict1DArrayLL,
    subspace_dim: int,
    norb: int,
    num_elec: int,
    seed_cisd: int,
    new_strings_fn,
    logger=None,
    seed_budget_frac: float = 1.0,
) -> NpStrict1DArrayLL:
    """Assemble the final per-spin CI list ``[HF, carryover, seed, sampled]`` with seed capping.

    The forced determinants (HF + carryover + CISD seed) take priority within the subspace budget
    ``floor(sqrt(subspace_dim))``. If the CISD seed does not fit, it is capped so the run always
    proceeds at the requested ``subspace_dim``. ``new_strings_fn(budget)`` returns up to ``budget``
    sampled determinants (dedup vs HF/carryover/seed handled there); because the seed is excluded
    there, those sampled dets are exactly the ones NOT in the CISD manifold -- i.e. the
    higher-excitation configs the device sampled.

    ``seed_budget_frac`` (0 < f <= 1) caps the CISD seed to at most ``f * total_budget`` slots,
    reserving the rest of the subspace for sampled higher-excitation determinants. f=1.0 (default)
    forces as much seed as fits (original behavior); f<1.0 enables "partial-CISD + heavy mixing":
    e.g. f=0.5 fills half the budget with CISD S+D and the other half with the sample's best
    higher-excitation dets, which is what can beat the pure-CISD (S+D-only) energy ceiling.
    """
    seed_strings = np.asarray(seed_strings, dtype=np.longlong)
    # Dedup seed against carryover and HF so slots are not double-counted.
    if seed_strings.size:
        drop = np.isin(seed_strings, ci_strs_carryover) | (seed_strings == hartreefock)
        seed_strings = seed_strings[~drop]

    total_budget = int(np.sqrt(subspace_dim)) - len(ci_strs_carryover) - 1  # slots after HF+carryover
    total_budget = max(total_budget, 0)

    # Cap the seed to a fraction of the budget so sampled higher-excitation dets get the rest.
    frac = min(max(seed_budget_frac, 0.0), 1.0)
    seed_cap = int(total_budget * frac) if frac < 1.0 else total_budget
    n_seed_forced = min(len(seed_strings), seed_cap)
    seed_kept = seed_strings[:n_seed_forced]
    remaining = total_budget - n_seed_forced
    new_strings = new_strings_fn(remaining) if remaining > 0 else np.empty(0, dtype=np.longlong)

    if logger is not None and seed_cisd:
        logger.info(
            "[diag] seed CISD level=%d frac=%.2f: forced %d/%d seed dets/spin "
            "(budget=%d, sampled_higher=%d)",
            seed_cisd, frac, n_seed_forced, len(seed_strings), total_budget, len(new_strings),
        )
    return np.concatenate(
        ([hartreefock], ci_strs_carryover, seed_kept, new_strings), dtype=np.longlong
    )


@task
def subsample_close_shell(
    bitstring_matrix: NpStrict2DArrayBool,
    probabilities: NpStrict1DArrayF64,
    carryover: NpStrict2DArrayBool,
    subspace_dim: int,
    norb: int,
    num_elec_a: int,
    rng: np.random.Generator | None = None,
    seed_cisd: int = 0,
    seed_budget_frac: float = 1.0,
    recomb_boost: bool = False,
    recomb_max_parents: int = 250,
) -> NpStrict1DArrayLL:
    # Use an explicit per-walker Generator when provided so concurrent walkers draw INDEPENDENT
    # subspaces (and there is no thread race on a shared global). Falls back to MODULE_RNG only for
    # legacy callers that pass nothing.
    if rng is None:
        rng = MODULE_RNG

    num_configs = bitstring_matrix.shape[0]
    num_carryover = carryover.shape[0]

    # Make sure the Hartree Fock is included at index 0 of determinants.
    # This is requirement of the SBD solver.
    # The Hartree Fock bitstring is something like '0000011111'
    hartreefock = (1 << num_elec_a) - 1

    # Assume longlong is 64 bit integer.
    # Bit at index > 64 overflows.
    assert norb < 64

    ci_strs_a = np.zeros(num_configs, dtype=np.longlong)
    ci_strs_b = np.zeros(num_configs, dtype=np.longlong)
    ci_strs_carryover = np.zeros(num_carryover, dtype=np.longlong)

    # For performance, we accumulate the left and right CI strings together, column-wise,
    # across the two halves of the input bitstring matrix.
    for i in range(norb):
        ci_strs_b[:] += bitstring_matrix[:, i] * 2 ** (norb - 1 - i)
        ci_strs_a[:] += bitstring_matrix[:, norb + i] * 2 ** (norb - 1 - i)
        ci_strs_carryover[:] += carryover[:, i] * 2 ** (norb - 1 - i)
    mixed_ci_strigs = np.concatenate((ci_strs_a, ci_strs_b))

    # Reduce duplicated elements from CI strings and accumurate probabilities.
    ci_strs_unique, ci_probs_unique = _deduplicate_and_accumurate_probs(
        ci_strings=mixed_ci_strigs,
        probabilities=np.tile(probabilities, 2) / 2.0,
    )

    # Remove HF string to make sure it appears at index 0
    non_hf_mask = ci_strs_unique != hartreefock
    ci_strs_carryover = ci_strs_carryover[ci_strs_carryover != hartreefock]

    # Classically-seeded low-excitation determinants (QSCI+SD); empty when seed_cisd == 0.
    seed_strings = _cisd_strings(norb, num_elec_a, seed_cisd)
    if recomb_boost:
        seed_strings = _augment_seed_with_recombination(
            seed_strings, ci_strs_unique, ci_probs_unique, ci_strs_carryover,
            hartreefock, recomb_max_parents,
        )

    def _draw_new(budget: int) -> NpStrict1DArrayLL:
        # Choose sampled bitstrings not already in carryover or the seed. Subspace dim preserved.
        forced = np.concatenate((ci_strs_carryover, seed_strings)) if seed_strings.size else ci_strs_carryover
        non_co_mask = ~np.isin(ci_strs_unique, forced)
        mask = non_hf_mask & non_co_mask
        cands = ci_strs_unique[mask]
        probs = ci_probs_unique[mask]
        if len(cands) > budget:
            return rng.choice(cands, size=budget, replace=False, p=probs / probs.sum())
        return cands

    return _merge_with_seed(
        hartreefock=hartreefock,
        ci_strs_carryover=ci_strs_carryover,
        seed_strings=seed_strings,
        subspace_dim=subspace_dim,
        norb=norb,
        num_elec=num_elec_a,
        seed_cisd=seed_cisd,
        new_strings_fn=_draw_new,
        logger=_safe_run_logger(),
        seed_budget_frac=seed_budget_frac,
    )


@task
def subsample_open_shell(
    bitstring_matrix: NpStrict2DArrayBool,
    probabilities: NpStrict1DArrayF64,
    carryover_a: NpStrict2DArrayBool,
    carryover_b: NpStrict2DArrayBool,
    subspace_dim: int,
    norb: int,
    num_elec_a: int,
    num_elec_b: int,
    rng: np.random.Generator | None = None,
    seed_cisd: int = 0,
    seed_budget_frac: float = 1.0,
    recomb_boost: bool = False,
    recomb_max_parents: int = 250,
) -> tuple[NpStrict1DArrayLL, NpStrict1DArrayLL]:
    """Build separate alpha and beta CI string lists from bitstrings (open-shell / UHF).

    Unlike :func:`subsample_close_shell` (which averages and dedups across both spin halves of a
    single bitstring matrix and returns one alpha list), this keeps the alpha and beta pools fully
    independent: each spin gets its own deduplication, its own Hartree-Fock string at index 0, and
    its own carryover determinants. Returns the pair ``(ci_strs_a, ci_strs_b)`` consumed by the
    UHF SBD solver as distinct AlphaDets/BetaDets.

    The input bitstring layout matches the close-shell routine: ``bitstring_matrix[:, :norb]`` is
    the beta (left) half and ``bitstring_matrix[:, norb:]`` is the alpha (right) half.
    """
    # Assume longlong is 64 bit integer. Bit at index > 64 overflows.
    assert norb < 64

    num_configs = bitstring_matrix.shape[0]

    ci_strs_a = np.zeros(num_configs, dtype=np.longlong)
    ci_strs_b = np.zeros(num_configs, dtype=np.longlong)
    for i in range(norb):
        ci_strs_b[:] += bitstring_matrix[:, i] * 2 ** (norb - 1 - i)
        ci_strs_a[:] += bitstring_matrix[:, norb + i] * 2 ** (norb - 1 - i)

    ci_a = _subsample_one_spin(
        ci_strs=ci_strs_a,
        probabilities=probabilities,
        carryover=carryover_a,
        subspace_dim=subspace_dim,
        norb=norb,
        num_elec=num_elec_a,
        rng=rng,
        seed_cisd=seed_cisd,
        seed_budget_frac=seed_budget_frac,
        recomb_boost=recomb_boost,
        recomb_max_parents=recomb_max_parents,
    )
    ci_b = _subsample_one_spin(
        ci_strs=ci_strs_b,
        probabilities=probabilities,
        carryover=carryover_b,
        subspace_dim=subspace_dim,
        norb=norb,
        num_elec=num_elec_b,
        rng=rng,
        seed_cisd=seed_cisd,
        seed_budget_frac=seed_budget_frac,
        recomb_boost=recomb_boost,
        recomb_max_parents=recomb_max_parents,
    )
    return ci_a, ci_b


def _subsample_one_spin(
    ci_strs: NpStrict1DArrayLL,
    probabilities: NpStrict1DArrayF64,
    carryover: NpStrict2DArrayBool,
    subspace_dim: int,
    norb: int,
    num_elec: int,
    rng: np.random.Generator | None = None,
    seed_cisd: int = 0,
    seed_budget_frac: float = 1.0,
    recomb_boost: bool = False,
    recomb_max_parents: int = 250,
) -> NpStrict1DArrayLL:
    """Dedup + carryover + HF-at-index-0 for a single spin channel.

    Mirrors the per-spin logic of :func:`subsample_close_shell` but operates on one spin's CI
    string integers and its own electron count and carryover, without averaging across spins.
    """
    if rng is None:
        rng = MODULE_RNG

    # _stack_spin_carryover zero-pads the shorter spin when the alpha and beta carryover sets differ
    # in length; those padding rows come back here as all-zero bitstrings. Keep only rows with this
    # spin's electron count, otherwise a 0-electron "determinant" enters the subspace.
    carryover = carryover[carryover.sum(axis=1) == num_elec]
    num_carryover = carryover.shape[0]

    # Hartree-Fock string for this spin, e.g. '0000011111' for num_elec=5.
    hartreefock = (1 << num_elec) - 1

    ci_strs_carryover = np.zeros(num_carryover, dtype=np.longlong)
    for i in range(norb):
        ci_strs_carryover[:] += carryover[:, i] * 2 ** (norb - 1 - i)

    ci_strs_unique, ci_probs_unique = _deduplicate_and_accumurate_probs(
        ci_strings=ci_strs,
        probabilities=probabilities,
    )

    # Remove HF string to make sure it appears at index 0.
    non_hf_mask = ci_strs_unique != hartreefock
    ci_strs_carryover = ci_strs_carryover[ci_strs_carryover != hartreefock]

    # Classically-seeded low-excitation determinants for this spin (QSCI+SD); empty if seed_cisd==0.
    seed_strings = _cisd_strings(norb, num_elec, seed_cisd)
    if recomb_boost:
        seed_strings = _augment_seed_with_recombination(
            seed_strings, ci_strs_unique, ci_probs_unique, ci_strs_carryover,
            hartreefock, recomb_max_parents,
        )

    def _draw_new(budget: int) -> NpStrict1DArrayLL:
        forced = np.concatenate((ci_strs_carryover, seed_strings)) if seed_strings.size else ci_strs_carryover
        non_co_mask = ~np.isin(ci_strs_unique, forced)
        mask = non_hf_mask & non_co_mask
        cands = ci_strs_unique[mask]
        probs = ci_probs_unique[mask]
        if len(cands) > budget:
            return rng.choice(cands, size=budget, replace=False, p=probs / probs.sum())
        return cands

    # Carryover + CISD seed are always included; HF is forced to index 0.
    return _merge_with_seed(
        hartreefock=hartreefock,
        ci_strs_carryover=ci_strs_carryover,
        seed_strings=seed_strings,
        subspace_dim=subspace_dim,
        norb=norb,
        num_elec=num_elec,
        seed_cisd=seed_cisd,
        new_strings_fn=_draw_new,
        logger=_safe_run_logger(),
        seed_budget_frac=seed_budget_frac,
    )


def _deduplicate_and_accumurate_probs(
    ci_strings: NpStrict1DArrayLL,
    probabilities: NpStrict1DArrayF64,
) -> tuple[NpStrict1DArrayLL, NpStrict1DArrayF64]:
    ci_strs_unique, ci_strs_inv = np.unique(
        ci_strings,
        return_inverse=True,
    )
    ci_probs_unique = np.bincount(
        ci_strs_inv,
        weights=probabilities,
        minlength=len(ci_strs_unique),
    )
    return ci_strs_unique, ci_probs_unique
