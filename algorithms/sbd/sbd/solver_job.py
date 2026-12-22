"""SBD solver block backed by qcsc-prefect block execution."""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

import numpy as np
from prefect import get_run_logger, task
from prefect.blocks.core import Block
from pydantic import Field
from pyscf.tools import fcidump
from qcsc_prefect_executor.from_blocks import run_job_from_blocks
from qcsc_workflow_utility.orbital_opt import spin_summed_rdms
from qcsc_workflow_utility.uhf_fcidump import write_uhf_fcidump


@dataclass(frozen=True)
class SBDResult:
    """Result of an SBD calculation."""

    energy: float
    """The SCI energy."""

    orbital_occupancies: tuple[np.ndarray, np.ndarray]
    """The average orbital occupancies."""

    carryover_bitstrings: np.ndarray
    """The 2D array of bool representations of carryover bitstrings."""

    rdm1: np.ndarray | None = None
    """Alpha 1-particle reduced density matrix (L x L). Populated only when the solver is run with
    RDM output enabled (``do_rdm != 0``); None otherwise. For RHF this is the (single-spin) 1-RDM;
    for UHF it is the alpha block and ``rdm1_b`` holds beta."""

    rdm2: np.ndarray | None = None
    """Alpha-alpha 2-particle reduced density matrix (L x L x L x L). Populated only with RDM
    output for UHF; the mixed and beta-beta blocks live in ``rdm2_ab`` / ``rdm2_bb``. None for
    RHF, which carries the spin-summed ``rdm2_spin_summed`` instead."""

    rdm1_b: np.ndarray | None = None
    """Beta 1-RDM (UHF only)."""

    rdm2_ab: np.ndarray | None = None
    """Mixed alpha-beta 2-RDM block (UHF only)."""

    rdm2_bb: np.ndarray | None = None
    """Beta-beta 2-RDM block (UHF only)."""

    rdm2_spin_summed: np.ndarray | None = None
    """Spin-summed 2-RDM aa + ab + ba + bb (RHF only, prqs storage), the input of the RHF orbital
    optimization. Read from the RHF build's rdm2.txt, or summed from the per-spin files a solver
    build without rdm2.txt writes."""

    carryover_bitstrings_b: np.ndarray | None = None
    """Beta carryover bitstrings (UHF only). None for RHF; alpha lives in carryover_bitstrings."""

    alphadets: np.ndarray | None = None
    """The alpha CI determinant list (integer strings) of the diagonalized subspace. Carried so a
    self-consistent orbital optimization (oo_resolve_rdms) can re-diagonalize this SAME fixed
    subspace in a rotated basis in-process (via solve_fermion) to get fresh RDMs -- fast, no GPU
    re-solve, no re-sampling."""

    betadets: np.ndarray | None = None
    """The beta CI determinant list. Equals alphadets for RHF/closed-shell; distinct for UHF."""

    gdb_dim: int | None = None
    """Number of determinants the general-determinant-basis solver diagonalized (basis="gdb")."""

    spin_square: float | None = None
    """<S^2> the general-determinant-basis solver computed from its RDMs (basis="gdb", do_rdm != 0)."""

    gdb_wf_path: str | None = None
    """The solved vector (sbd::SaveWavefunction file) of the general-determinant-basis solver; with
    several ranks the file of rank 0 (all of them in gdb_wf_paths)."""

    gdb_wf_paths: tuple[str, ...] | None = None
    """The solved vector of every rank (wf00000r.bin, rank order; one file for a single rank)."""

    gdb_carry_path: str | None = None
    """The carried-determinant file the walker made from gdb_wf_path (sbd.gdb_basis.make_carry)."""

    @property
    def sci_state(self):
        raise NotImplementedError("SBD Prefect integration doesn't reconstruct sci_state object.")


def spin_square_from_subspace(
    ci_strings: tuple[np.ndarray, np.ndarray],
    one_body_tensor: np.ndarray,
    two_body_tensor: np.ndarray,
    *,
    open_shell: bool = True,
) -> float:
    """Exact <S^2> of the selected-CI ground state over a given determinant subspace.

    Robust, RDM-convention-free spin diagnostic: it re-diagonalizes the SAME determinant
    subspace (alpha/beta CI string lists) the C++ SBD solver used, via
    ``qiskit_addon_sqd.fermion.solve_fermion``, and returns the exact <S^2> of that eigenstate.
    UHF references are not spin eigenstates (spin contamination); SQD diagonalizes the true
    Hamiltonian in the fixed-(Na, Nb) sector and restores a (near) pure spin state, so <S^2>
    should approach S(S+1) as the subspace grows. This quantifies that.

    This is intended for small/validation subspaces and the spin-contamination figure; it is an
    extra diagonalization, so it is NOT wired into the production 50q path automatically. The
    energy it computes matches the SBD solver to selected-CI precision for the same subspace.
    """
    # Imported lazily: solve_fermion pulls in the qiskit-addon-sqd fermion stack, which we only
    # need when a spin diagnostic is explicitly requested.
    from qiskit_addon_sqd.fermion import solve_fermion

    _, _, _, spin_sq = solve_fermion(
        ci_strings, one_body_tensor, two_body_tensor, open_shell=open_shell
    )
    return float(spin_sq)


def _make_job_work_dir(base_work_dir: Path) -> Path:
    base_work_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    job_dir = base_work_dir / f"job_{timestamp}_{uuid4().hex[:8]}"
    job_dir.mkdir(parents=True, exist_ok=False)
    return job_dir


def _write_dets_bin(path: Path, ci_strings: np.ndarray, norb: int, *, spin: str) -> None:
    """Write a determinant list to ``path`` in the SBD binary format.

    Format matches what the SBD ``LoadAlphaDets`` reader (used for both alpha and beta files)
    expects: ``(norb + 7) // 8`` bytes per configuration, big-endian bit order.
    """
    dets = np.asarray(ci_strings, dtype=np.int64).reshape(-1)
    if np.any(dets < 0):
        raise ValueError(f"{spin} determinants must be non-negative integers.")
    max_ci = 1 << norb
    if np.any(dets >= max_ci):
        raise ValueError(f"{spin} determinant is out of range for norb={norb}.")
    bytes_per_config = (norb + 7) // 8
    with path.open("wb") as fp:
        for ci in dets:
            fp.write(int(ci).to_bytes(bytes_per_config, byteorder="big", signed=False))


def _write_uhf_fcidump(
    path: Path,
    *,
    h1_a: np.ndarray,
    h1_b: np.ndarray,
    h2_aa: np.ndarray,
    h2_ab: np.ndarray,
    h2_bb: np.ndarray,
    norb: int,
    nelec: tuple[int, int],
    ecore: float = 0.0,
) -> None:
    """Write the interleaved-spin-orbital FCIDUMP for the SBD ``-D_UHF`` build.

    Thin wrapper over :func:`qcsc_workflow_utility.uhf_fcidump.write_uhf_fcidump`, the single
    definition of the format (also used by the rhf2uhf / rhf2bsuhf converters). The solver input
    is written with ``ecore=0``; the nuclear repulsion is added back on the Python side.
    """
    write_uhf_fcidump(
        path,
        h1_a=h1_a,
        h1_b=h1_b,
        h2_aa=h2_aa,
        h2_ab=h2_ab,
        h2_bb=h2_bb,
        norb=norb,
        nelec=nelec,
        ecore=ecore,
    )


def _build_solver_args(solver: "SBDSolverJob") -> list[str]:
    if getattr(solver, "basis", "tpb") == "gdb":
        # native/main_gdb.cc: gdb_ranks processes (determinants distributed over b_comm), the
        # determinants from dets.bin, carryover chosen in Python.
        args = [
            "--b_comm_size", str(getattr(solver, "gdb_ranks", 1)),
            "--t_comm_size", "1",
            "--method", "0",
            "--block", str(solver.block),
            "--iteration", str(solver.iteration),
            "--tolerance", str(solver.tolerance),
            "--rdm", str(solver.do_rdm),
            "--bit_length", "64",
            "--carryover_type", "0",
            "--init", "0",
            "--detfile", "dets.bin",
            "--fcidump", "fcidump.txt",
            "--savename", "wf",
        ]
        if getattr(solver, "cpu_subspace", 0):
            args.extend(["--cpu_subspace", "1"])
        if solver.user_args:
            args.extend(list(solver.user_args))
        return args
    args = [
        "--task_comm_size",
        str(solver.task_comm_size),
        "--adet_comm_size",
        str(solver.adet_comm_size),
        "--bdet_comm_size",
        str(solver.bdet_comm_size),
        "--block",
        str(solver.block),
        "--iteration",
        str(solver.iteration),
        "--tolerance",
        str(solver.tolerance),
        "--carryover_ratio",
        str(solver.carryover_ratio),
        "--carryover_type",
        str(solver.carryover_type),
        "--rdm",
        str(solver.do_rdm),
    ]
    # NOTE: --dump_matrix_form_wf (which wrote matrixformwf.txt) is intentionally NOT passed. That
    # dump serializes the full CI wavefunction as text and is never consumed by the pipeline; at
    # large sqd_dim it is catastrophic (e.g. ~31 GB per walker at sqd_dim=5e8, which stalled the
    # solver on Lustre I/O until it hit the wall-time limit before finishing the diagonalization).
    # The solver skips the dump when the flag is absent (sbdiag.h: only writes if the path != "").
    if solver.solver_mode == "gpu":
        args.extend(["--adetfile", "AlphaDets.bin", "--carryoverfile", "carryover.txt"])
    if solver.method == "uhf":
        # The UHF binary reads a second determinant file; both flag names are defined in our
        # patched main.cc (upstream hardcodes AlphaDets.bin and has no --bdetfile).
        args.extend(["--adetfile", "AlphaDets.bin", "--bdetfile", "BetaDets.bin"])
    if solver.user_args:
        args.extend(list(solver.user_args))
    return args


def _executable_key(solver: "SBDSolverJob") -> str:
    """Derive the HPCProfileBlock executable_map key from backend x method.

    sbd_diag (cpu/fugaku + rhf), sbd_diag_gpu, sbd_diag_uhf, sbd_diag_gpu_uhf, and with
    basis="gdb" the same keys + "_gdb" (sbd_diag_gpu_gdb, sbd_diag_gpu_uhf_gdb, ...). Lets RHF/UHF,
    both bases and any backend coexist as separate binaries without a schema change.
    """
    key = "sbd_diag"
    if solver.solver_mode == "gpu":
        key += "_gpu"
    if solver.method == "uhf":
        key += "_uhf"
    if getattr(solver, "basis", "tpb") == "gdb":
        key += "_gdb"
    return key


def _prep_files(
    *,
    work_dir: Path,
    ci_strings: tuple[np.ndarray, np.ndarray],
    one_body_tensor: np.ndarray,
    two_body_tensor: np.ndarray,
    norb: int,
    nelec: tuple[int, int],
    method: str = "rhf",
    one_body_tensor_b: np.ndarray | None = None,
    two_body_tensor_ab: np.ndarray | None = None,
    two_body_tensor_bb: np.ndarray | None = None,
    dets: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    logger = get_run_logger()

    if method == "uhf" and (
        one_body_tensor_b is None or two_body_tensor_ab is None or two_body_tensor_bb is None
    ):
        raise ValueError(
            "UHF solver requires one_body_tensor_b, two_body_tensor_ab, and "
            "two_body_tensor_bb (the beta / mixed / beta-beta integral blocks)."
        )

    if dets is not None:
        # General determinant basis: the FCIDUMP of the method (RHF, or the interleaved
        # spin-orbital one of the -D_UHF build) and the (alpha, beta) list.
        from .gdb_basis import write_dets

        if method == "uhf":
            _write_uhf_fcidump(
                work_dir / "fcidump.txt",
                h1_a=one_body_tensor,
                h1_b=one_body_tensor_b,
                h2_aa=two_body_tensor,
                h2_ab=two_body_tensor_ab,
                h2_bb=two_body_tensor_bb,
                norb=norb,
                nelec=nelec,
            )
        else:
            fcidump.from_integrals(str(work_dir / "fcidump.txt"), one_body_tensor,
                                   two_body_tensor, norb, nelec)
        n = write_dets(work_dir / "dets.bin", dets[0], dets[1])
        logger.debug("Wrote dets.bin (%d determinants).", n)
        return

    if method == "uhf":
        # Interleaved-spin-orbital FCIDUMP for the -D_UHF binary (NOT PySCF four-block format).
        logger.debug("Writing UHF fcidump.txt file.")
        _write_uhf_fcidump(
            work_dir / "fcidump.txt",
            h1_a=one_body_tensor,
            h1_b=one_body_tensor_b,
            h2_aa=two_body_tensor,
            h2_ab=two_body_tensor_ab,
            h2_bb=two_body_tensor_bb,
            norb=norb,
            nelec=nelec,
        )
        logger.debug("Writing AlphaDets.bin and BetaDets.bin files.")
        _write_dets_bin(work_dir / "AlphaDets.bin", ci_strings[0], norb, spin="alpha")
        _write_dets_bin(work_dir / "BetaDets.bin", ci_strings[1], norb, spin="beta")
        return

    # Write PySCF FCI dump file (RHF).
    logger.debug("Writing fcidump.txt file.")
    fcidump.from_integrals(
        str(work_dir / "fcidump.txt"),
        one_body_tensor,
        two_body_tensor,
        norb,
        nelec,
    )

    # Write alpha determinant list consumed by SBD binary.
    logger.debug("Writing AlphaDets.bin file.")
    _write_dets_bin(work_dir / "AlphaDets.bin", ci_strings[0], norb, spin="alpha")


def _read_carryover_bin(path: Path, norb: int) -> np.ndarray:
    """Decode an SBD carryover.bin file into a (n, norb) bool array."""
    bytes_per_config = (norb + 7) // 8
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return np.empty((0, norb), dtype=bool)
    if data.size % bytes_per_config != 0:
        raise ValueError(
            f"{path.name} size is not aligned with expected bytes-per-config; "
            f"norb={norb}, bytes_per_config={bytes_per_config}, raw_size={data.size}"
        )
    bits = np.unpackbits(data, bitorder="big").reshape(-1, bytes_per_config * 8)[:, :norb]
    return bits.astype(bool)


def _read_rdm_file(path: Path, norb: int, rank: int) -> np.ndarray | None:
    """Read a plain-text RDM file written by the SBD solver (--rdm != 0).

    rank=2 -> a (norb, norb) 1-RDM; rank=4 -> a (norb, norb, norb, norb) 2-RDM.
    Returns None if the file is absent (so a solver build without RDM output degrades gracefully
    to occupancy-only behavior). Convention written by the solver:
      rdm1_a.txt / rdm1_b.txt  ->  physicist's  gamma[p,q] = <q^dag p>
      rdm2_aa.txt / rdm2_ab.txt / rdm2_bb.txt  ->  physicist's prqs: rdm2[p,r,q,s] = <p^dag r^dag s q>
      rdm2.txt (RHF build)     ->  their spin sum aa + ab + ba + bb, same prqs storage
    """
    if not path.is_file():
        return None
    flat = np.atleast_1d(np.loadtxt(path, dtype=np.float64)).ravel()
    expected = norb ** rank
    if flat.size != expected:
        raise ValueError(
            f"{path.name}: expected {expected} values for norb={norb} rank-{rank} RDM, "
            f"got {flat.size}"
        )
    shape = (norb,) * rank
    return flat.reshape(shape)


def _read_files_gdb(
    *, work_dir: Path, norb: int, method: str = "rhf", do_rdm: int = 0
) -> SBDResult:
    """Outputs of native/main_gdb.cc: those of the TPB build of the same method plus the
    dimension, <S^2> (restricted build only) and the path of the solved vector."""
    result = _read_files(work_dir=work_dir, norb=norb, method=method, do_rdm=do_rdm)
    s2_path = work_dir / "spin_square.txt"
    wfs = sorted(str(f) for f in work_dir.glob("wf[0-9][0-9][0-9][0-9][0-9][0-9].bin"))
    return dataclasses.replace(
        result,
        gdb_dim=int(np.loadtxt(work_dir / "gdb_dim.txt")),
        spin_square=float(np.loadtxt(s2_path)) if s2_path.is_file() else None,
        gdb_wf_path=wfs[0] if wfs else None,
        gdb_wf_paths=tuple(wfs) if wfs else None,
    )


def _read_files(
    *,
    work_dir: Path,
    norb: int,
    method: str = "rhf",
    do_rdm: int = 0,
) -> SBDResult:
    logger = get_run_logger()
    logger.debug("Reading occ_a.txt and occ_b.txt file.")
    occa = np.atleast_1d(np.loadtxt(work_dir / "occ_a.txt", dtype=np.float64))
    occb = np.atleast_1d(np.loadtxt(work_dir / "occ_b.txt", dtype=np.float64))

    logger.debug("Reading carryover.bin file.")
    carryover = _read_carryover_bin(work_dir / "carryover.bin", norb)

    # UHF writes a separate beta carryover; RHF leaves it absent (alpha == beta).
    carryover_b = None
    if method == "uhf":
        carryover_b_path = work_dir / "carryover_b.bin"
        if carryover_b_path.exists():
            logger.debug("Reading carryover_b.bin file.")
            carryover_b = _read_carryover_bin(carryover_b_path, norb)

    logger.debug("Reading davidson_energy.txt file.")
    energy = float(np.loadtxt(work_dir / "davidson_energy.txt").item())

    # Full RDMs for orbital optimization (written only when do_rdm != 0). Absent files -> None, so
    # a solver build that does not emit them degrades cleanly (orbital opt then no-ops upstream).
    rdm1 = rdm2 = rdm1_b = rdm2_ab = rdm2_bb = rdm2_spin_summed = None
    if do_rdm != 0:
        logger.debug("Reading RDM files (do_rdm=%d).", do_rdm)
        rdm1    = _read_rdm_file(work_dir / "rdm1_a.txt",  norb, rank=2)
        rdm1_b  = _read_rdm_file(work_dir / "rdm1_b.txt",  norb, rank=2)
        if method == "uhf":
            rdm2    = _read_rdm_file(work_dir / "rdm2_aa.txt", norb, rank=4)
            rdm2_ab = _read_rdm_file(work_dir / "rdm2_ab.txt", norb, rank=4)
            rdm2_bb = _read_rdm_file(work_dir / "rdm2_bb.txt", norb, rank=4)
        else:
            # RHF: only the spin-summed 2-RDM is kept. The RHF build writes it as rdm2.txt; a build
            # that writes only the per-spin blocks (older binaries, the upstream app used by the
            # MPI build) gets them summed here.
            rdm2_spin_summed = _read_rdm_file(work_dir / "rdm2.txt", norb, rank=4)
            if rdm2_spin_summed is None:
                blocks = [
                    _read_rdm_file(work_dir / f"rdm2_{b}.txt", norb, rank=4)
                    for b in ("aa", "ab", "bb")
                ]
                if all(b is not None for b in blocks) and rdm1 is not None and rdm1_b is not None:
                    _, rdm2_spin_summed = spin_summed_rdms(
                        rdm1, rdm1_b, *blocks, rdm2_notation="prqs"
                    )
                    logger.debug("rdm2.txt absent; summed rdm2_aa/ab/bb.txt instead.")
        logger.debug(
            "RDM read: rdm1=%s rdm1_b=%s rdm2=%s rdm2_ab=%s rdm2_bb=%s rdm2_spin_summed=%s",
            *(None if r is None else r.shape
              for r in (rdm1, rdm1_b, rdm2, rdm2_ab, rdm2_bb, rdm2_spin_summed)),
        )

    return SBDResult(
        energy=energy,
        orbital_occupancies=(occa, occb),
        carryover_bitstrings=carryover,
        carryover_bitstrings_b=carryover_b,
        rdm1=rdm1,
        rdm2=rdm2,
        rdm1_b=rdm1_b,
        rdm2_ab=rdm2_ab,
        rdm2_bb=rdm2_bb,
        rdm2_spin_summed=rdm2_spin_summed,
    )


class SBDSolverJob(Block):
    """Prefect block facade for SBD execution through qcsc-prefect blocks."""

    _block_type_name = "SBD Solver Job"
    _block_type_slug = "sbd_solver_job"

    root_dir: str = Field(
        title="Root Directory",
        description="Root directory where per-job work directories are created.",
    )
    command_block_name: str = Field(
        default="cmd-sbd-diag",
        title="Command Block Name",
        description="Prefect CommandBlock document name.",
    )
    execution_profile_block_name: str = Field(
        default="exec-sbd-mpi",
        title="Execution Profile Block Name",
        description="Prefect ExecutionProfileBlock document name.",
    )
    hpc_profile_block_name: str = Field(
        default="hpc-miyabi-sbd",
        title="HPC Profile Block Name",
        description="Prefect HPCProfileBlock document name.",
    )
    script_filename: str = Field(default="sbd_solver.pbs", title="Script Filename")
    metrics_artifact_key: str = Field(default="miyabi-sbd-metrics", title="Metrics Artifact Key")
    timeout_seconds: float = Field(default=7200.0, title="Timeout Seconds")
    user_args: list[str] = Field(default_factory=list, title="Additional User Args")

    task_comm_size: int = Field(
        default=1,
        gt=0,
        title="Task Comm Size",
        description=(
            "Size of task communicator. Controls distribution of Hamiltonian column operations."
        ),
    )
    adet_comm_size: int = Field(
        default=1,
        gt=0,
        title="Adet Comm Size",
        description="Number of alpha-determinant partitions.",
    )
    bdet_comm_size: int = Field(
        default=1,
        gt=0,
        title="Bdet Comm Size",
        description="Number of beta-determinant partitions.",
    )
    block: int = Field(
        default=10,
        gt=0,
        title="Block",
        description="Maximum Davidson subspace size.",
    )
    iteration: int = Field(
        default=2,
        gt=0,
        title="Iteration",
        description="Number of Davidson restarts.",
    )
    tolerance: float = Field(
        default=1e-4,
        gt=0.0,
        title="Tolerance",
        description="Convergence threshold for Davidson residual norm.",
    )
    carryover_ratio: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        title="Carryover Ratio",
        description=(
            "Ratio of bitstrings retained as carryover candidates (used when carryover_type>0)."
        ),
    )
    carryover_type: int = Field(
        default=0,
        ge=0,
        le=3,
        title="Carryover Type",
        description=(
            "Passed to the solver as --carryover_type. The solver only computes and writes the "
            "carryover determinant lists (carryover.bin / carryover_b.bin) when this is nonzero; "
            "0 (default) disables carryover entirely, matching all prior runs where the files came "
            "out empty. 1 = keep the top carryover_ratio fraction of each spin's determinants by "
            "weight; 2 = type 1 plus a singles extension of the kept set; 3 = singles extension of "
            "the whole wavefunction by carryover_threshold. Use >=1 (with n_recovery_steps>=2) to "
            "actually carry dominant determinants across recovery passes."
        ),
    )
    do_rdm: int = Field(
        default=0,
        ge=0,
        title="RDM Output",
        description=(
            "Passed to the solver as --rdm. 0 (default) computes only the diagonal 1-RDM used for "
            "configuration recovery -- byte-identical to prior behavior. Nonzero makes the solver "
            "build the full one- and two-particle RDMs (alpha/beta one-body, aa/ab/ba/bb two-body) "
            "and write them to disk for downstream orbital optimization."
        ),
    )
    solver_mode: Literal["cpu", "gpu", "fugaku"] = Field(
        default="cpu",
        title="Solver Mode",
        description="SBD execution backend (cpu, gpu, or fugaku).",
    )
    method: Literal["rhf", "uhf"] = Field(
        default="rhf",
        title="Method",
        description=(
            "Electronic-structure method. 'rhf' (restricted, default) or 'uhf' (unrestricted / "
            "open-shell). UHF runs the -D_UHF binary with separate alpha/beta determinants and a "
            "spin-resolved FCIDUMP."
        ),
    )
    basis: Literal["tpb", "gdb"] = Field(
        default="tpb",
        title="Basis",
        description=(
            "'tpb' (default): the subspace is the alpha-string x beta-string product (sbd::tpb). "
            "'gdb': an explicit determinant list (sbd::gdb, native/main_gdb.cc; with method 'uhf' "
            "its -D_UHF build), given to run() as dets=(alpha, beta)."
        ),
    )
    gdb_ranks: int = Field(
        default=1,
        ge=1,
        title="GDB Ranks",
        description=(
            "basis='gdb': number of solver processes (--b_comm_size). The executable must start "
            "this many MPI ranks (one GPU each for the GPU build)."
        ),
    )
    cpu_subspace: int = Field(
        default=0,
        ge=0,
        le=1,
        title="CPU Subspace",
        description=(
            "basis='gdb', GPU build: 1 keeps the Davidson subspace vectors in host memory "
            "(--cpu_subspace 1), which lowers the GPU memory per determinant."
        ),
    )

    async def run(
        self,
        ci_strings: tuple[np.ndarray, np.ndarray],
        one_body_tensor: np.ndarray,
        two_body_tensor: np.ndarray,
        norb: int,
        nelec: tuple[int, int],
        one_body_tensor_b: np.ndarray | None = None,
        two_body_tensor_ab: np.ndarray | None = None,
        two_body_tensor_bb: np.ndarray | None = None,
        dets: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> SBDResult:
        """Run SBD solver job and return parsed outputs.

        For ``method == "uhf"`` the beta / mixed / beta-beta integral blocks must be supplied via
        ``one_body_tensor_b`` / ``two_body_tensor_ab`` / ``two_body_tensor_bb`` and ``ci_strings``
        holds genuinely distinct alpha and beta determinant lists.

        ``basis == "gdb"`` diagonalizes the determinants ``dets`` = (alpha, beta) instead (with
        the integral blocks of ``method``); ``ci_strings`` is then only used for the log line.
        """
        if (self.basis == "gdb") != (dets is not None):
            raise ValueError(f"basis={self.basis!r} needs dets=(alpha, beta) exactly when 'gdb'")
        return await _run_sbd_inner(
            solver=self,
            ci_strings=ci_strings,
            one_body_tensor=one_body_tensor,
            two_body_tensor=two_body_tensor,
            norb=norb,
            nelec=nelec,
            one_body_tensor_b=one_body_tensor_b,
            two_body_tensor_ab=two_body_tensor_ab,
            two_body_tensor_bb=two_body_tensor_bb,
            dets=dets,
        )


def _dir_size_bytes(path: Path) -> int:
    """Sum file sizes under ``path`` (top-level only, non-recursive), tolerating a file
    that disappears between listing and stat (the solver process may write/clean up its
    own temp files concurrently with this scan) -- a diagnostic number should never crash
    the actual solve.
    """
    total = 0
    for f in path.iterdir():
        try:
            if f.is_file():
                total += f.stat().st_size
        except FileNotFoundError:
            continue
    return total


@task(name="solve_eigenstate")
async def _run_sbd_inner(
    *,
    solver: SBDSolverJob,
    ci_strings: tuple[np.ndarray, np.ndarray],
    one_body_tensor: np.ndarray,
    two_body_tensor: np.ndarray,
    norb: int,
    nelec: tuple[int, int],
    one_body_tensor_b: np.ndarray | None = None,
    two_body_tensor_ab: np.ndarray | None = None,
    two_body_tensor_bb: np.ndarray | None = None,
    dets: tuple[np.ndarray, np.ndarray] | None = None,
) -> SBDResult:
    base_work_dir = Path(solver.root_dir).expanduser().resolve()
    job_work_dir = _make_job_work_dir(base_work_dir)
    logger = get_run_logger()

    # Throughput/IO diagnostics -- same spirit as block2's own per-sweep log lines
    # (Time sweep, TFLOP/SWP, Dmem/Imem/Hmem, Tread/Twrite) so SQD's own solver call has
    # comparable, at-a-glance timing/throughput/disk numbers in the log, not just the
    # final energy. Real FLOP counts aren't available from Python's side without
    # instrumenting the C++ binary itself, so we report a throughput PROXY instead
    # (det-pairs/rank / wall-time) and label it explicitly as a proxy, not a measured FLOP rate.
    n_a = len(ci_strings[0])
    n_b = len(ci_strings[1])
    n_ranks = max(1, solver.adet_comm_size * solver.bdet_comm_size)
    dets_per_rank_proxy = (n_a / max(1, solver.adet_comm_size)) * (n_b / max(1, solver.bdet_comm_size))
    if dets is not None:
        n_ranks = max(1, int(getattr(solver, "gdb_ranks", 1)))
        dets_per_rank_proxy = float(len(dets[0])) / n_ranks

    t_prep0 = time.perf_counter()
    _prep_files(
        work_dir=job_work_dir,
        ci_strings=ci_strings,
        one_body_tensor=one_body_tensor,
        two_body_tensor=two_body_tensor,
        norb=norb,
        nelec=nelec,
        method=solver.method,
        one_body_tensor_b=one_body_tensor_b,
        two_body_tensor_ab=two_body_tensor_ab,
        two_body_tensor_bb=two_body_tensor_bb,
        dets=dets,
    )
    t_prep = time.perf_counter() - t_prep0

    input_bytes = _dir_size_bytes(job_work_dir)
    logger.info(
        "[diag] solve input: n_a=%d n_b=%d ranks=%d (a=%d x b=%d) dets_per_rank_proxy=%.0f "
        "input_disk=%.1fMB (Tprep=%.2fs)",
        n_a, n_b, n_ranks, solver.adet_comm_size, solver.bdet_comm_size,
        dets_per_rank_proxy, input_bytes / 1e6, t_prep,
    )

    t_solve0 = time.perf_counter()
    result = await run_job_from_blocks(
        command_block_name=solver.command_block_name,
        execution_profile_block_name=solver.execution_profile_block_name,
        hpc_profile_block_name=solver.hpc_profile_block_name,
        work_dir=job_work_dir,
        script_filename=solver.script_filename,
        user_args=_build_solver_args(solver),
        watch_poll_interval=5.0,
        timeout_seconds=solver.timeout_seconds,
        metrics_artifact_key=solver.metrics_artifact_key,
    )
    t_solve = time.perf_counter() - t_solve0

    output_bytes = _dir_size_bytes(job_work_dir) - input_bytes
    throughput_proxy = (dets_per_rank_proxy * n_ranks) / t_solve if t_solve > 0 else float("nan")
    logger.info(
        "[diag] solve output: exit_status=%s Tsolve=%.1fs (%.2fh) output_disk_delta=%.1fMB "
        "throughput_proxy=%.3e det-pairs/s (NOT a measured FLOP rate -- see comment)",
        result.exit_status, t_solve, t_solve / 3600, output_bytes / 1e6, throughput_proxy,
    )

    if result.exit_status != 0:
        raise RuntimeError(f"SBDSolverJob failed: exit_status={result.exit_status}")

    if getattr(solver, "basis", "tpb") == "gdb":
        return _read_files_gdb(work_dir=job_work_dir, norb=norb, method=solver.method,
                               do_rdm=solver.do_rdm)
    return _read_files(work_dir=job_work_dir, norb=norb, method=solver.method, do_rdm=solver.do_rdm)
