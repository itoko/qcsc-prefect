"""Flow parameters of the RHF-SQD workflow.

Ported from the source flow (``riken_sqd_de``), RHF path, with the scope of this package: the
fields of features that are not ported are not present. Unknown keys are rejected, so adding
them back later is backward compatible. The defaults of the remaining fields are the source's.
"""

from pydantic import BaseModel, ConfigDict, Field, model_validator
from qcsc_prefect_executor.allocation import AllocationConfigError, check_holder_settings

# Unknown keys are rejected (not silently dropped): a misspelled or unsupported option in a params
# JSON / launcher must fail at validation instead of running with the default.
_STRICT = ConfigDict(extra="forbid")


class CircuitParameters(BaseModel):
    """Configuration for LUCJ circuit construction."""

    model_config = _STRICT

    n_lucj_layers: int = Field(
        default=2,
        description="Number of LUCJ circuit block repetitions.",
        title="LUCJ Circuit Layers",
        ge=1,
    )

    use_reset_mitigation: bool = Field(
        default=True,
        description="Set True to use reset error mitigation scheme.",
        title="Reset Mitigation",
    )

    optimization_level: int = Field(
        default=3,
        description="Optimization level of Qiskit transpiler",
        title="Optimization Level",
        ge=0,
        le=3,
    )

    sabre_max_iterations: int = Field(
        default=8,
        description=(
            "The number of forward-backward routing iterations to refine the layout "
            "and reduce routing costs."
        ),
        title="Sabre Max Iteration",
        ge=1,
    )

    sabre_swap_trials: int = Field(
        default=10,
        description=(
            "The number of routing trials for each layout, refining gate placement "
            "for better routing."
        ),
        title="Sabre SWAP Trials",
        ge=1,
    )

    sabre_layout_trials: int = Field(
        default=1_024,
        description="The number of random seed trials to run layout with.",
        title="Sabre Layout Trials",
        ge=1,
    )

    # ── Alpha-beta coupling density ─────────────────────────────────────────────────────
    # The alpha and beta spin channels of the LUCJ ansatz are coupled by the ab interaction
    # pairs (p, p). On heavy-hex hardware those couplings are ancilla-mediated, so the stock
    # layout only couples every 4th orbital (stride 4) to keep SWAP/2q-gate depth low. That
    # undercouples inter-spin correlation. ab_stride < 4 requests denser coupling (2 -> ~2x,
    # 1 -> full per-orbital) at the cost of more ECR gates / depth.
    ab_stride: int = Field(
        default=4,
        description=(
            "Stride for alpha-beta LUCJ coupling pairs (p, p) for p in range(0, norb, stride). "
            "4 = stock heavy-hex (couple every 4th orbital); 2 = ~2x denser coupling; "
            "1 = couple every orbital. Denser coupling captures more inter-spin correlation "
            "but adds ECR gates / circuit depth."
        ),
        title="Alpha-Beta Coupling Stride",
        ge=1,
    )

    ucj_optimize: bool = Field(
        default=True,
        description=(
            "Build the LUCJ ansatz with ffsim's compressed double factorization (optimize=True): "
            "re-optimize the kept DF terms to best approximate the full UCCSD generator. This "
            "spreads the prepared state over many more configurations -> a far more diverse SQD "
            "sample set (bare optimize=False collapses toward Hartree-Fock). Set False only to "
            "study the ansatz effect."
        ),
        title="UCJ Compressed-DF Optimize",
    )


class DEParameters(BaseModel):
    """Configuration for differential evoluation."""

    model_config = _STRICT

    num_walkers: int = Field(
        default=4,
        description=(
            "Number of populations for differential evolution. "
            "Differential-evolution mutation (iterations > 1) needs at least 4 walkers; "
            "a single evaluation pass (iterations = 1, e.g. a recovery-depth test) accepts 1."
        ),
        title="Walkers",
        ge=1,
    )

    iterations: int = Field(
        default=1,
        description="Number of DE optimization iterations.",
        title="Differential Evolution Iterations",
        ge=1,
    )

    randomization_factor: float = Field(
        default=0.2,
        description="Degree of ansatz parameter perturbation from CCSD amplitude.",
        title="Randomization Factor",
        ge=0,
    )

    fxc: float = Field(
        default=0.6,
        description=(
            "Factor to scale the difference between individuals when generating mutants. "
            "Controls step size and search aggressiveness (typically 0.4 to 1.0)."
        ),
        title="Scaling Factor",
        gt=0.0,
        le=1.0,
    )

    cr_prob: float = Field(
        default=0.9,
        description=(
            "Probability of mixing components from the mutant vector into the trial solution. "
            "Controls exploration vs. exploitation (0 to 1)."
        ),
        title="Crossover Rate",
        gt=0.0,
        le=1.0,
    )


class SamplerParameters(BaseModel):
    """Quantum sampling options."""

    model_config = _STRICT

    shots: int = Field(
        default=100_000,
        description=(
            "Total number of measurement shots per walker. Also the number of bitstrings drawn "
            "from a random source. The source's default of the sqd_options variable."
        ),
        title="Shots",
        ge=1,
    )

    saved_samples: list[str] = Field(
        default_factory=list,
        description=(
            "Sample pools to diagonalize instead of sampling: the raw_samples_*.npz files that a "
            "device run saved (file://... URIs, local paths, or keys of the s3-sqd block), or "
            "pools in the same format. One per walker; walkers past the end of the list use the "
            "first. When set, the quantum source is not loaded. The source's "
            "quantum_source='saved' with options['saved_samples']."
        ),
        title="Saved Sample Pools",
    )

    allow_pool_mismatch: bool = Field(
        default=False,
        description=(
            "Diagonalize a saved pool whose reference record names another Hamiltonian, sector "
            "or method (the source's SBD_ALLOW_POOL_MISMATCH=1). The bit count and bit layout "
            "are always checked."
        ),
        title="Allow Pool Mismatch",
    )


class ReferenceParameters(BaseModel):
    """RHF reference settings (the source's environment variables)."""

    model_config = _STRICT

    ccsd_max_cycle: int = Field(
        default=200,
        description="CCSD cycle limit (the source's SEED_CCSD_MAX_CYCLE).",
        title="CCSD Cycles",
        ge=1,
    )


class AllocationParameters(BaseModel):
    """Run the solves of the flow as steps of one Slurm allocation (opt-in).

    The solver block stays a Slurm block; one holder job is submitted for the flow, and each
    solve runs in it as an ``srun --jobid`` step instead of its own ``sbatch`` job. The walkers
    share the holder: as many solves run at once as its totals hold, and the others wait in
    Slurm. One node and one GPU per solve, and no Prefect retries.
    """

    model_config = _STRICT

    walltime: str = Field(
        description="Time limit of the holder job (HH:MM:SS): the whole flow must fit in it.",
        title="Allocation Walltime",
        min_length=1,
    )
    step_memory: str = Field(
        description=(
            "Memory of every solver step (srun --mem), for example '300G'. It must fit in the "
            "memory that Slurm allocates to the holder job."
        ),
        title="Memory per Solve",
        min_length=1,
    )
    holder_gpus: int | None = Field(
        default=None,
        description=(
            "GPUs of the holder job (--gpus-per-node). Unset: the solver's own, one solve at a "
            "time."
        ),
        title="Holder GPUs",
        ge=1,
    )
    holder_cpus: int | None = Field(
        default=None,
        description="CPUs of the holder job (--cpus-per-task). Unset: the solver's ompthreads.",
        title="Holder CPUs",
        ge=1,
    )
    holder_memory: str | None = Field(
        default=None,
        description=(
            "Memory of the holder job (--mem), for example '600G'. Unset: the HPC profile's memory."
        ),
        title="Holder Memory",
        min_length=1,
    )
    holders: int = Field(
        default=1,
        description=(
            "Holder jobs of the same size. Above 1, each holder runs up to solves_per_holder "
            "solves at a time, and a solve takes whichever holder has room, as soon as that "
            "holder runs."
        ),
        title="Holders",
        ge=1,
    )
    solves_per_holder: int = Field(
        default=1,
        description=(
            "With holders > 1: solves that one holder runs at once, one GPU each; holder_gpus "
            "must be at least this."
        ),
        title="Solves per Holder",
        ge=1,
    )
    work_dir: str | None = Field(
        default=None,
        description=(
            "Directory for the allocation's records (lease.json, heartbeat), on a file system "
            "that the login node and the compute nodes both see. Default: <solver root_dir>/leases."
        ),
        title="Allocation Directory",
    )
    acquire_timeout_s: float = Field(
        default=3600.0,
        description="Seconds the holder job may wait in the queue before it is cancelled.",
        title="Queue Timeout",
        gt=0,
    )
    lease_ttl_s: int = Field(
        default=300,
        description=(
            "The holder job ends itself when the flow's heartbeat has not changed for this many "
            "seconds, for example after the flow process was killed."
        ),
        title="Heartbeat TTL",
        ge=60,
    )
    heartbeat_interval_s: float = Field(
        default=15.0,
        description="How often the flow rewrites the heartbeat file; under half of lease_ttl_s.",
        title="Heartbeat Interval",
        gt=0,
    )
    holder_poll_s: int = Field(
        default=10,
        description=(
            "How often the holder job looks at the heartbeat and the stop file: at most this "
            "long from the end of the flow to the release of the allocation."
        ),
        title="Holder Poll Interval",
        ge=1,
    )
    poll_interval_s: float = Field(
        default=5.0,
        description=(
            "How often the flow asks Slurm while it waits: for the holder job to start, and for "
            "a job or a step to end."
        ),
        title="Slurm Poll Interval",
        gt=0,
    )

    @model_validator(mode="after")
    def _heartbeat_within_ttl(self) -> "AllocationParameters":
        if self.heartbeat_interval_s * 2 >= self.lease_ttl_s:
            raise ValueError(
                f"heartbeat_interval_s ({self.heartbeat_interval_s}) must be under half of "
                f"lease_ttl_s ({self.lease_ttl_s})."
            )
        try:  # the allocation's own check, before the flow starts
            check_holder_settings(
                holders=self.holders,
                solves_per_holder=self.solves_per_holder,
                holder_gpus=self.holder_gpus,
            )
        except AllocationConfigError as exc:
            raise ValueError(str(exc)) from exc
        return self


class FlowParameters(BaseModel):
    """Workflow Parameters."""

    model_config = _STRICT

    fcidump: str = Field(
        description=(
            "A path to a restricted, spatial-orbital FCIDUMP of a closed-shell target molecule "
            "(all orbitals active; MS2=0; ECORE is the constant term). The RHF reference is "
            "built from it."
        ),
        title="FCIDump File",
    )

    sqd_dim: int = Field(
        default=100_000_0,
        description="Dimension of subsampled bitstrings for diagonalization.",
        title="SQD Subspace Dimension",
        ge=1,
    )

    n_recovery_steps: int = Field(
        default=1,
        description=(
            "Number of SQD self-consistency configuration-recovery passes per walker. "
            "Each pass re-runs configuration recovery (from the same quantum samples) using "
            "the orbital occupancies from the previous pass's diagonalization, then "
            "re-subsamples and re-diagonalizes. 1 = single pass (no self-consistency); "
            "3-5 is the canonical SQD recovery loop."
        ),
        title="SQD Recovery Steps",
        ge=1,
    )

    n_batches: int = Field(
        default=1,
        description=(
            "Number of independent subsample batches per recovery pass (the K-batch SQD scheme "
            "of arXiv:2405.05068). Each batch draws its own subspace of dimension sqd_dim from the "
            "recovered distribution and is diagonalized separately; the reported energy is the "
            "minimum over batches and the occupancies fed to the next recovery pass are the "
            "average over batches. 1 = single batch (legacy). 5-10 stabilizes the occupancy and "
            "improves the chance of capturing low-excitation configurations. Cost scales linearly "
            "with this value."
        ),
        title="SQD Batches per Recovery",
        ge=1,
    )

    quantum_source: str = Field(
        default="rhf-sqd-random",
        description=(
            "Name of a saved QuantumSourceBlock. Its settings select the sampling platform "
            "(random, QRMI or QFw); changing this name does not change the algorithm. A Block "
            "shared with another workflow can be named here."
        ),
        title="Quantum Source Block",
        min_length=1,
    )

    random_seed: int = Field(
        default=24,
        description="Base seed for deterministic random samples, if the source uses them.",
        title="Random Seed",
        ge=0,
    )

    circ_params: CircuitParameters = Field(
        default_factory=CircuitParameters,
        title="Circuit Parameters",
    )

    sampler: SamplerParameters = Field(
        default_factory=SamplerParameters,
        title="Sampler Parameters",
    )

    de_params: DEParameters = Field(
        default_factory=DEParameters,
        title="Differential Evoluation Parameters",
    )

    reference: ReferenceParameters = Field(
        default_factory=ReferenceParameters,
        title="Reference Parameters",
    )

    checkpoint_dir: str | None = Field(
        default=None,
        description=(
            "Directory of the recovery checkpoints, one file per trial and walker "
            "(ckpt_t<trial>_w<walker>.npz), written after every recovery step. A run with the "
            "same samples and sampling settings, Hamiltonian, initial occupancies and carryover, "
            "sqd_dim, n_batches, seed and solver Davidson and carryover settings and extra "
            "arguments continues from it, reading its samples from the pool the checkpoint names; "
            "n_recovery_steps may grow but not fall below the completed steps. None disables "
            "checkpoints. The source's FE4S4_CKPT_DIR."
        ),
        title="Checkpoint Directory",
    )

    solver_block_ref: str = Field(
        default="sbd_solver_job/sbd-rhf-solver",
        description=(
            "Solver block reference in 'sbd_solver_job/<block_document_name>' format. The block "
            "must have integrals='restricted' (the default SBD driver)."
        ),
    )

    allocation: AllocationParameters | None = Field(
        default=None,
        description=(
            "Run every solve in one Slurm allocation instead of one job per solve. Unset: one "
            "job per solve, as before."
        ),
        title="One Allocation for the Solves",
    )
