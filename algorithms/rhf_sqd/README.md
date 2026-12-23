# RHF-SQD: sample-based quantum diagonalization on a closed-shell RHF reference

`rhf_sqd` is a closed-loop Prefect workflow. It builds a closed-shell RHF reference from an
FCIDUMP, then optimizes the parameters of a spin-balanced LUCJ ansatz by differential evolution
(DE). Each DE walker:

1. samples bitstrings from a quantum source;
2. recovers configurations, self-consistently over `n_recovery_steps` passes;
3. subsamples one determinant set for both spins, `n_batches` times per pass (K-batch SQD);
4. diagonalizes each subspace with the restricted SBD solver.

The next DE trial starts its configuration recovery from the occupancies of the best solve of
the trial before, and carries its high-weight determinants over.

It is the restricted counterpart of [`uhf-sqd`](../uhf-sqd/README.md), with the same structure
and parameters. Compared with [`sqd_de`](../sqd_de/README.md), it adds the self-consistent
recovery loop, K-batch subsampling, the carryover of occupancies between trials and the
per-step telemetry, and it starts recovery from the Hartree-Fock occupancies.

The workflow is a port of the RHF path of the SQD-DE work by kunalroy332, Yuto Terashima and
others (flow `riken_sqd_de`). This release ports the default computation path; orbital
optimization and the other optional features of the source are not supported yet.

| Part | Where |
|---|---|
| RHF reference, MO integrals, CCSD t2, Hartree-Fock occupancies | `rhf_sqd.reference` |
| Restricted SBD solver (`integrals="restricted"`) | `qcsc-prefect-sbd` |
| Quantum source (`random`, or `qrmi` for an IBM Quantum QPU) | `QuantumSourceBlock` in `qcsc-prefect-qiskit` |
| LUCJ, DE, recovery loop, K-batch subsampling, telemetry | `rhf_sqd` (this directory) |

## Scope of this release

| | Status in this release |
|---|---|
| SBD solver | CPU `diag`: verified against the source (below), and compared with FCI in the full space (`tests/test_rhf_sqd_native.py`, in CI). GPU drivers are used as for any restricted SBD block, but have not been run with this workflow |
| Quantum source | `random`: verified against the source. `qrmi` with `scheduler = "iqp"`: tested offline with a fake QRMI (`tests/test_rhf_sqd_device_path.py`); not run on hardware with this workflow |
| HPC target | `local`: verified against the source. Other targets are configured through the solver block as for `uhf-sqd`, but have not been run end to end with this workflow |
| Saved pools and checkpoints | Tested offline (`tests/test_rhf_sqd_saved_pool.py`); not run on an HPC target with this workflow |
| Molecules | Closed shell only (`MS2=0`); open shells are refused before any integral is read. Use `uhf-sqd` for open shells |

## Setup

1. **Install** this directory and its local dependencies, for example
   `uv pip install -e algorithms/rhf_sqd`.
2. **Build the restricted SBD driver**, for example
   `bash packages/qcsc-prefect-sbd/native/build_sbd_slurm.sh`, which gives `native/diag`. Use the
   site script for Miyabi, Fugaku or GPUs; see
   [native/README.md](../../packages/qcsc-prefect-sbd/native/README.md).
3. **Create the blocks** from a TOML or JSON file:
   [rhf_sqd_blocks.example.toml](rhf_sqd_blocks.example.toml), then
   `rhf-sqd-create-blocks rhf_sqd_blocks.toml`.
   - `[solver]` takes the keyword arguments of `qcsc_prefect_sbd.create_sbd_blocks`. `integrals`
     is always `"restricted"`. Block names left out get RHF-SQD's own defaults:
     `sbd-rhf-solver`, `cmd-sbd-rhf-solver`, `exec-sbd-rhf-<target>`, `hpc-<target>-sbd-rhf`,
     executable key `sbd_rhf_solver`. They never overwrite the restricted SBD blocks with the
     `create_sbd_blocks` default names (`sbd-solver` and so on) that other workflows may use.
   - `[quantum_sources.<name>]` tables are saved as `QuantumSourceBlock` documents. An existing
     Block of the same name is replaced only with `overwrite = true` in its table; otherwise
     creation stops. The example creates `rhf-sqd-random`. A `qrmi` source uses this package's
     compile hook, so `rhf_sqd` must be installed where the QRMI compiler runs.

## Running

```python
from rhf_sqd.flow_params import FlowParameters
from rhf_sqd.main import rhf_sqd_de

energy = rhf_sqd_de(parameters=FlowParameters(
    fcidump="data/fcidump_H2O_STO3G.txt",
    quantum_source="rhf-sqd-random",
    sqd_dim=400,
))
```

Or deploy it with `rhf-sqd-deploy`. The flow returns the best total energy, ECORE included. The
telemetry table artifact `rhf-sqd-telemetry` has one row per walker and trial: energy, subspace
dimension and the per-recovery-step trace. The SQD arrays of every pass are stored as `.npz`:

- in the S3 block `s3-sqd` if it exists;
- otherwise under `$SBD_LOCAL_STORAGE_DIR` (default `$PREFECT_HOME/storage`), in
  `sqd_data/<flow name>/<flow run name>/`.

### Input

`fcidump` is a **restricted, spatial-orbital** FCIDUMP of a closed-shell molecule, with all
orbitals active and `MS2=0`; ECORE is a constant term, added once to the energies. FCIDUMPs in a
UHF layout (`IUHF` other than 0, or `QCSC_INTEGRALS=SBD_UHF_INTERLEAVED`) and open shells are
refused before any integral is read. `data/` holds two examples: H2O and a stretched H6 chain,
in STO-3G.

### Parameters

The defaults are the source's.

| Parameter | Default | Meaning |
|---|---|---|
| `sqd_dim` | 1 000 000 | subspace dimension (about `sqrt(sqd_dim)` determinants, shared by both spins) |
| `n_recovery_steps` | 1 | self-consistent configuration-recovery passes per walker |
| `n_batches` | 1 | independent subspaces per pass (K-batch SQD, arXiv:2405.05068). The lowest energy is kept; the mean occupancies feed the next pass |
| `quantum_source` | `rhf-sqd-random` | name of a `QuantumSourceBlock`; a Block shared with another workflow can be named here |
| `random_seed` | 24 | base of each walker's seed, for random bits and for recovery and subsampling |
| `sampler.shots` | 100 000 | shots per walker (the source's default of its `sqd_options` variable) |
| `sampler.saved_samples`, `sampler.allow_pool_mismatch` | none, False | pools to diagonalize instead of sampling, and whether a pool of another reference is accepted; see [Diagonalizing a saved pool](#diagonalizing-a-saved-pool) |
| `circ_params` | `n_lucj_layers=2`, `ab_stride=4`, `ucj_optimize=True`, reset mitigation, SABRE settings | LUCJ and compilation |
| `de_params` | 4 walkers, 1 iteration, `randomization_factor=0.2`, `fxc=0.6`, `cr_prob=0.9` | differential evolution |
| `reference.ccsd_max_cycle` | 200 | CCSD cycle limit |
| `checkpoint_dir` | None | recovery checkpoints, one file per trial and walker; see [Checkpoints](#checkpoints) |
| `solver_block_ref` | `sbd_solver_job/sbd-rhf-solver` | must have `integrals="restricted"`; checked at the flow start |
| `allocation` | None | run every solve of a Slurm solver block as a step of one allocation, as in `uhf-sqd`; see [Solves in one Slurm allocation](../../docs/howto/howto_run_solvers_in_one_allocation_slurm.md) |

Unknown keys are rejected.

### Davidson settings

`create_blocks` uses the source's defaults: block 4, iteration 1, tolerance 1e-2,
`carryover_ratio` 0.1, `carryover_type` 0. **They are loose**, and with `carryover_type` 0 no
determinant is carried over. Pass tighter settings in `[solver]` when converged subspace energies
are needed, for example `block = 30`, `iteration = 60`, `tolerance = 1e-10`, and
`carryover_type = 1` to carry the high-weight determinants over.

### Sample pool (device sources)

With a source that runs circuits (`requires_circuit`), reset mitigation is applied as in the
source, including its fallback to the unmitigated shots when every shot is rejected; the
telemetry records `shot_retention_rate`, `reset_test_passed_shots` and
`reset_mitigation_fallback`. With the `random` source no pool is written and no reset mitigation
is applied.

Each device walker then saves its sample pool before any diagonalization: the shots kept after
reset mitigation, one row per shot, as `raw_samples_t<trial>_w<walker>_<uuid>.npz`. The
telemetry field `raw_samples_path` records where. A failed save is logged and does not stop the
run. The format is that of `uhf-sqd` and the source:

| Key | Content |
|---|---|
| `packed_bits` | `BitArray.array`, uint8 `(num_shots, ceil(2 norb / 8))` |
| `num_bits`, `num_shots` | int64 `[1]` |
| `ref_meta` | 1-element Unicode JSON, at least `<U2048` |

`ref_meta` has the keys `norb`, `nelec`, `fcidump_sha256` (of the FCIDUMP the reference was built
from), `reference_tag` (None) and `method` (`"rhf"`), as in `uhf-sqd`, and `bit_layout`,
`qiskit-bitarray-big-endian;meas[i]=q[i];jw:alpha=q[0:norb],beta=q[norb:2norb]`. The
bitstrings live in the MO basis of the RHF reference of that FCIDUMP.

### Diagonalizing a saved pool

`sampler.saved_samples` lists pools to diagonalize instead of sampling: `file://` URIs or local
paths, or keys of the `s3-sqd` block, one per walker (walkers past the end of the list use the
first). The walker then does not load `quantum_source`, and applies no reset mitigation. Before
any solve, the pool is checked:

- `num_bits` must be `2 x norb`.
- A pool with `ref_meta` must match the current run's norb, nelec, FCIDUMP sha256 and method;
  `sampler.allow_pool_mismatch` turns a mismatch into a warning. Another `bit_layout` always stops
  the run. A pool of `uhf-sqd` (`method="uhf"`) lives in a UHF basis and is refused.
- A pool without `ref_meta`, as the source wrote them, is accepted with a warning: only its bit
  count can be checked.

The walker records the pool it read as `saved_samples_path` in the telemetry.

### Checkpoints

With `checkpoint_dir`, each walker writes `ckpt_t<trial>_w<walker>.npz` after every recovery
step, and a later run that finds it continues with the next step. The design and the checks are
those of `uhf-sqd`:

- The file holds the whole loop state, the walker's random-generator state included, so a
  resumed run makes the same draws and reaches the same energies as an uninterrupted one. It also
  holds the occupancies of the best solve, which seed the next trial, so a walker whose steps were
  all completed before still hands them on.
- The file records what it belongs to, and a run with other values refuses it: the samples and how
  they were obtained, the Hamiltonian (FCIDUMP sha256, electron numbers), the walker's initial
  occupancies and carryover, `sqd_dim`, `n_batches`, the walker seed, and the solver block's
  Davidson and carryover settings and `user_args`. The initial occupancies and a device walker's
  LUCJ parameters are compared to 1e-6 (`rhf_sqd.checkpoint.APPROX_ATOL`). Where the solves run
  may change.
- A larger `n_recovery_steps` continues a finished run; a smaller one than the steps already
  completed is refused.
- A resumed device walker reads its samples from the pool its checkpoint names and does not sample
  again; a device walker whose checkpoint names no pool stops before it samples. The telemetry
  records `resumed_from_checkpoint`.
- An unreadable file is ignored with a warning. Each write goes through a temporary file of its own
  and an atomic rename.

## Differences from the source

The computation of the ported path is the source's. The only changes are these:

- **The noise of the randomized initial walkers has the pair symmetry of restricted t2**
  (`t2[i, j, a, b] == t2[j, i, b, a]`). The source added `factor * (u - 0.5)` for a uniform draw
  `u`; ffsim (0.0.85) refuses such amplitudes, so the source stops with more than one walker.
  Here `u` is symmetrized first. The draws and the rest of the expression are the source's.
- **Behaviour change: the first valid energy of a walker is accepted whatever its sign**, as in
  `uhf-sqd`. The source compared it with an initial 0.0, so for a positive total energy no walker
  was accepted and the flow returned 0.0. Later trials keep the source's rule.
- **Known issue kept from the source** (also in `sqd_de` and `uhf-sqd`): a walker that failed with
  a NaN energy in trial 0 keeps an all-NaN parameter row, which DE mutation can draw.
- **Closed shell only.** The source's RHF path used one determinant set for both spins without
  checking that `n_alpha == n_beta`; here an FCIDUMP with `MS2` other than 0 is refused.
- **Sampling goes through `QuantumSourceBlock`.** A random source draws the same bits as the
  source's `generate_bit_array_uniform` (same seed formula). Device compilation is the SABRE
  policy of `uhf-sqd`, with a layout search for each circuit (see `rhf_sqd.transpilation`).
- **Options are explicit flow parameters.** The source read the shots from the Prefect variable
  `sqd_options` and the CCSD cycle limit from `SEED_CCSD_MAX_CYCLE`; no environment variable is
  read except `SBD_LOCAL_STORAGE_DIR` for array storage.
- **The task runner is an explicit `ThreadPoolTaskRunner()`.** The source defaulted to Ray.
- **The reference is computed in every flow run.** The source persisted it as a Prefect result
  reused by input, which names the FCIDUMP by path.
- **Reset-mitigation telemetry** adds `reset_test_passed_shots` and `reset_mitigation_fallback`.
- **The sample pool has a reference record** (`ref_meta`), which the source's RHF path did not
  write, and saved pools are checked against it.
- **Saved pools** are selected by `sampler.saved_samples`, not by `quantum_source="saved"` with
  `options["saved_samples"]`.
- **Checkpoints** are enabled by `checkpoint_dir`, not `FE4S4_CKPT_DIR`, and differ as in
  `uhf-sqd`: the source restarted the walker's random generator from its seed and fed the best
  carryover to the next step, so a resumed source run drew other subspaces than an uninterrupted
  one; here a resumed run gives the uninterrupted run's energies. The source had no identity
  check, and sampled again on a resumed device run.
- **Not ported yet:** orbital optimization between trials (and the 1-RDMs as recovery seeds),
  shot batching, the error-aware layout and the other device options, the CISD seed and the HCI and recombination
  boosters, the initial orbital optimization and CC refresh, and the end-of-walker summary plot.

## Verification against the source

The port was checked against the unmodified source flow (RHF path, `riken_sqd_de`):

- **Systems.** H2O (STO-3G, 7 orbitals, 5 + 5 electrons) and a stretched H6 chain (STO-3G,
  6 orbitals, 3 + 3), with a random source.
- **Settings.**
  - D0: the source defaults.
  - D1: `sqd_dim=400`, `n_recovery_steps=2`, `n_batches=2`, two DE iterations, 10 000 shots,
    `carryover_type=1` with `carryover_ratio=0.5`.
  - T0: tight Davidson settings (block 30, iteration 60, tolerance 1e-10) in the full space.
- **Environment.** The source's third-party versions, one BLAS/OpenMP thread, one MPI rank, the
  same SBD revision for both drivers. The source's initial-walker noise symmetrized as above.

In all 12 runs (2 systems × 3 settings × 2 repetitions), these outputs are **identical bit for
bit**:

- flow energies;
- telemetry rows;
- every solver input and output: determinant files, the FCIDUMP integral records, energies,
  occupancies and carryover;
- stored SQD arrays;
- the reference integrals, t2 amplitudes and occupancies.

T0 matches FCI within 2e-12 Eh.

Saved pools and checkpoints were checked the same way, on both systems with the D1 settings and
a saved pool of 10 000 random shots without a reference record (as the source wrote them):

- the saved-pool run (`sampler.saved_samples`, the source's `quantum_source="saved"`) gives the
  outputs above bit for bit the same as the source;
- with `checkpoint_dir` they are the same as without;
- a run of one recovery step with checkpoints, continued to two steps, makes the same solves and
  reaches the same energy as a run of two steps.
