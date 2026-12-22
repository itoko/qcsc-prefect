#!/bin/bash -l
# ROQUO: build diag-gpu_gdb_rhf on a GPU compute node (aarch64). Submit from the worktree's
# algorithms/sbd/native directory:  sbatch build_sbd_gpu_gdb.sbatch
# (the unrestricted diag-gpu_gdb_uhf:  sbatch --export=ALL,UHF=1 build_sbd_gpu_gdb.sbatch)
#SBATCH --account=qc-prj-other02
#SBATCH --partition=roquo
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=36
#SBATCH --time=00:30:00
#SBATCH --job-name=sbd-gdb-build
#SBATCH --output=build_gdb.%j.out
#SBATCH --error=build_gdb.%j.err

set -euo pipefail
case "${SLURM_JOB_PARTITION:-}" in
  *large*) echo "Refusing large partition." >&2; exit 2;;
esac

module load nvhpc/26.5
module load nvhpc-openmpi/26.5

cd "${SLURM_SUBMIT_DIR}"
./build_sbd_gpu_gdb.sh

echo "=== result ==="
if [ "${UHF:-0}" = "1" ]; then file diag-gpu_gdb_uhf; else file diag-gpu_gdb_rhf; fi
