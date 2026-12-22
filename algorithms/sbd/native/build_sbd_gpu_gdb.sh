#!/usr/bin/env bash
# Build the general-determinant-basis GPU solver diag-gpu_gdb_rhf from main_gdb.cc (sbd::gdb, RHF
# integrals; the SBD_BASIS=gdb path of the flow). Same compiler and flags as build_sbd_gpu.sh;
# writes only diag-gpu_gdb_rhf, so the TPB binaries are never touched.
#
# UHF=1 builds the unrestricted solver diag-gpu_gdb_uhf instead (adds -D_UHF, which selects the
# _UHF integrals; it reads the interleaved spin-orbital FCIDUMP and writes rdm2_aa/ab/bb.txt).
#
# SBD_DIR: an sbd checkout (default ./sbd). SBD_COMMIT (optional): refuse to build from another
# commit. patches/sbd-gdb-large.patch is applied to the checkout (idempotent): size_t determinant
# counts in MultGDBThrust::Init, 64-bit CrAn indices in the GPU kernels, point-to-point MPI
# transfers above INT_MAX elements in pieces, and a range check in redistribution_equal_bra_a, so
# that one rank can hold more than ~3.6e8 determinants; the GPU path also releases the host helper
# tables once they are on the device.
#
# CPU build of the same program (no CUDA; e.g. for the several-process tests):
#   CCFLAGS="-std=c++17 -mp -fast" OUTBIN=diag-cpu_gdb_rhf ./build_sbd_gpu_gdb.sh
#   UHF=1 CCFLAGS="-std=c++17 -mp -fast" OUTBIN=diag-cpu_gdb_uhf ./build_sbd_gpu_gdb.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

SBD_DIR="${SBD_DIR:-${SCRIPT_DIR}/sbd}"
CCCOM="${CCCOM:-mpic++}"
CCFLAGS="${CCFLAGS:--std=c++17 -mp -cuda -fast -gpu=mem:unified -DSBD_THRUST}"
SYSLIB="${SYSLIB:--lblas -llapack}"
if [ "${UHF:-0}" = "1" ]; then
    CCFLAGS="$CCFLAGS -D_UHF"
    OUTBIN="${OUTBIN:-diag-gpu_gdb_uhf}"
fi
OUTBIN="${OUTBIN:-diag-gpu_gdb_rhf}"

if ! command -v "$CCCOM" >/dev/null 2>&1; then
    echo "Compiler '$CCCOM' not found in PATH. Load nvhpc/26.5 + nvhpc-openmpi/26.5 first." >&2
    exit 1
fi
[ -d "$SBD_DIR/include/sbd/chemistry/gdb" ] || { echo "SBD_DIR has no gdb headers: $SBD_DIR" >&2; exit 1; }

HEAD="$(git -C "$SBD_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "sbd: $SBD_DIR @ $HEAD"
if [ -n "${SBD_COMMIT:-}" ] && [ "${HEAD#"$SBD_COMMIT"}" = "$HEAD" ]; then
    echo "sbd HEAD $HEAD is not SBD_COMMIT=$SBD_COMMIT" >&2
    exit 1
fi

# The opposite-spin 2-RDM sign fix (idempotent; already in upstream main since PR #98).
"$SCRIPT_DIR/patches/apply_rdm_patches.sh" "$SBD_DIR" "$SCRIPT_DIR/patches/sbd-rdm-opposite-spin-sign.patch"
# Large determinant counts per rank (idempotent; made against upstream main 58d50d1).
"$SCRIPT_DIR/patches/apply_rdm_patches.sh" "$SBD_DIR" "$SCRIPT_DIR/patches/sbd-gdb-large.patch"

rm -f "$SCRIPT_DIR"/main_gdb.o "$SCRIPT_DIR/$OUTBIN"
echo "$CCCOM $CCFLAGS -c main_gdb.cc -o main_gdb.o -I$SBD_DIR/include"
$CCCOM $CCFLAGS -c main_gdb.cc -o main_gdb.o -I"$SBD_DIR/include"
echo "$CCCOM $CCFLAGS $SYSLIB -o $OUTBIN main_gdb.o"
$CCCOM $CCFLAGS $SYSLIB -o "$OUTBIN" main_gdb.o
rm -f "$SCRIPT_DIR"/main_gdb.o

echo "Build completed: $SCRIPT_DIR/$OUTBIN (sbd $HEAD)"
md5sum "$SCRIPT_DIR/$OUTBIN" 2>/dev/null || true
