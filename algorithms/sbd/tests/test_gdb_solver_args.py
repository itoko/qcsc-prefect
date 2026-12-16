"""solver_job argument list of the general-determinant-basis solver (ranks, cpu_subspace)."""

from __future__ import annotations

import pytest

from sbd import solver_job


def _args(**kw):
    job = solver_job.SBDSolverJob(root_dir="/tmp/unused", basis="gdb", **kw)
    return solver_job._build_solver_args(job)


def test_default_is_one_rank_without_cpu_subspace():
    args = _args()
    assert args[args.index("--b_comm_size") + 1] == "1"
    assert args[args.index("--t_comm_size") + 1] == "1"
    assert "--cpu_subspace" not in args


def test_ranks_and_cpu_subspace_are_passed():
    args = _args(gdb_ranks=4, cpu_subspace=1, user_args=["--determinant_distribution", "input"])
    assert args[args.index("--b_comm_size") + 1] == "4"
    assert args[args.index("--cpu_subspace") + 1] == "1"
    assert args[-2:] == ["--determinant_distribution", "input"]


@pytest.mark.parametrize("bad", [dict(gdb_ranks=0), dict(cpu_subspace=2)])
def test_bad_values_are_rejected(bad):
    with pytest.raises(Exception):
        solver_job.SBDSolverJob(root_dir="/tmp/unused", basis="gdb", **bad)
