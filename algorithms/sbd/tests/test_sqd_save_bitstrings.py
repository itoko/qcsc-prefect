"""SQD_SAVE_BITSTRINGS=0 keeps the raw and recovered bitstrings out of the per-step sqd_data file."""

from __future__ import annotations

import pytest
from sbd import sqd
from test_gdb_uhf_walker import _props, run  # noqa: F401  (pytest fixture)


@pytest.mark.parametrize("flag", [None, "1", "0"])
def test_per_step_file_contents(run, monkeypatch, flag):  # noqa: F811
    saved = []
    monkeypatch.setattr(sqd, "save_ndarray", lambda **kw: saved.append(kw) or "mem://unused")
    if flag is None:
        monkeypatch.delenv("SQD_SAVE_BITSTRINGS", raising=False)
    else:
        monkeypatch.setenv("SQD_SAVE_BITSTRINGS", flag)
    out = run(_props("triplet"), 2)
    assert len(saved) == 2 and len(out["energies"]) == 2
    for kw in saved:
        assert ("raw_bitstrings" in kw) == (flag != "0")
        assert ("recovered_bitstrings" in kw) == (flag != "0")
        assert "avg_occupancy" in kw and "carryover" in kw
