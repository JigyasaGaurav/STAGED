"""Paired ratios in the ordering summary (029)."""

from __future__ import annotations

import numpy as np

from src.analysis.ordering_summary import collect_dir


def _rec(seed: int, method: str, nnz: float) -> dict:
    return {"seed": seed, "method": method, "n": 10, "is_best": True, "chol_nnz": nnz,
            "chol_factor_flops": 2 * nnz, "factor_seconds": 1.0, "solves": 3}  # fmt: skip


def test_ratios_are_paired_per_seed_before_averaging() -> None:
    recs = [_rec(1, "mmd", 1.0), _rec(1, "nd", 2.0), _rec(2, "mmd", 10.0), _rec(2, "nd", 10.0)]
    s = collect_dir(recs, ["mmd"])
    assert np.isclose(s["nd/mmd.chol_nnz"][0], 1.5)  # mean of 2 and 1, not 12/11
    assert np.isclose(s["nd.chol_nnz"][0], 6.0) and s["n_seeds"] == 2
    assert "mmd/mmd.chol_nnz" not in s


def test_direct_flops_adds_two_triangular_solves_per_candidate() -> None:
    # known answer: factor 2 * 30 = 60, plus 3 solves of (4 * 30 - 2 * 10) = 100 each -> 360
    s = collect_dir([_rec(1, "nd", 30.0)], [])
    assert np.isclose(s["nd.direct_flops"][0], 360.0)
