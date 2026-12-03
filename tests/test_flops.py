"""Flop model used to put PCG and Woodbury batches on one scale."""

from __future__ import annotations

import math

from src.analysis.flops import add_flops, step_flops


def test_step_flops_models():
    pcg = {"n": 10, "nnz": 50, "work_equiv": 3.0, "matvecs": 2}
    assert step_flops(pcg, 11.0) == 2 * 50 * 3 + 11 * 10 * 2
    warm = {**pcg, "warm": True, "n_candidates": 4}
    assert step_flops(warm, 11.0) == step_flops(pcg, 11.0) + 4 * 10 * 5
    assert step_flops({"chol_flops": 7.0, "work_equiv": 0.0}, 11.0) == 7.0
    assert math.isnan(step_flops({"n": 10, "work_equiv": 0.0}, 11.0))
    assert add_flops([pcg], 0.0)[0]["flops"] == 300.0
