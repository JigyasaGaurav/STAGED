"""precond_compare (059): paired ratios across preconditioners, known answer."""

from __future__ import annotations

import pytest

from src.analysis.precond_compare import summarize


def _rec(seed, pc, mv, setup, wall):
    return {
        "problem": "p",
        "seed": seed,
        "precond": pc,
        "method": "independent",
        "matvecs": mv,
        "precond_setup_seconds": setup,
        "wall_seconds": wall,
        "true_rel_max": 1e-10,
    }


def test_ratios_and_best_other():
    recs = [
        _rec(1, "ic0", 100, 1.0, 1.0),
        _rec(1, "jacobi", 400, 0.0, 4.0),
        _rec(1, "amg", 50, 2.0, 1.0),
        _rec(2, "ic0", 100, 1.0, 3.0),
        _rec(2, "jacobi", 400, 0.0, 2.0),
        _rec(2, "amg", 50, 2.0, 6.0),
        {**_rec(1, "ic0", 1, 0, 0), "method": "coupled_b8"},
    ]
    rows = {r["other"]: r for r in summarize(recs, "ic0", 0.85)}
    assert rows["jacobi"]["matvec_ratio"]["mean"] == pytest.approx(0.25)
    assert rows["jacobi"]["total_ratio"]["min"] == pytest.approx(0.5)  # seed 1: 2 / 4
    assert rows["amg"]["total_ratio"]["max"] == pytest.approx(2 / 3)  # seed 1: 2 / 3
    # best other: seed 1 amg (3 s), seed 2 jacobi (2 s) -> ratios 2/3 and 2
    assert rows["best_other"]["best_is"] == ["amg", "jacobi"]
    assert rows["best_other"]["n_seeds_le_threshold"] == 1
