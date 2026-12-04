"""Cost model of the pool-size crossover: exact recovery on synthetic linear data."""

from __future__ import annotations

import numpy as np

from src.analysis.crossover import (
    batch_points,
    break_even,
    fit_affine,
    fit_group,
    fit_slope_through,
    power_law,
)


def test_fit_affine_and_slope_recover_exact_lines():
    p = np.array([16.0, 64.0, 256.0, 1024.0])
    a, c = fit_affine(p, 0.1 + 0.02 * p)
    assert np.isclose(a, 0.1) and np.isclose(c, 0.02)
    assert np.isclose(fit_slope_through(p, 2.0 + 0.01 * p, 2.0), 0.01)


def test_break_even_and_group_fit():
    pts = [
        {"p": p, "T_a": 0.1 + 0.02 * p, "T_b": 2.0 + 0.01 * p, "F_b": 2.0}
        for p in (16, 64, 256, 1024)
    ]
    m = fit_group(pts)
    assert np.isclose(m["p_star"], (2.0 - 0.1) / 0.01)  # 190
    assert break_even(0.0, 0.01, 1.0, 0.02) == float("inf")


def test_power_law_and_batch_points():
    k, e = power_law(np.array([1e3, 1e4]), 3.0 * np.array([1e3, 1e4]) ** 1.5)
    assert np.isclose(k, 3.0) and np.isclose(e, 1.5)
    recs = [
        {
            "point": 0,
            "seed": 1,
            "n": 8,
            "step": s,
            "method": m,
            "n_candidates": 5 - s,
            "wall_seconds": w,
            **({"factor_seconds": 1.0} if (m == "b" and s == 0) else {}),
        }
        for s in (0, 1)
        for m, w in (("a", 0.5), ("b", 2.0))
    ]
    (row,) = batch_points(recs, 1.0, "a", "b")
    assert row["p"] == 5 and row["T_a"] == 1.0 and row["T_b"] == 4.0 and row["F_b"] == 1.0
