"""sweep_slopes: per-key means and exact log-log slope recovery."""

from __future__ import annotations

import numpy as np

from src.analysis.sweep_slopes import loglog_slope, mean_by_key


def test_loglog_slope_recovers_power():
    x = np.array([11.0, 15.0, 23.0, 31.0])
    assert np.isclose(loglog_slope(x, 3.0 * x**0.9), 0.9)


def test_mean_by_key_work_per_candidate():
    recs = [
        {"method": "a", "graph.side": 4, "work_equiv": 40.0, "n_candidates": 4},
        {"method": "a", "graph.side": 4, "work_equiv": 80.0, "n_candidates": 4},
        {"method": "b", "graph.side": 4, "work_equiv": 8.0, "n_candidates": 4},
    ]
    m = mean_by_key(recs, "graph.side", "work_per_candidate", ["a"])
    assert m == {"a": {4.0: 15.0}}
