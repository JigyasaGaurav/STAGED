"""Prefix-batch sums used by the polish_horizon analysis."""

from __future__ import annotations

from src.analysis.polish_horizon import prefix_sums


def test_prefix_sums_keep_only_steps_below_horizon_per_point_seed():
    recs = [{"method": "a", "point": 0, "seed": s, "step": t, "w": 1.0 + t}
            for s in (1, 2) for t in range(5)]  # fmt: skip
    recs.append({"method": "b", "point": 0, "seed": 1, "step": 0, "w": 100.0})
    assert prefix_sums(recs, "a", 3, "w") == {(0, 1): 6.0, (0, 2): 6.0}  # 1 + 2 + 3
    assert prefix_sums(recs, "a", 5, "w")[(0, 1)] == 15.0
