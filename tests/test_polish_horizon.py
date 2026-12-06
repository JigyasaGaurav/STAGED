"""Prefix-batch sums used by the polish_horizon analysis."""

from __future__ import annotations

from src.analysis.polish_horizon import prefix_sums


def test_prefix_sums_keep_only_steps_below_horizon_per_point_seed():
    recs = [{"method": "a", "point": 0, "seed": s, "step": t, "w": 1.0 + t}
            for s in (1, 2) for t in range(5)]  # fmt: skip
    recs.append({"method": "b", "point": 0, "seed": 1, "step": 0, "w": 100.0})
    assert prefix_sums(recs, "a", 3, "w") == {(0, 1): 6.0, (0, 2): 6.0}  # 1 + 2 + 3
    assert prefix_sums(recs, "a", 5, "w")[(0, 1)] == 15.0


def test_cold_equalized_wall_uses_median_of_identical_cold_steps_plus_polish():
    from src.analysis.polish_horizon import add_cold_equalized_wall

    recs = [
        {"method": "p", "point": 0, "seed": 1, "step": 0, "wall_seconds": 10.0},
        {"method": "a1", "point": 0, "seed": 1, "step": 0, "wall_seconds": 6.0},
        {"method": "a2", "point": 0, "seed": 1, "step": 0, "wall_seconds": 8.0},
        {"method": "f", "point": 0, "seed": 1, "step": 0, "wall_seconds": 20.0,
         "polish_seconds": 3.0},
        {"method": "p", "point": 0, "seed": 1, "step": 1, "wall_seconds": 1.5},
    ]  # fmt: skip
    eq = {(r["method"], r["step"]): r["wall_eq_seconds"]
          for r in add_cold_equalized_wall(recs, "p", "f", "a")}  # fmt: skip
    assert eq[("p", 0)] == eq[("a1", 0)] == eq[("a2", 0)] == 8.0  # median of 10, 6, 8
    assert eq[("f", 0)] == 11.0 and eq[("p", 1)] == 1.5
    recs[2] = {**recs[2], "step": 1, "polish_seconds": 2.0}  # a2 polished at step 1
    eq = {(r["method"], r["step"]): r["wall_eq_seconds"]
          for r in add_cold_equalized_wall(recs, "p", "f", "a")}  # fmt: skip
    assert eq[("f", 0)] == 8.0 + 2.0  # median(10, 6) = 8 cold + the adaptive polish wall
