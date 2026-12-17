"""079: station splits (random as in 043, contiguous region gap, matched scattered control)."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.splits import station_split


def test_random_mode_matches_043_permutation() -> None:
    pts = np.random.default_rng(0).random((30, 2)) * 100
    T, Ob, P, info = station_split(np.random.default_rng(7), pts, {"n_targets": 5, "n_existing": 4})
    perm = np.random.default_rng(7).permutation(30)
    assert T.tolist() == sorted(perm[:5]) and Ob.tolist() == sorted(perm[5:9])
    assert P.tolist() == sorted(perm[9:]) and info == {}


def test_region_on_a_line_known_answer() -> None:
    # stations at x = 0, 10, ..., 90 km; region of 4 nearest the center, buffer 15 km
    pts = np.column_stack([np.arange(10) * 10.0, np.zeros(10)])
    sc = {"mode": "region", "n_targets": 2, "n_region": 4, "buffer_km": 15.0}
    rng = np.random.default_rng(1)
    T, Ob, P, info = station_split(rng, pts, sc)
    c = info["center"]
    region = set(np.argsort(np.abs(pts[:, 0] - pts[c, 0]), kind="stable")[:4].tolist())
    assert set(T) | set(P) == region and not set(T) & set(P) and T.size == 2
    lo, hi = min(region), max(region)
    hidden = {i for i in range(10) if i not in region and min(abs(i - lo), abs(i - hi)) == 1}
    assert set(Ob) == set(range(10)) - region - hidden and info["n_hidden"] == len(hidden)
    assert info["n_obs0"] == Ob.size and info["n_pool"] == P.size == 2


def test_scattered_matches_region_counts() -> None:
    pts = np.random.default_rng(3).random((60, 2)) * 300
    base = {"n_targets": 8, "n_region": 25, "buffer_km": 25.0}
    for seed in range(5):
        Tr, Or, Pr, ir = station_split(np.random.default_rng(seed), pts, {**base, "mode": "region"})
        Ts, Os, Ps, is_ = station_split(
            np.random.default_rng(seed), pts, {**base, "mode": "scattered"}
        )
        assert (Ts.size, Os.size, Ps.size) == (Tr.size, Or.size, Pr.size)
        assert ir["center"] == is_["center"]
        allv = np.concatenate([Ts, Os, Ps])
        assert np.unique(allv).size == allv.size  # disjoint


def test_bad_mode_raises() -> None:
    with pytest.raises(ValueError):
        station_split(
            np.random.default_rng(0), np.zeros((5, 2)), {"mode": "x", "n_targets": 1, "n_region": 3}
        )


def test_split_gap_summary_known_edge(tmp_path) -> None:
    # two splits: greedy 8 vs random mean 10 (edge 0.2) and greedy 9 vs 10 (edge 0.1) -> mean 0.15
    import json

    from src.analysis.split_gap_summary import summarize

    rows = []
    for seed, g in ((1, 8.0), (2, 9.0)):
        geo = {"n_pool": 30, "n_obs0": 70, "n_hidden": 2, "radius_km": 300.0}
        rows.append({"tau": 0.1, "seed": seed, "design": "base", "budget": 0, "rep": -1,
                     "mse_test": 12.0, "mse_train": 12.0, "pred_mse": 11.0, **geo})  # fmt: skip
        rows.append({"tau": 0.1, "seed": seed, "design": "greedy", "budget": 10, "rep": -1,
                     "mse_test": g, "mse_train": g, "pred_mse": 9.0, **geo})  # fmt: skip
        for rep, v in enumerate((9.0, 11.0)):
            rows.append({"tau": 0.1, "seed": seed, "design": "random", "budget": 10, "rep": rep,
                         "mse_test": v, "mse_train": v, "pred_mse": 10.0, **geo})  # fmt: skip
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    res = summarize({"runs": [{"label": "x", "run_dir": str(tmp_path), "tau": 0.1}]})
    assert len(res) == 1 and np.isclose(res[0]["edge_mean"], 0.15)
    assert res[0]["frac_greedy_wins"] == 1.0 and res[0]["n_pool"] == 30
    lo, hi = res[0]["edge_t95"]
    assert lo < 0.15 < hi
