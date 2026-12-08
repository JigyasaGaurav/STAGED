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
