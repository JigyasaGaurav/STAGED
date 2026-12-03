"""Paired-ratio analysis: pairing by instance and geometric-mean CI."""

from __future__ import annotations

import numpy as np

from src.analysis.compare import geo_mean_ci, paired_ratios, sum_over_steps


def _rec(method, point, seed, work, tau):
    return {"method": method, "point": point, "seed": seed, "step": 0, "work_equiv": work,
            "gp.tau": tau, "status": "certified", "is_best": True}  # fmt: skip


def test_pairs_only_shared_instances_and_groups_by_sweep_key():
    recs = [_rec("a", 0, 1, 50, 0.1), _rec("b", 0, 1, 100, 0.1), _rec("a", 1, 1, 30, 1.0),
            _rec("b", 1, 1, 60, 1.0), _rec("a", 2, 1, 10, 1.0)]  # fmt: skip
    g = paired_ratios(recs, "a", "b", "work_equiv", ["gp.tau"])
    assert sorted(g) == [(0.1,), (1.0,)]
    assert [x[0] for x in g[(1.0,)]] == [0.5]


def test_geo_mean_ci_brackets_constant_ratio():
    gm, lo, hi = geo_mean_ci(np.full(10, 0.8), 200, np.random.default_rng(0))
    assert np.isclose(gm, 0.8) and np.isclose(lo, 0.8) and np.isclose(hi, 0.8)


def test_sum_over_steps_totals_a_batch():
    recs = [{**_rec("a", 0, 1, w, 0.1), "step": s} for s, w in enumerate([10, 5, 5])]
    recs[1]["is_best"] = False
    (agg,) = sum_over_steps(recs, "work_equiv")
    assert agg["work_equiv"] == 20 and agg["n_steps"] == 3 and agg["step"] == -1
    assert agg["status"] == "certified" and not agg["is_best"]
