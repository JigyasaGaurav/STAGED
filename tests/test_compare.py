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


def test_steps_filter_keeps_only_listed_steps(tmp_path):
    import json

    from src.analysis.compare import run

    work = [{"a": 10, "b": 40}, {"a": 5, "b": 1}]  # step 0 ratio 0.25, step 1 ratio 5
    recs = [{**_rec(m, 0, 1, w, 0.1), "step": s} for s, d in enumerate(work) for m, w in d.items()]
    (tmp_path / "cfg.json").write_text(json.dumps({"sweep": None}))
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    run({"run_dirs": [str(tmp_path)], "method_a": "a", "method_b": "b", "steps": [0]}, None)
    out = json.loads((tmp_path / "compare_a_vs_b_step0.json").read_text())
    assert out["overall"]["n"] == 1 and np.isclose(out["overall"]["geo_mean_ratio"], 0.25)
