"""Frontier analysis: eps-guarantee bound and per-method rows on a hand-made record set."""

import numpy as np

from src.analysis.frontier import eps_bound, method_rows

EPS = {"name": "cert_eps", "type": "adaptive", "eps_rel": 1e-2, "eps_abs": 0.0}
UNI = {"name": "uni", "type": "uniform_pcg"}
STRICT = {"name": "strict", "type": "adaptive", "eps_rel": 1e-9, "eps_abs": 0.0}


def _rec(method, status, regret, g_star, work, seed=0):
    return {"point": 0, "seed": seed, "step": 0, "method": method, "status": status,
            "regret": regret, "rel_regret": regret / g_star, "work_equiv": work}  # fmt: skip


def test_eps_bound_cases():
    assert eps_bound(_rec("cert_eps", "certified", 0.0, 2.0, 1), EPS) == 0.0
    assert eps_bound(_rec("cert_eps", "eps_certified", 0.01, 2.0, 1), EPS) == 1e-2
    assert eps_bound(_rec("cert_eps", "cap_unresolved", 0.01, 2.0, 1), EPS) == np.inf
    assert eps_bound(_rec("uni", "converged", 0.01, 2.0, 1), UNI) == np.inf
    # absolute part: eps_abs / g_b with g_b = g* - regret = 1.0
    cfg = {**EPS, "eps_abs": 0.5}
    assert np.isclose(eps_bound(_rec("cert_eps", "eps_certified", 1.0, 2.0, 1), cfg), 0.51)


def test_method_rows_ratios_and_violations():
    recs = []
    for s in range(3):
        recs.append(_rec("strict", "certified", 0.0, 1.0, 100.0, s))
        recs.append(_rec("cert_eps", "eps_certified", 0.005, 1.0, 50.0, s))
        recs.append(_rec("uni", "converged", 0.2 if s == 0 else 0.0, 1.0, 25.0, s))
    # one eps pick that breaks its guarantee (rel regret 0.05 > eps 0.01) must be counted
    recs.append(_rec("cert_eps", "eps_certified", 0.05, 1.0, 50.0, 9))
    recs.append(_rec("strict", "certified", 0.0, 1.0, 100.0, 9))
    rows = method_rows(recs, [], [STRICT, EPS, UNI], [], "strict", 1e-12, 200,
                       np.random.default_rng(0))  # fmt: skip
    by = {r["method"]: r for r in rows if r["group"] == "all"}
    assert np.isclose(by["cert_eps"]["work_ratio"], 0.5)
    assert np.isclose(by["uni"]["work_ratio"], 0.25)
    assert by["cert_eps"]["bound_violations"] == 1
    assert by["strict"]["bound_violations"] == 0
    assert np.isclose(by["uni"]["wrong_rate"], 1 / 3)
    assert np.isclose(by["uni"]["rel_regret_max"], 0.2)


def test_own_path_bound_violations():
    rec = _rec("cert_eps", "eps_certified", 0.0, 1.0, 50.0)
    strict = _rec("strict", "certified", 0.0, 1.0, 100.0)
    path = {"point": 0, "seed": 0, "method": "cert_eps", "shortfall": [0.0, 0.02],
            "ref_cum_values": [1.0, 2.0], "status": ["eps_certified", "certified"],
            "own_rel_regret": [5e-3, 1e-3]}  # step 1 claims certified but lost 1e-3  # fmt: skip
    rows = method_rows([rec, strict], [path], [STRICT, EPS], [], "strict", 1e-12, 50,
                       np.random.default_rng(0))  # fmt: skip
    row = next(r for r in rows if r["method"] == "cert_eps")
    assert row["path_bound_violations"] == 1
    assert np.isclose(row["path_shortfall_max"], 0.01)


def test_group_named_all_does_not_collide():
    recs = [{**_rec("strict", "certified", 0.0, 1.0, 10.0, s), "targets.kind": k, "point": p}
            for p, k in enumerate(["all", "region"]) for s in range(2)]  # fmt: skip
    rows = method_rows(recs, [], [STRICT], ["targets.kind"], "strict", 1e-12, 50,
                       np.random.default_rng(0))  # fmt: skip
    assert [r["n"] for r in rows] == [4, 2, 2]
    assert rows[0]["group"] == "all" and rows[1]["group"] == {"targets.kind": "all"}
