"""Orbit certificates: exact symmetry checks, equal scores in an orbit, known 4-path answer."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from src.acquisition.orbits import is_symmetry, orbits, select_orbit
from src.acquisition.selectors import select_adaptive
from src.experiments.orbit_ties import make_instance, precision, reference
from src.gp.model import GraphGPProblem

STRICT = {"name": "s", "type": "adaptive", "chunk": 1, "max_iters": 200, "eps_abs": 0.0,
          "eps_rel": 0.0, "precond": {"kind": "jacobi"}, "fp_safe": True}  # fmt: skip


def four_path() -> tuple[GraphGPProblem, np.ndarray]:
    """Unit path 0-1-2-3, tau = sigma2 = 1, no observations, R = I, all candidates."""
    A = precision(4, np.arange(3), np.arange(1, 4), np.ones(3), 1.0, np.zeros(0, int), 1.0)
    return GraphGPProblem(A, np.arange(4), np.arange(4), 1.0, 1.0), np.array([3, 2, 1, 0])


def test_four_path_known_scores_and_orbits():
    prob, mirror = four_path()
    g = reference(prob)
    a, b = float(Fraction(199, 714)), float(Fraction(145, 651))
    assert np.allclose(g, [a, b, b, a])
    assert is_symmetry(prob.A, mirror, prob.targets, prob.candidates)
    assert [o.tolist() for o in orbits(prob.candidates, [mirror])] == [[0, 3], [1, 2]]


def test_strict_cannot_certify_tie_but_orbit_can():
    prob, mirror = four_path()
    strict = select_adaptive(prob, STRICT)
    sel, info = select_orbit(prob, {"name": "o", "inner": STRICT}, [mirror])
    assert strict.status != "certified"
    assert sel.status == "certified" and sel.chosen == 0 and info["winner_orbit_size"] == 2


def test_symmetry_verified_on_instances_and_rejected_under_perturbation():
    rng = np.random.default_rng(3407)
    base = {
        "kind": "mirror_grid",
        "side": 6,
        "taus": [1.0, 0.1],
        "n_obs_pairs": 2,
        "pool_orbits": 6,
    }
    for perturb, expect in (("none", True), ("asym_obs", False), ("asym_weight", False)):
        prob, mirror, _ = make_instance(rng, {**base, "perturb": perturb})
        assert is_symmetry(prob.A, mirror, prob.targets, prob.candidates) == expect
        if expect:
            g = reference(prob)
            pos = {c: k for k, c in enumerate(prob.candidates)}
            for c in prob.candidates:
                assert abs(g[pos[c]] - g[pos[mirror[c]]]) <= 1e-13 * g.max()


def test_orbit_summary_counts_false_unique_claims():
    from src.analysis.orbit_summary import summarize_orbits

    base = {
        "family": "f",
        "seed": 1,
        "instance": 0,
        "max_set_size": 2,
        "is_best": True,
        "perturb": "none",
    }
    recs = [
        {**base, "method": "plain", "status": "certified", "work_equiv": 10.0},
        {
            **base,
            "method": "orb",
            "status": "certified",
            "work_equiv": 5.0,
            "n_orbits": 3,
            "n_verified": 1,
        },
    ]
    res = summarize_orbits(recs, "orb", "plain")
    rows = {r["method"]: r for r in res["rows"]}
    assert rows["plain"]["false_unique"] == 1 and rows["orb"]["false_unique"] == 0
    assert np.isclose(res["paired_work_ratio"]["by_family"]["f"]["geo_mean"], 0.5)
