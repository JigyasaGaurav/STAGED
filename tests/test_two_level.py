"""Two-level patch warm start (028): exactness, Galerkin properties, certified agreement."""

from __future__ import annotations

import numpy as np
import pytest

from src.acquisition.patch import patch_warm_start, select_patch_oracle
from src.acquisition.selectors import select_direct
from src.acquisition.two_level import CoarseSpace, select_two_level_patch, two_level_warm_start
from tests.test_core import small_problem

CFG = {"name": "two", "chunk": 2, "max_iters": 2000, "eps_abs": 0.0, "eps_rel": 0.0,
       "precond": {"kind": "jacobi"}, "diag_bound": "quadratic", "patch_radius": 1}  # fmt: skip
SA = {"kind": "sa", "levels": 1, "smooth": True}


def _a_err(A, S: np.ndarray, X: np.ndarray) -> np.ndarray:
    D = S - X  # (n, m)
    return np.einsum("ij,ij->j", D, A @ D)


@pytest.mark.parametrize("order", ["c", "lc", "clc"])
def test_identity_coarse_space_gives_exact_columns(order):
    prob = small_problem(0, tau=0.2)
    cand = prob.candidates
    X, R, _ = two_level_warm_start(
        prob.A, cand, {**CFG, "order": order, "coarse": {"kind": "identity"}}
    )
    S = np.linalg.inv(prob.A.toarray())[:, cand]
    np.testing.assert_allclose(X, S, atol=1e-12)
    assert np.abs(R).max() < 1e-12


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_coarse_step_is_galerkin(seed):
    """Final coarse step: P^T r = 0 and A-norm error never above the one-level patch."""
    prob = small_problem(seed, kind="knn", tau=0.05)
    A, cand = prob.A, prob.candidates
    S = np.linalg.inv(A.toarray())[:, cand]
    X1, _ = patch_warm_start(A, cand, 1)
    # pyamg estimates rho(D^-1 A) for the prolongator smoother from a random start vector,
    # so P is reproducible only under a fixed numpy seed (runs seed numpy at start).
    np.random.seed(seed)
    X2, R2, st = two_level_warm_start(A, cand, {**CFG, "order": "lc", "coarse": SA})
    np.random.seed(seed)
    P = CoarseSpace(A, SA).P
    assert 1 < st["n_coarse"] < prob.n
    assert np.abs(P.T @ R2).max() < 1e-10 * np.abs(R2).max()
    assert (_a_err(A, S, X2) <= _a_err(A, S, X1) * (1 + 1e-10) + 1e-14).all()
    _, _, st3 = two_level_warm_start(
        A, cand, {**CFG, "order": "clc", "coarse": {**SA, "smooth": False}}
    )
    expect = 2 * st3["coarse_equiv_per_col"] * cand.size  # two coarse steps
    assert st3["coarse_matvec_equiv"] == pytest.approx(expect)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("order", ["lc", "clc"])
def test_two_level_selection_certified_and_exact(seed, order):
    prob = small_problem(seed, kind="knn", tau=0.05)
    sel = select_two_level_patch(prob, {**CFG, "order": order, "coarse": SA})
    ref, _ = select_direct(prob, {"name": "d", "ordering": "COLAMD", "batch": 64})
    assert sel.status == "certified" and sel.chosen == ref.chosen


def test_two_level_oracle_contains_exact():
    prob = small_problem(0, kind="knn", tau=0.05)
    cfg = {"name": "o", "ordering": "COLAMD", "batch": 64, "diag_bound": "quadratic",
           "patch_radius": 1, "order": "lc", "coarse": SA}  # fmt: skip
    sel = select_patch_oracle(prob, cfg)
    assert sel.extra["intervals_contain_exact"] and sel.extra["chi_min"] >= 1 - 1e-12
