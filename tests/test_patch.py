"""Local patch solves (024): known answer, Galerkin optimality vs PCG, certified agreement."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from src.acquisition.bounds import score_intervals
from src.acquisition.patch import (
    graph_balls,
    patch_warm_start,
    select_patch_adaptive,
    select_patch_oracle,
)
from src.acquisition.selectors import select_direct
from src.gp.model import laplacian
from src.solvers.pcg import BlockPCG, WorkCounter
from src.solvers.preconditioners import Jacobi
from tests.test_core import dense_scores, small_problem

CFG = {"name": "patch", "chunk": 2, "max_iters": 2000, "eps_abs": 0.0, "eps_rel": 0.0,
       "precond": {"kind": "jacobi"}, "diag_bound": "quadratic"}  # fmt: skip


def path4() -> sp.csr_matrix:
    W = sp.diags([np.ones(3), np.ones(3)], [-1, 1], shape=(4, 4)).tocsr()
    return (laplacian(W) + sp.identity(4)).tocsr()  # tau = 1


def test_path4_known_answer():
    A = path4()
    X0, stats = patch_warm_start(A, np.array([0]), radius=1)  # B = {0, 1}
    np.testing.assert_allclose(X0[:, 0], [3 / 5, 1 / 5, 0, 0], atol=1e-15)
    r = np.array([1.0, 0, 0, 0]) - A @ X0[:, 0]
    np.testing.assert_allclose(r, [0, 0, 1 / 5, 0], atol=1e-15)  # one outer layer only
    assert stats["ball_size_mean"] == 2


def test_balls_are_hop_distance_balls():
    A = path4()
    M = graph_balls(A, np.array([0, 2]), 1).toarray()
    np.testing.assert_array_equal(M[:, 0], [1, 1, 0, 0])
    np.testing.assert_array_equal(M[:, 1], [0, 1, 1, 1])


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_patch_error_never_above_pcg_at_equal_radius(k):
    """k Jacobi-PCG steps from zero stay in the k-ball; the patch is A-norm optimal there."""
    prob = small_problem(0, tau=0.2)
    A, cand = prob.A, prob.candidates[:12]
    S = np.linalg.inv(A.toarray())[:, cand]  # (n, m) exact columns
    X0, _ = patch_warm_start(A, cand, k)
    E = np.eye(prob.n)[:, cand]
    pcg = BlockPCG(A, E, Jacobi(A), WorkCounter())
    pcg.step(np.arange(cand.size), k)

    def a_err(X: np.ndarray) -> np.ndarray:
        D = S - X
        return np.einsum("ij,ij->j", D, A @ D)

    assert (np.abs(pcg.X)[graph_balls(A, cand, k).toarray() == 0] == 0).all()
    assert (a_err(X0) <= a_err(pcg.X) * (1 + 1e-10) + 1e-14).all()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_patch_intervals_contain_exact_and_pick_matches(seed):
    prob = small_problem(seed, kind="knn", tau=0.05)
    g = dense_scores(prob)
    for radius in (0, 1, 3):
        X0, _ = patch_warm_start(prob.A, prob.candidates, radius)
        E = np.eye(prob.n)[:, prob.candidates]
        R0 = E - prob.A @ X0
        lo, hi = score_intervals(X0, E - R0, R0, prob.candidates, prob.targets,
                                 prob.A.diagonal(), prob.sigma2, prob.lam_floor)  # fmt: skip
        assert (lo <= g * (1 + 1e-12)).all() and (g <= hi * (1 + 1e-12)).all()
        sel = select_patch_adaptive(prob, {**CFG, "patch_radius": radius})
        ref, _ = select_direct(prob, {"name": "d", "ordering": "COLAMD", "batch": 64})
        assert sel.status == "certified" and sel.chosen == ref.chosen


ORACLE = {"name": "oracle", "ordering": "COLAMD", "batch": 64, "diag_bound": "quadratic"}


def test_oracle_path4_known_answer():
    from src.gp.model import GraphGPProblem

    prob = GraphGPProblem(path4(), np.array([0]), np.arange(4), sigma2=1.0, lam_floor=1.0)
    sel = select_patch_oracle(prob, {**ORACLE, "patch_radius": 1})
    # e = s - x = (2, 4, 10, 5)/105, ||r|| = 1/5, lam = 1  ->  chi = (1/5) / (sqrt(145)/105)
    assert sel.extra["d_star_median"] == pytest.approx(np.sqrt(145) / 105, rel=1e-12)
    assert sel.extra["chi_median"] == pytest.approx(21 / np.sqrt(145), rel=1e-12)
    np.testing.assert_allclose(dense_scores(prob), [199 / 714], rtol=1e-13)
    assert sel.extra["intervals_contain_exact"]


@pytest.mark.parametrize("seed", [0, 1])
def test_oracle_intervals_nested_in_certified(seed):
    prob = small_problem(seed, kind="knn", tau=0.05)
    cand = prob.candidates
    X0, _ = patch_warm_start(prob.A, cand, 2)
    E = np.eye(prob.n)[:, cand]
    R0 = E - prob.A @ X0
    S = np.linalg.inv(prob.A.toarray())[:, cand]
    d_star = np.linalg.norm(S - X0, axis=0)
    args = (X0, E - R0, R0, cand, prob.targets, prob.A.diagonal(), prob.sigma2, prob.lam_floor)
    lo_c, hi_c = score_intervals(*args)
    lo_o, hi_o = score_intervals(*args, radius=d_star)
    assert (d_star <= np.linalg.norm(R0, axis=0) / prob.lam_floor * (1 + 1e-12)).all()  # chi >= 1
    assert (lo_o >= lo_c * (1 - 1e-12)).all() and (hi_o <= hi_c * (1 + 1e-12)).all()
    sel = select_patch_oracle(prob, {**ORACLE, "patch_radius": 2})
    assert sel.extra["intervals_contain_exact"] and sel.extra["chi_min"] >= 1 - 1e-12
    assert sel.extra["retired_oracle"] >= sel.extra["retired_certified"]
