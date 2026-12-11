"""Correctness checks: rank-one formula, analytic path gains, PCG, interval containment,
and that certified selection agrees with the exact winner."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from src.acquisition.bounds import exact_scores, score_intervals
from src.acquisition.selectors import (
    select_adaptive,
    select_direct,
    select_fixed_budget,
    select_uniform,
)
from src.gp.model import GraphGPProblem, build_problem, laplacian
from src.solvers.pcg import BlockPCG, WorkCounter
from src.solvers.preconditioners import SSOR, Jacobi

JAC = {"kind": "jacobi"}


def path_problem() -> GraphGPProblem:
    W = sp.csr_matrix(np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float))
    A = (laplacian(W) + sp.identity(3)).tocsr()
    return GraphGPProblem(A, np.arange(3), np.arange(3), sigma2=1.0, lam_floor=1.0)


def small_problem(seed: int, kind: str = "grid", tau: float = 0.2) -> GraphGPProblem:
    graph = (
        {"kind": "grid", "side": 8, "weight_low": 0.5, "weight_high": 1.5}
        if kind == "grid"
        else {"kind": "knn", "n": 64, "k": 5, "lengthscale_factor": 1.0}
    )
    cfg = {
        "graph": graph,
        "gp": {"tau": tau, "sigma2": 0.5, "n_observed": 4},
        "pool": {"kind": "all"},
        "targets": {"kind": "region", "center": [0.3, 0.3], "radius": 0.4},
    }
    return build_problem(cfg, np.random.default_rng(seed))


def dense_scores(prob: GraphGPProblem) -> np.ndarray:
    C = np.linalg.inv(prob.A.toarray())
    return exact_scores(C[:, prob.candidates], prob.candidates, prob.targets, prob.sigma2)


def test_path_analytic_gains():
    g = dense_scores(path_problem())
    np.testing.assert_allclose(g, [15 / 52, 1 / 4, 15 / 52], rtol=0, atol=1e-14)


@pytest.mark.parametrize("seed", [0, 1])
def test_rank_one_update_matches_trace_reduction(seed):
    prob = small_problem(seed)
    C = np.linalg.inv(prob.A.toarray())
    g = dense_scores(prob)
    T = prob.targets
    for k, i in enumerate(prob.candidates[:10]):
        C_new = np.linalg.inv(prob.observe(int(i)).A.toarray())
        reduction = np.trace(C[np.ix_(T, T)]) - np.trace(C_new[np.ix_(T, T)])
        assert reduction == pytest.approx(g[k], rel=1e-10)


@pytest.mark.parametrize("precond", ["jacobi", "ssor"])
def test_block_pcg_converges(precond):
    prob = small_problem(3)
    M = Jacobi(prob.A) if precond == "jacobi" else SSOR(prob.A, 1.2)
    E = np.eye(prob.n)[:, prob.candidates]
    s = BlockPCG(prob.A, E, M, WorkCounter())
    s.step(np.arange(prob.candidates.size), 200)
    np.testing.assert_allclose(s.X, np.linalg.solve(prob.A.toarray(), E), atol=1e-9)


@pytest.mark.parametrize("diag_bound", ["quadratic", "radius"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_intervals_contain_exact_scores_every_iteration(seed, diag_bound):
    prob = small_problem(seed, kind="knn", tau=0.05)
    g = dense_scores(prob)
    cand = prob.candidates
    E = np.eye(prob.n)[:, cand]
    s = BlockPCG(prob.A, E, Jacobi(prob.A), WorkCounter())
    cols = np.arange(cand.size)
    for _ in range(60):
        s.step(cols, 1)
        AX, R = s.true_residual(cols, E)
        lo, hi = score_intervals(
            s.X, AX, R, cand, prob.targets, prob.A.diagonal(), prob.sigma2, prob.lam_floor,
            diag_bound,
        )  # fmt: skip
        tol = 1e-12 * max(1.0, g.max())
        assert np.all(lo <= g + tol) and np.all(g <= hi + tol)


ADAPTIVE = {
    "name": "adaptive", "chunk": 3, "max_iters": 500, "eps_abs": 0.0, "eps_rel": 1e-9,
    "precond": JAC,
}  # fmt: skip


@pytest.mark.parametrize("kind", ["grid", "knn"])
@pytest.mark.parametrize("seed", range(4))
def test_adaptive_picks_exact_winner(kind, seed):
    prob = small_problem(seed, kind=kind)
    ref, g = select_direct(prob, {"name": "direct", "ordering": "MMD_AT_PLUS_A", "batch": 64})
    sel = select_adaptive(prob, ADAPTIVE)
    assert sel.status in {"certified", "eps_certified"}
    chosen_g = g[np.flatnonzero(prob.candidates == sel.chosen)[0]]
    assert g.max() - chosen_g <= 1e-9 * g.max()
    if sel.status == "certified":
        assert sel.chosen == ref.chosen


def test_exact_tie_needs_eps_rule():
    prob = path_problem()  # nodes 0 and 2 tie exactly
    strict = select_adaptive(prob, {**ADAPTIVE, "eps_rel": 0.0, "max_iters": 30})
    assert strict.status == "cap_unresolved"
    loose = select_adaptive(prob, ADAPTIVE)
    assert loose.status == "eps_certified" and loose.chosen in (0, 2)


def test_uniform_and_fixed_budget_run():
    prob = small_problem(5)
    _, g = select_direct(prob, {"name": "direct", "ordering": "NATURAL", "batch": 16})
    u = select_uniform(prob, {"name": "u", "tol": 1e-8, "max_iters": 500, "precond": JAC})
    assert u.status == "converged"
    assert g[np.flatnonzero(prob.candidates == u.chosen)[0]] == pytest.approx(g.max(), rel=1e-6)
    f = select_fixed_budget(prob, {"name": "f", "iters": 5, "precond": JAC})
    assert f.work["matvecs"] == 5 * prob.candidates.size
