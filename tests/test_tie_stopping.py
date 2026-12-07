"""072 tie stopping: gradient from vectors, sparse edge recovery, and the selector's tie rule."""

import numpy as np
import scipy.sparse as sp

from src.acquisition.edge_sensitivity import (
    gradient_from_vectors,
    precision,
    score_and_gradient,
    sparse_edges,
)
from src.acquisition.selectors import gap_gradient_l1, select_adaptive
from src.gp.model import GraphGPProblem
from src.solvers.pcg import WorkCounter
from src.solvers.preconditioners import build_preconditioner


def _random_problem(seed: int = 0, m: int = 30):
    rng = np.random.default_rng(seed)
    pts = rng.random((m, 2))
    D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    W = np.where((D < 0.35) & (D > 0), np.exp(-(D**2) / 0.05), 0.0)
    W = np.triu(W, 1)
    u, v = np.nonzero(W)
    w = W[u, v]
    s, tau, s2 = 0.5, 0.01, 0.3
    obs = np.array([0, 5, 9])
    A = precision(m, u, v, w, s, tau, obs, s2)
    T = np.arange(10, 20)
    P = np.setdiff1d(np.arange(m), np.concatenate([obs, T]))
    return A, u, v, s * w, T, P, s2, s * tau


def test_gradient_from_vectors_matches_dense():
    A, u, v, a, T, P, s2, _ = _random_problem()
    C = np.linalg.inv(A)
    i = int(P[3])
    x = C[:, i]
    wx = np.zeros_like(x)
    wx[T] = x[T]
    g1, h1 = gradient_from_vectors(x, C @ wx, i, T, s2, u, v, a)
    g0, h0 = score_and_gradient(C, i, T, s2, u, v, a)
    assert abs(g1 - g0) < 1e-12 and np.allclose(h1, h0, rtol=1e-10, atol=1e-14)


def test_sparse_edges_recovers_coefficients():
    A, u, v, a, *_ = _random_problem()
    us, vs, as_ = sparse_edges(sp.csr_matrix(A))
    order0 = np.lexsort((v, u))
    order1 = np.lexsort((vs, us))
    assert np.array_equal(u[order0], us[order1]) and np.array_equal(v[order0], vs[order1])
    assert np.allclose(a[order0], as_[order1])


def test_gap_gradient_l1_with_exact_columns():
    A, u, v, a, T, P, s2, lam = _random_problem(1)
    C = np.linalg.inv(A)
    b, r = int(P[0]), int(P[1])
    prob = GraphGPProblem(sp.csr_matrix(A), P, T, s2, lam)
    M = build_preconditioner({"kind": "jacobi"}, prob.A)
    cfg = {"max_iters": 1000, "tie_adjoint_tol": 1e-12}
    got = gap_gradient_l1(prob, C[:, [b, r]], np.array([b, r]), M, WorkCounter(), cfg)
    _, hb = score_and_gradient(C, b, T, s2, u, v, a)
    _, hr = score_and_gradient(C, r, T, s2, u, v, a)
    assert abs(got - np.abs(hb - hr).sum()) <= 1e-8 * np.abs(hb - hr).sum()


def test_tie_rule_off_matches_strict_and_huge_tol_stops_early():
    A, u, v, a, T, P, s2, lam = _random_problem(2)
    prob = GraphGPProblem(sp.csr_matrix(A), P, T, s2, lam)
    base = {"name": "a", "chunk": 2, "max_iters": 2000, "eps_abs": 0.0, "eps_rel": 1e-12,
            "precond": {"kind": "jacobi"}}  # fmt: skip
    strict = select_adaptive(prob, base)
    off = select_adaptive(prob, {**base, "tie_eps_w": 0.0})
    assert strict.chosen == off.chosen and strict.work == off.work and off.extra["tie_evals"] == 0
    big = select_adaptive(prob, {**base, "tie_eps_w": 1e6, "tie_max_contenders": 10**6})
    assert big.status == "tie_certified" and big.work["matvecs"] <= strict.work["matvecs"]
    assert big.extra["tie_matvecs"] > 0
