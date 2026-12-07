"""068: adjoint edge-weight gradient of greedy scores (Codex 12-07c known answer, finite diff)."""

from __future__ import annotations

import numpy as np

from src.acquisition.edge_sensitivity import (
    edge_list,
    greedy_set,
    precision,
    score_and_gradient,
    variance_reduction,
)
from src.acquisition.failure import objective_dense


def _two_node(w: float) -> np.ndarray:
    # A(w) = [[2 + w, -w], [-w, 1 + w]]: one edge of weight w plus a fixed diagonal (2, 1)
    return np.array([[2.0 + w, -w], [-w, 1.0 + w]])


def test_two_node_known_answer():
    # s = sigma2 = 1, all targets: g = (1/7, 1/4), dg/dw = (1/245, -3/40) at w = 1
    C = np.linalg.inv(_two_node(1.0))
    u, v, a = np.array([0]), np.array([1]), np.array([1.0])
    T = np.array([0, 1])
    g1, h1 = score_and_gradient(C, 0, T, 1.0, u, v, a)
    g2, h2 = score_and_gradient(C, 1, T, 1.0, u, v, a)
    assert np.isclose(g1, 1 / 7) and np.isclose(g2, 1 / 4)
    assert np.isclose(h1[0], 1 / 245) and np.isclose(h2[0], -3 / 40)
    # exact gap at w = 1.1 is 541/2226 - 281/1961; first order predicts 3/28 - 0.1 * 31/392
    C2 = np.linalg.inv(_two_node(1.1))
    gap = (
        score_and_gradient(C2, 1, T, 1.0, u, v, a)[0]
        - score_and_gradient(C2, 0, T, 1.0, u, v, a)[0]
    )
    assert np.isclose(gap, 541 / 2226 - 281 / 1961)
    assert abs(gap - (3 / 28 - 0.1 * 31 / 392)) < 1e-3


def test_gradient_matches_finite_differences_on_random_graph():
    rng = np.random.default_rng(0)
    m = 15
    Wd = np.triu(rng.random((m, m)) * (rng.random((m, m)) < 0.3), 1)
    Wd = Wd + Wd.T
    u, v, w = edge_list(Wd)
    s, tau, s2 = 1.7, 0.05, 0.4
    Ob, T = np.array([0, 3]), np.array([5, 6, 7, 8])
    C = np.linalg.inv(precision(m, u, v, w, s, tau, Ob, s2))
    g, h = score_and_gradient(C, 10, T, s2, u, v, s * w)
    for e in range(u.size):
        st = 1e-6
        wp, wn = w.copy(), w.copy()
        wp[e] *= np.exp(st)
        wn[e] *= np.exp(-st)
        gp = score_and_gradient(
            np.linalg.inv(precision(m, u, v, wp, s, tau, Ob, s2)), 10, T, s2, u, v, s * wp
        )[0]
        gn = score_and_gradient(
            np.linalg.inv(precision(m, u, v, wn, s, tau, Ob, s2)), 10, T, s2, u, v, s * wn
        )[0]
        assert abs((gp - gn) / (2 * st) - h[e]) < 1e-6 * max(1.0, abs(h).max())


def test_precision_and_variance_reduction_match_dense():
    rng = np.random.default_rng(1)
    m = 8
    Wd = np.triu(rng.random((m, m)), 1)
    Wd = Wd + Wd.T
    u, v, w = edge_list(Wd)
    A = precision(m, u, v, w, 2.0, 0.1, np.array([1]), 0.5)
    Lap = np.diag(Wd.sum(1)) - Wd
    ref = 2.0 * (Lap + 0.1 * np.eye(m))
    ref[1, 1] += 2.0
    assert np.allclose(A, ref)
    T, P = np.array([0, 2]), np.array([3, 4, 5, 6, 7])
    S, F = greedy_set(np.linalg.inv(A), P, T, 0.5, 3)
    assert np.isclose(F, objective_dense(A, np.array(S), T, 0.5))
    assert np.isclose(variance_reduction(np.linalg.inv(A), S, T, 0.5), F)
