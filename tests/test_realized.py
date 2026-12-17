"""Realized-benefit law (src/acquisition/realized.py): known answers and brute force."""

from __future__ import annotations

import numpy as np

from src.acquisition.failure import observe_cov
from src.acquisition.realized import benefit_law, benefit_moments, sample_benefit


def test_scalar_known_answer():
    """Prior var 1, noise var 1: E D = 1/2, Var D = 3/2, P(D < 0) = 1/2 - arctan(1/2)/pi."""
    G, J = benefit_law(np.array([[1.0]]), np.array([0]), np.array([0]), 1.0)
    np.testing.assert_allclose([G[0, 0], J[0, 0]], [0.5, 0.25])
    assert np.allclose(benefit_moments(G, J), (0.5, 1.5))
    D = sample_benefit(G, J, 400_000, np.random.default_rng(0))
    assert abs((D < 0).mean() - (0.5 - np.arctan(0.5) / np.pi)) < 3e-3


def test_law_matches_brute_force_field_simulation():
    rng = np.random.default_rng(1)
    n, s2 = 12, 0.5
    B = rng.standard_normal((n, n))
    C = B @ B.T / n + 0.3 * np.eye(n)  # (n, n) SPD covariance
    S, T = np.array([1, 4, 7]), np.arange(2, n)
    G, J = benefit_law(C, S, T, s2)
    # E D = F(S) = variance reduction on T after observing S (Sherman-Morrison).
    Cs = C.copy()
    for j in S:
        observe_cov(Cs, int(j), s2)
    mean, var = benefit_moments(G, J)
    assert np.isclose(mean, np.trace(C[np.ix_(T, T)]) - np.trace(Cs[np.ix_(T, T)]))
    assert np.linalg.eigvalsh(J).min() > -1e-12  # J PSD
    N = 300_000
    f = np.linalg.cholesky(C) @ rng.standard_normal((n, N))  # (n, N) field draws
    y = f[S] + np.sqrt(s2) * rng.standard_normal((S.size, N))
    K = C[np.ix_(T, S)] @ np.linalg.inv(C[np.ix_(S, S)] + s2 * np.eye(S.size))
    D = (f[T] ** 2).sum(0) - ((f[T] - K @ y) ** 2).sum(0)
    Dl = sample_benefit(G, J, N, rng)
    assert abs(D.mean() - mean) < 0.05 * mean and abs(D.var() - var) < 0.05 * var
    assert abs((D < 0).mean() - (Dl < 0).mean()) < 5e-3
