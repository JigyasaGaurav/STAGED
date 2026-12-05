"""Priority-interval audit (037): known answer and brute-force agreement of the path interval."""

from __future__ import annotations

import numpy as np
import pytest

from src.acquisition.failure import observe_cov
from src.acquisition.priority import group_gains, stability_interval
from src.experiments.priority import greedy_path, path_values, value_loss


def test_known_answer_two_nodes():
    """A = diag(1, 2), sigma2 1, T1 = {0}, T2 = {1}: g1 = alpha/2, g2 = (1 - alpha)/6.

    The winner switches at alpha = 1/4."""
    C = np.diag([1.0, 0.5])
    cand = np.array([0, 1])
    g1, g2 = group_gains(C, cand, np.array([0]), np.array([1]), 1.0)
    np.testing.assert_allclose(g1, [0.5, 0.0])
    np.testing.assert_allclose(g2, [0.0, 1.0 / 6.0])
    lo, hi, i_lo, i_hi = stability_interval(g1, g2, 0, 0.5)
    assert lo == pytest.approx(0.25) and hi == 1.0 and i_lo == 1 and i_hi == -1
    with pytest.raises(ValueError):
        stability_interval(g1, g2, 1, 0.5)  # node 1 is not the winner at alpha 1/2


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_path_interval_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = 30
    B = rng.standard_normal((n, n))
    C0 = B @ B.T / n + 0.5 * np.eye(n)  # (n, n) SPD covariance
    pool, T1, T2, s2, K = np.arange(n), np.arange(0, 15), np.arange(15, n), 0.5, 4
    picks, states = greedy_path(C0, pool, T1, T2, s2, 0.5, K)
    lo, hi = 0.0, 1.0
    for t, (cand, g1, g2) in enumerate(states):
        jb = int(np.flatnonzero(cand == picks[t])[0])
        lo_t, hi_t, _, _ = stability_interval(g1, g2, jb, 0.5)
        lo, hi = max(lo, lo_t), min(hi, hi_t)
    assert lo < 0.5 < hi
    eps = 1e-6
    for a in np.linspace(lo + eps, hi - eps, 9):
        assert greedy_path(C0, pool, T1, T2, s2, float(a), K)[0] == picks
    # Just outside a binding end the path must change (the binding competitor overtakes).
    if lo > eps:
        assert greedy_path(C0, pool, T1, T2, s2, lo - eps, K)[0] != picks
    if hi < 1 - eps:
        assert greedy_path(C0, pool, T1, T2, s2, hi + eps, K)[0] != picks


@pytest.mark.parametrize("seed", [0, 1])
def test_path_values_equal_trace_reduction_and_loss_vanishes_at_alpha0(seed):
    """F_g(S) = (tr C0[T_g, T_g] - tr C_S[T_g, T_g]) / |T_g|; F_a affine in a; loss 0 at alpha0."""
    rng = np.random.default_rng(seed)
    n = 30
    B = rng.standard_normal((n, n))
    C0 = B @ B.T / n + 0.5 * np.eye(n)  # (n, n) SPD covariance
    pool, T1, T2, s2, K = np.arange(n), np.arange(0, 15), np.arange(15, n), 0.5, 5
    picks, states = greedy_path(C0, pool, T1, T2, s2, 0.5, K)
    C = C0.copy()
    for b in picks:
        observe_cov(C, b, s2)
    f = path_values(picks, states, K)
    for g, T in zip(f, (T1, T2), strict=True):
        assert g == pytest.approx((np.trace(C0[np.ix_(T, T)]) - np.trace(C[np.ix_(T, T)])) / T.size)
    assert value_loss(f, f, 0.3) == 0.0
    # At a = 1 only group 1 counts: one greedy step for group 1 alone is at least as good.
    p1, st1 = greedy_path(C0, pool, T1, T2, s2, 1.0, 1)
    assert value_loss(path_values(picks, states, 1), path_values(p1, st1, 1), 1.0) >= 0.0
