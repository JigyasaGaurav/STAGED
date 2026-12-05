"""034 failure audit: known answer, closed form vs explicit removal, submodular sum bound."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from src.acquisition.failure import failure_losses, gains, objective_dense, observe_cov
from tests.test_core import small_problem


def test_known_answer_identity():
    """A_0 = I_3, sigma2 = 1, W = diag(3, 2, 1) (R = diag(sqrt)), S = {0, 1}: F = 5/2, d = (3/2, 1).
    With W non-0/1, use targets with repeats: rows 0,0,0,1,1,2 of I give R^T R = diag(3, 2, 1)."""
    T = np.array([0, 0, 0, 1, 1, 2])
    C = np.eye(3)
    S = np.array([0, 1])
    for j in S:
        observe_cov(C, int(j), 1.0)
    d = failure_losses(C, S, T, 1.0)
    F = float(np.sum(1.0 - np.diag(C)[T]))
    assert Fraction(F).limit_denominator(100) == Fraction(5, 2)
    assert [Fraction(x).limit_denominator(100) for x in d] == [Fraction(3, 2), Fraction(1)]


@pytest.mark.parametrize("seed", [0, 1])
def test_closed_form_matches_explicit_removal(seed):
    prob = small_problem(seed, kind="knn", tau=0.1)
    A0 = prob.A.toarray()
    C0 = np.linalg.inv(A0)
    T, s2 = prob.targets, prob.sigma2
    rng = np.random.default_rng(seed)
    S = rng.choice(prob.candidates, size=5, replace=False)
    C = C0.copy()
    for j in S:
        observe_cov(C, int(j), s2)
    A = A0.copy()
    A[S, S] += 1 / s2
    assert np.allclose(C, np.linalg.inv(A), atol=1e-10)
    F = objective_dense(A0, S, T, s2)
    lost = np.array([F - objective_dense(A0, np.delete(S, i), T, s2) for i in range(S.size)])
    d = failure_losses(C, S, T, s2)
    assert np.allclose(d, lost, rtol=1e-8, atol=1e-12)
    assert d.sum() <= F * (1 + 1e-12)  # submodular: M-matrix A_0, 0/1 targets
    # greedy score = marginal gain of adding j
    g = gains(C0, S[:1], T, s2)[0]
    assert np.isclose(g, objective_dense(A0, S[:1], T, s2), rtol=1e-10)
