"""Constant coarse-space Jacobi (balancing / additive): SPD, known spectrum facts, exact winner."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from src.acquisition.selectors import select_adaptive, select_direct
from src.solvers.preconditioners import ConstantCoarse
from tests.test_core import small_problem


def _dense_minv(M: ConstantCoarse, n: int) -> np.ndarray:
    return M.apply(np.eye(n))  # (n, n) = M^-1


@pytest.mark.parametrize("balancing", [True, False])
def test_spd(balancing):
    prob = small_problem(0, tau=0.0035)
    Minv = _dense_minv(ConstantCoarse(prob.A, balancing), prob.n)
    np.testing.assert_allclose(Minv, Minv.T, atol=1e-12)
    assert np.linalg.eigvalsh(Minv)[0] > 0


def test_balancing_spectrum():
    """No observations: A u = tau u. Balancing maps u to eigenvalue 1 of M^-1 A and lifts the
    smallest eigenvalue of the preconditioned operator well above Jacobi's."""
    prob = small_problem(1, tau=0.0035)
    A = prob.A.toarray()
    A = A - np.diag(np.diag(A)) + np.diag(-(A - np.diag(np.diag(A))).sum(axis=1) + 0.0035)
    As = sp.csr_matrix(A)
    n = A.shape[0]
    M = ConstantCoarse(As, balancing=True)
    u = np.ones(n) / np.sqrt(n)
    np.testing.assert_allclose(M.apply((A @ u)[:, None])[:, 0], u, atol=1e-12)
    # similarity-transformed spectra (Minv^1/2 A Minv^1/2 has the same eigenvalues as Minv A)
    ev_b = np.sort(np.linalg.eigvals(_dense_minv(M, n) @ A).real)
    ev_j = np.sort(np.linalg.eigvals(A / np.diag(A)[:, None]).real)
    assert ev_b[0] > 5 * ev_j[0]


@pytest.mark.parametrize("kind", ["jacobi_bnn", "jacobi_add"])
@pytest.mark.parametrize("seed", [0, 1])
def test_exact_winner(kind, seed):
    prob = small_problem(seed, tau=0.0035)
    ref, _ = select_direct(prob, {"name": "direct", "ordering": "MMD_AT_PLUS_A", "batch": 64})
    cfg = {"name": kind, "chunk": 4, "max_iters": 20000, "eps_abs": 0.0, "eps_rel": 1e-9,
           "precond": {"kind": kind}}  # fmt: skip
    sel = select_adaptive(prob, cfg)
    assert sel.status == "certified" and sel.chosen == ref.chosen
