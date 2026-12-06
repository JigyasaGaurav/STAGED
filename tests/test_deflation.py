"""Constant-mode Schur certificate: known answer, containment, exact winner."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from src.acquisition.deflation import ConstantDeflation, lam2_floor, make_deflation
from src.acquisition.selectors import select_adaptive, select_direct
from src.gp.model import laplacian
from tests.test_core import dense_scores, small_problem

ADAPTIVE = {"name": "adaptive", "chunk": 4, "max_iters": 20000, "eps_abs": 0.0, "eps_rel": 1e-9,
            "precond": {"kind": "jacobi"}, "keep_intervals": True}  # fmt: skip


def test_two_node_known_answer():
    """L = [[1,-1],[-1,1]], tau 0.01, r = (1,-1): error r/2.01; Schur radius exact, plain 201x."""
    tau = 0.01
    W = sp.csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    A = (laplacian(W) + tau * sp.identity(2)).tocsr()
    defl = ConstantDeflation.build(A, tau, {"kind": "schur"})
    assert defl.gamma == pytest.approx(1.0)  # D = 0: b = 0
    r = np.array([[1.0], [-1.0]])
    _, Rc, radius, energy = defl.correct(np.zeros((2, 1)), r)
    exact = np.linalg.norm(np.linalg.solve(A.toarray(), r))
    assert radius[0] == pytest.approx(exact, rel=1e-8)
    assert (np.linalg.norm(r) / tau) / radius[0] == pytest.approx(201.0, rel=1e-8)
    exact_energy = float(r[:, 0] @ np.linalg.solve(A.toarray(), r[:, 0]))
    assert energy[0] == pytest.approx(exact_energy, rel=1e-8)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_schur_bounds_contain_true_errors(seed):
    """Random iterates on an observed grid: |A^-1 e_i - x_c| <= radius, r_c^T A^-1 r_c <= energy."""
    prob = small_problem(seed, tau=0.0035)
    A = prob.A.toarray()
    C = np.linalg.inv(A)
    rng = np.random.default_rng(seed)
    cand = prob.candidates[:12]
    E = np.eye(prob.n)[:, cand]
    X = C[:, cand] + 0.05 * rng.standard_normal((prob.n, cand.size))  # (n, 12)
    R = E - A @ X
    defl = ConstantDeflation.build(prob.A, prob.lam_floor, {"kind": "schur"})
    Xc, Rc, radius, energy = defl.correct(X, R)
    np.testing.assert_allclose(Rc, E - A @ Xc, atol=1e-10)
    err = np.linalg.norm(C[:, cand] - Xc, axis=0)
    en = np.einsum("ij,ij->j", Rc, C @ Rc)
    assert np.all(err <= radius * (1 + 1e-9))
    assert np.all(en <= energy * (1 + 1e-9))
    # the Schur floor is the true lambda_min(S) bound, and lambda_2 floor <= exact lambda_2
    n = prob.n
    Q = np.linalg.qr(np.column_stack([np.ones(n), rng.standard_normal((n, n - 1))]))[0][:, 1:]
    u = np.ones(n) / np.sqrt(n)
    a = u @ A @ u
    b = Q.T @ A @ u
    S = Q.T @ A @ Q - np.outer(b, b) / a
    assert np.linalg.eigvalsh(S)[0] >= defl.mu_S * (1 - 1e-9)
    Lap = A - np.diag(A.diagonal() - (-(A - np.diag(A.diagonal())).sum(axis=1)))
    lam2 = np.linalg.eigvalsh(Lap)[1]
    assert lam2_floor(prob.A) <= lam2 and lam2_floor(prob.A) >= lam2 - 1e-6


@pytest.mark.parametrize("kind", ["correct", "schur"])
@pytest.mark.parametrize("seed", [0, 1])
def test_deflated_selection_exact_and_contains(kind, seed):
    prob = small_problem(seed, tau=0.0035)
    ref, _ = select_direct(prob, {"name": "direct", "ordering": "MMD_AT_PLUS_A", "batch": 64})
    sel = select_adaptive(prob, {**ADAPTIVE, "deflation": {"kind": kind}})
    g = dense_scores(prob)
    assert sel.status == "certified" and sel.chosen == ref.chosen
    assert np.all(sel.extra["lo"] <= g * (1 + 1e-9)) and np.all(g <= sel.extra["hi"] * (1 + 1e-9))


def test_deflation_none_is_bit_identical():
    prob = small_problem(3, tau=0.0035)
    plain = select_adaptive(prob, ADAPTIVE)
    none = select_adaptive(prob, {**ADAPTIVE, "deflation": {"kind": "none"}})
    assert plain.work == none.work and np.array_equal(plain.extra["lo"], none.extra["lo"])
    assert make_deflation(prob.A, prob.lam_floor, None) is None
    with pytest.raises(ValueError):
        make_deflation(prob.A, prob.lam_floor, {"kind": "bogus"})
