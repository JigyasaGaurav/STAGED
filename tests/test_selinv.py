"""069: selected inversion (Takahashi) and shifted-diagonal bounds on q_i = (A^-2)_ii."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.solvers.selinv import ldl_natural, selected_inverse_diag, selinv_flops, shifted_q_bounds


def test_two_by_two_known_answer():
    # Codex 12-07c: A = [[2,-1],[-1,2]]: D = (2, 3/2), L21 = -1/2, C = [[2,1],[1,2]]/3
    A = sp.csc_matrix(np.array([[2.0, -1.0], [-1.0, 2.0]]))
    L, D = ldl_natural(A)
    assert np.allclose(D, [2.0, 1.5]) and np.isclose(L[1, 0], -0.5)
    assert np.allclose(selected_inverse_diag(L, D), [2 / 3, 2 / 3])
    # shift h = 1/2, lam0 = 1: Q = 76/105, bounds [19/35, 76/105] contain q = 5/9
    I2 = sp.identity(2, format="csc")
    dm = selected_inverse_diag(*ldl_natural(A - 0.5 * I2))
    dp = selected_inverse_diag(*ldl_natural(A + 0.5 * I2))
    assert np.allclose(dm, [6 / 5, 6 / 5]) and np.allclose(dp, [10 / 21, 10 / 21])
    lo, hi = shifted_q_bounds(dm, dp, 0.5, 1.0)
    assert np.allclose(hi, 76 / 105) and np.allclose(lo, 19 / 35)
    assert np.all(lo <= 5 / 9) and np.all(5 / 9 <= hi)


def test_selinv_matches_dense_on_random_spd_graph():
    rng = np.random.default_rng(0)
    n = 60
    W = sp.random(n, n, density=0.08, random_state=1)
    W = sp.triu(W, 1)
    W = W + W.T
    Lap = sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W
    A = sp.csc_matrix(Lap + sp.diags(0.05 + rng.random(n) * (rng.random(n) < 0.1)))
    L, D = ldl_natural(A)
    Ad = A.toarray()
    assert np.allclose(selected_inverse_diag(L, D), np.diag(np.linalg.inv(Ad)))
    assert selinv_flops(L) >= 0
    lam0, h = 0.05, 0.01  # lambda_min(A) >= 0.05 (Laplacian PSD + 0.05 I)
    lo, hi = shifted_q_bounds(
        selected_inverse_diag(*ldl_natural(A - h * sp.identity(n, format="csc"))),
        selected_inverse_diag(*ldl_natural(A + h * sp.identity(n, format="csc"))),
        h,
        lam0,
    )
    q = np.diag(np.linalg.inv(Ad) @ np.linalg.inv(Ad))
    assert np.all(lo <= q * (1 + 1e-9)) and np.all(q <= hi * (1 + 1e-9))
    assert np.all(lo >= (1 - (h / lam0) ** 2) * hi * (1 - 1e-12))
