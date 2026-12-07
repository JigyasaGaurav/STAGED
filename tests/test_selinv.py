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


def test_carry_delta_known_answer_2x2() -> None:
    from src.solvers.selinv import carry_delta

    # A = [[2,-1],[-1,2]], C = [[2,1],[1,2]]/3, W = I, sigma2 = 1: observe node 0.
    C = np.array([[2.0, 1.0], [1.0, 2.0]]) / 3.0
    v = C[:, 0]  # (2/3, 1/3)
    u = C @ v  # (5/9, 4/9)
    dd, dq = carry_delta(v, u, C[0, 0], float(v @ v), 1.0)
    d1, q1 = C[1, 1] + dd[1], (C @ C)[1, 1] + dq[1]
    assert np.isclose(d1, 3 / 5) and np.isclose(q1, 2 / 5)
    Cp = np.linalg.inv(np.array([[3.0, -1.0], [-1.0, 2.0]]))  # (A + e0 e0')^-1 = [[2,1],[1,3]]/5
    np.testing.assert_allclose(np.diag(C) + dd, np.diag(Cp), atol=1e-15)
    np.testing.assert_allclose(np.diag(C @ C) + dq, np.diag(Cp @ Cp), atol=1e-15)


def test_carried_intervals_stay_valid_over_steps() -> None:
    from src.solvers.selinv import carry_delta

    rng = np.random.default_rng(3)
    n, s2 = 40, 0.5
    W = sp.random(n, n, density=0.15, random_state=rng)
    W = sp.triu(W, 1)
    W = (W + W.T).toarray()
    A = np.diag(W.sum(1)) - W + 0.05 * np.eye(n)
    C = np.linalg.inv(A)
    q = np.diag(C @ C)
    lo, hi, d = 0.8 * q, 1.3 * q, np.diag(C).copy()  # any valid bracket
    for j in (4, 17, 30):
        v = C[:, j]
        dd, dq = carry_delta(v, C @ v, d[j], float(v @ v), s2)
        d, lo, hi = d + dd, lo + dq, hi + dq
        A[j, j] += 1.0 / s2
        C = np.linalg.inv(A)
        qt = np.diag(C @ C)
        np.testing.assert_allclose(d, np.diag(C), rtol=1e-10)
        assert np.all(lo <= qt * (1 + 1e-10)) and np.all(qt <= hi * (1 + 1e-10))
