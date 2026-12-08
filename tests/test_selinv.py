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


def test_sparse_jit_matches_dense_backend_and_inverse() -> None:
    # 2x2 known answer and a 12x12 grid Laplacian (fill appears) under both backends
    A2 = sp.csc_matrix(np.array([[2.0, -1.0], [-1.0, 2.0]]))
    assert np.allclose(
        selected_inverse_diag(*ldl_natural(A2), backend="sparse_jit"), [2 / 3, 2 / 3]
    )
    side = 12
    T = sp.diags([-np.ones(side - 1), 2 * np.ones(side), -np.ones(side - 1)], [-1, 0, 1])
    I1 = sp.identity(side)
    A = sp.csc_matrix(sp.kron(T, I1) + sp.kron(I1, T) + 0.01 * sp.identity(side * side))
    perm = np.random.default_rng(3).permutation(side * side)  # random order -> heavy fill
    Ap = sp.csc_matrix(A[perm][:, perm])
    L, D = ldl_natural(Ap)
    assert L.nnz > 3 * sp.tril(Ap).nnz  # the test exercises fill, not just the original pattern
    d_jit = selected_inverse_diag(L, D, backend="sparse_jit")
    d_ref = selected_inverse_diag(L, D, backend="dense")
    assert np.allclose(d_jit, d_ref, rtol=1e-12, atol=0)
    assert np.allclose(d_jit, np.diag(np.linalg.inv(Ap.toarray())), rtol=1e-10, atol=0)


def test_sparse_jit_ignores_structural_padding() -> None:
    # explicit zeros in L (supernodal padding outside the symbolic fill) must not change diag(C)
    A = sp.csc_matrix(
        np.array([[4.0, -1.0, 0, 0], [-1.0, 4.0, -1.0, 0], [0, -1.0, 4.0, -1.0], [0, 0, -1.0, 4.0]])
    )
    L, D = ldl_natural(A)
    Lpad = sp.lil_matrix(L)
    Lpad[3, 0] = 1.0  # create the entry, then zero it while keeping it stored
    Lpad = sp.csc_matrix(Lpad)
    Lpad.data[(Lpad.indices == 3) & (np.repeat(np.arange(4), np.diff(Lpad.indptr)) == 0)] = 0.0
    assert Lpad.nnz == L.nnz + 1
    assert np.allclose(
        selected_inverse_diag(Lpad, D, backend="sparse_jit"), np.diag(np.linalg.inv(A.toarray()))
    )


def test_unknown_backend_raises() -> None:
    import pytest

    A = sp.csc_matrix(np.array([[2.0, -1.0], [-1.0, 2.0]]))
    with pytest.raises(ValueError):
        selected_inverse_diag(*ldl_natural(A), backend="nope")


def test_supernode_partition_known_answers() -> None:
    from src.solvers.selinv import supernode_partition

    # dense 4x4 SPD: one supernode; tridiagonal: singletons except the last two columns
    A = sp.csc_matrix(np.full((4, 4), -0.5) + 3.0 * np.eye(4))
    assert supernode_partition(ldl_natural(A)[0]).tolist() == [0, 4]
    T = sp.csc_matrix(sp.diags([-np.ones(4), 2.5 * np.ones(5), -np.ones(4)], [-1, 0, 1]))
    assert supernode_partition(ldl_natural(T)[0]).tolist() == [0, 1, 2, 3, 5]


def test_supernodal_matches_sparse_jit_and_inverse() -> None:
    # 176: random order (heavy fill, many small supernodes) and nested dissection on a 3D grid
    # (large separator supernodes); both must agree with the scalar kernel and the dense inverse
    from src.solvers.ordering import metis_nested_dissection
    from src.solvers.selinv import supernode_partition

    assert np.allclose(
        selected_inverse_diag(*ldl_natural(sp.csc_matrix([[2.0, -1.0], [-1.0, 2.0]])),
                              backend="supernodal"), [2 / 3, 2 / 3])  # fmt: skip
    side = 7
    T = sp.diags([-np.ones(side - 1), 2 * np.ones(side), -np.ones(side - 1)], [-1, 0, 1])
    I1 = sp.identity(side)
    A = sp.csc_matrix(
        sp.kron(sp.kron(T, I1), I1) + sp.kron(sp.kron(I1, T), I1) + sp.kron(sp.kron(I1, I1), T)
        + 0.01 * sp.identity(side**3)
    )  # fmt: skip
    rng = np.random.default_rng(5)
    for perm in (rng.permutation(side**3), metis_nested_dissection(A)):
        Ap = sp.csc_matrix(A[perm][:, perm])
        L, D = ldl_natural(Ap)
        sn = supernode_partition(L)
        assert np.diff(sn).max() > 1  # the test exercises multi-column supernodes
        d_sn = selected_inverse_diag(L, D, backend="supernodal")
        d_jit = selected_inverse_diag(L, D, backend="sparse_jit")
        assert np.allclose(d_sn, d_jit, rtol=1e-11, atol=0)
        assert np.allclose(d_sn, np.diag(np.linalg.inv(Ap.toarray())), rtol=1e-10, atol=0)


def test_supernodal_ignores_structural_padding() -> None:
    A = sp.csc_matrix(
        np.array([[4.0, -1.0, 0, 0], [-1.0, 4.0, -1.0, 0], [0, -1.0, 4.0, -1.0], [0, 0, -1.0, 4.0]])
    )
    L, D = ldl_natural(A)
    Lpad = sp.lil_matrix(L)
    Lpad[3, 0] = 1.0
    Lpad = sp.csc_matrix(Lpad)
    Lpad.data[(Lpad.indices == 3) & (np.repeat(np.arange(4), np.diff(Lpad.indptr)) == 0)] = 0.0
    assert np.allclose(
        selected_inverse_diag(Lpad, D, backend="supernodal"), np.diag(np.linalg.inv(A.toarray()))
    )


def _m_matrix(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W = sp.triu(sp.random(n, n, density=0.15, random_state=rng), 1)
    W = (W + W.T).toarray()
    return np.diag(W.sum(1)) - W + 0.05 * np.eye(n)


def test_bucket_q_bracket_known_answer_and_random_targets() -> None:
    # 167: hi = sum_b z_b^2 >= q >= sum_b z_b^2 / |B_b| for region targets (W = diag(mask))
    from src.acquisition.screening import bucket_q_bracket, bucket_rhs

    # 2x2 known answer, T = {0, 1} in one bucket: C = [[2,1],[1,2]]/3, z = C 1 = (1, 1)
    C = np.array([[2.0, 1.0], [1.0, 2.0]]) / 3
    lo, hi = bucket_q_bracket(C @ np.ones((2, 1)), np.array([2.0]))
    np.testing.assert_allclose(hi, [1.0, 1.0])  # q = 5/9 each
    np.testing.assert_allclose(lo, [0.5, 0.5])
    n = 40
    A = _m_matrix(n, 5)
    C = np.linalg.inv(A)
    rng = np.random.default_rng(0)
    for k in (1, 3, 7, 15):
        T = np.sort(rng.choice(n, 15, replace=False))
        q = np.sum(C[T] ** 2, axis=0)  # (n,) ||W^1/2 C e_i||^2
        H = bucket_rhs(n, T, k, rng)
        lo, hi = bucket_q_bracket(C @ H, H.sum(axis=0))
        assert np.all(lo <= q * (1 + 1e-12)) and np.all(q <= hi * (1 + 1e-12))
        if k == 15:  # one target per bucket: both sides exact
            np.testing.assert_allclose(lo, q, rtol=1e-12)
            np.testing.assert_allclose(hi, q, rtol=1e-12)


def test_masked_two_solves_carry_region_q() -> None:
    # 167: u = C W v, gamma = v'W v carry q_i = (C W C)_ii exactly through observations
    from scipy.sparse.linalg import splu

    from src.experiments.selinv_greedy import _observe, _two_solves
    from src.solvers.selinv import carry_delta

    n, s2 = 40, 0.5
    A = sp.csc_matrix(_m_matrix(n, 7))
    mask = np.zeros(n, bool)
    mask[np.arange(0, n, 3)] = True
    C = np.linalg.inv(A.toarray())
    q, d = np.sum(C[mask] ** 2, axis=0), np.diag(C).copy()
    for j in (4, 17, 30):
        lu = splu(A)
        v, u, gam = _two_solves(lu, j, n, mask)
        dd, dq = carry_delta(v, u, d[j], gam, s2)
        d, q = d + dd, q + dq
        A = _observe(A, j, s2)
        C = np.linalg.inv(A.toarray())
        np.testing.assert_allclose(d, np.diag(C), rtol=1e-10)
        np.testing.assert_allclose(q, np.sum(C[mask] ** 2, axis=0), rtol=1e-10)
