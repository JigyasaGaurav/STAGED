"""061 MIC(0): hand-computed known answer, row-sum preservation, omega 0 = IC(0), PCG gain."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.gp.model import laplacian
from src.solvers.pcg import BlockPCG, WorkCounter
from src.solvers.preconditioners import IC0, build_preconditioner, ic0_factor, mic0_factor

C4 = sp.csr_matrix(
    np.array([[3, -1, 0, -1], [-1, 3, -1, 0], [0, -1, 3, -1], [-1, 0, -1, 3]], dtype=float)
)


def test_mic0_cycle_known_answer():
    # Eliminating node 0 creates fill 1/3 at (1, 3), outside pat(A): MIC subtracts it from d_1, d_3.
    L, D = mic0_factor(C4, 1.0)
    np.testing.assert_allclose(D, [3, 7 / 3, 18 / 7, 35 / 18], atol=1e-14)
    ref_L = np.eye(4)
    ref_L[1, 0] = ref_L[3, 0] = -1 / 3
    ref_L[2, 1] = -3 / 7
    ref_L[3, 2] = -7 / 18
    np.testing.assert_allclose(L.toarray(), ref_L, atol=1e-14)
    M = L.toarray() @ np.diag(D) @ L.toarray().T
    np.testing.assert_allclose(M.sum(axis=1), C4.toarray().sum(axis=1), atol=1e-13)


def _grid(side: int, tau: float, rng: np.random.Generator) -> sp.csr_matrix:
    n = side * side
    idx = np.arange(n).reshape(side, side)
    r = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
    c = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
    w = rng.uniform(0.5, 1.5, r.size)
    W = sp.coo_matrix((w, (r, c)), shape=(n, n))
    return (laplacian((W + W.T).tocsr()) + tau * sp.eye(n)).tocsr()


def test_mic0_row_sums_and_omega0_matches_ic0():
    A = _grid(9, 0.05, np.random.default_rng(3407))
    L, D = mic0_factor(A, 1.0)
    M = (L @ sp.diags(D) @ L.T).toarray()
    np.testing.assert_allclose(M.sum(axis=1), A.toarray().sum(axis=1), atol=1e-11)
    L0, D0 = mic0_factor(A, 0.0)
    Li, Di = ic0_factor(A)
    np.testing.assert_allclose(D0, Di, rtol=1e-12)
    np.testing.assert_allclose(L0.toarray(), Li.toarray(), atol=1e-13)


def test_mic0_fewer_iterations_than_ic0_small_tau():
    A = _grid(32, 1e-3, np.random.default_rng(1))
    E = np.eye(A.shape[0])[:, [5, 500]]
    iters = {}
    for pre in (IC0(A), build_preconditioner({"kind": "mic0"}, A)):
        s = BlockPCG(A, E, pre, WorkCounter())
        k = 0
        while np.max(np.linalg.norm(E - A @ s.X, axis=0)) > 1e-8 and k < 2000:
            s.step(np.arange(2), 1)
            k += 1
        iters[pre.name] = k
    assert iters["mic0"] < iters["ic0"]


def test_rcm_ordering_is_a_symmetric_permuted_factor():
    rng = np.random.default_rng(5)
    A = _grid(10, 0.05, rng)
    p = rng.permutation(A.shape[0])
    Ap = A[p][:, p].tocsr()  # scrambled node ids
    pre = build_preconditioner({"kind": "mic0", "ordering": "rcm"}, Ap)
    E = np.eye(Ap.shape[0])[:, :6]
    Z = pre.apply(E)
    np.testing.assert_allclose(Z[:6, :], Z[:6, :].T, atol=1e-12)  # M^-1 symmetric
    Mfull = pre.apply(np.eye(Ap.shape[0]))
    assert np.all(np.linalg.eigvalsh((Mfull + Mfull.T) / 2) > 0)
    # row sums of M kept in the original ordering too: M^-1 (A 1) = 1
    ones = np.ones((Ap.shape[0], 1))
    np.testing.assert_allclose(pre.apply(Ap @ ones), ones, atol=1e-10)
