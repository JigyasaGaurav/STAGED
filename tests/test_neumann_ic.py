"""065 truncated-Neumann IC/MIC apply: Codex 12-07b known answer, SPD, convergence."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.solvers.pcg import BlockPCG, WorkCounter
from src.solvers.preconditioners import IC0, NeumannIC, build_preconditioner

A3 = sp.csr_matrix(np.array([[2.0, -1.0, 0.0], [-1.0, 3.0, -1.0], [0.0, -1.0, 2.0]]))


def _dense_op(pre, n: int) -> np.ndarray:
    return pre.apply(np.eye(n))


def test_known_answer_tridiagonal():
    # Tridiagonal: IC(0) is exact, L = [[1,0,0],[-1/2,1,0],[0,-2/5,1]], D = (2, 5/2, 8/5).
    B1 = _dense_op(NeumannIC(A3, 0.0, 1), 3)
    np.testing.assert_allclose(B1, np.diag([1 / 2, 2 / 5, 5 / 8]), atol=1e-14)  # s = 1: D^-1 only
    # s = 2: T = I + N, N = [[0,0,0],[1/2,0,0],[0,2/5,0]]
    T = np.eye(3) + np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.4, 0]])
    ref2 = T.T @ np.diag([1 / 2, 2 / 5, 5 / 8]) @ T
    np.testing.assert_allclose(_dense_op(NeumannIC(A3, 0.0, 2), 3), ref2, atol=1e-14)
    # s = 3: N^3 = 0, so the series is exact: B_3 = A^-1 = [[5,2,1],[2,4,2],[1,2,5]] / 8
    B3 = _dense_op(NeumannIC(A3, 0.0, 3), 3)
    np.testing.assert_allclose(B3, np.array([[5, 2, 1], [2, 4, 2], [1, 2, 5]]) / 8, atol=1e-14)
    s = BlockPCG(A3, np.eye(3)[:, [0]], NeumannIC(A3, 0.0, 3), WorkCounter())
    s.step(np.arange(1), 1)
    np.testing.assert_allclose(s.X[:, 0], [5 / 8, 2 / 8, 1 / 8], atol=1e-12)


def _grid(side: int, tau: float) -> sp.csr_matrix:
    n = side * side
    idx = np.arange(n).reshape(side, side)
    r = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
    c = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
    W = sp.coo_matrix((np.ones(r.size), (r, c)), shape=(n, n))
    W = (W + W.T).tocsr()
    return (sp.diags(np.asarray(W.sum(axis=1)).ravel() + tau) - W).tocsr()


def test_spd_and_converges_to_full_factor_apply():
    A = _grid(8, 0.05)
    full = _dense_op(IC0(A, 1.0), A.shape[0])
    prev = np.inf
    for s in (1, 2, 4, 8, 64):
        cfg = {"kind": "ic0_neumann", "omega": 1.0, "sweeps": s}
        B = _dense_op(build_preconditioner(cfg, A), 64)
        np.testing.assert_allclose(B, B.T, atol=1e-12)
        assert np.linalg.eigvalsh(B).min() > 0
        err = np.linalg.norm(B - full)
        assert err <= prev + 1e-12
        prev = err
    assert prev < 1e-10  # 64 >= the nilpotency index on an 8x8 grid (path length 15)
