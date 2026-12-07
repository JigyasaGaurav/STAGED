"""059 IC(0) preconditioner: Codex 12-07a known answer, exactness on trees, PCG convergence."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from src.solvers.pcg import BlockPCG, WorkCounter
from src.solvers.preconditioners import IC0, build_preconditioner, ic0_factor


def test_ic0_cycle_known_answer():
    # A = L_{C4} + I: natural-order IC(0) drops the (4,3)-position fill from eliminating node 1.
    A = sp.csr_matrix(
        np.array([[3, -1, 0, -1], [-1, 3, -1, 0], [0, -1, 3, -1], [-1, 0, -1, 3]], dtype=float)
    )
    L, D = ic0_factor(A)
    ref_L = np.eye(4)
    ref_L[1, 0] = ref_L[3, 0] = -1 / 3
    ref_L[2, 1] = -3 / 8
    ref_L[3, 2] = -8 / 21
    np.testing.assert_allclose(L.toarray(), ref_L, atol=1e-14)
    np.testing.assert_allclose(D, [3, 8 / 3, 21 / 8, 16 / 7], atol=1e-14)
    M = L.toarray() @ np.diag(D) @ L.toarray().T
    assert M[1, 3] == pytest.approx(1 / 3)  # product has entries A lacks
    np.testing.assert_allclose(np.diag(M), np.diag(A.toarray()), atol=1e-14)


def test_ic0_exact_on_tree():
    # A tree (path) has no fill in natural order, so IC(0) = exact LDL' (PCG: 1 step).
    n = 7
    W = sp.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1])
    A = (sp.diags(np.asarray(W.sum(axis=1)).ravel() + 0.3) - W).tocsr()
    pre = IC0(A)
    E = np.eye(n)[:, [0, 3]]
    np.testing.assert_allclose(pre.apply(E), np.linalg.solve(A.toarray(), E), atol=1e-12)
    s = BlockPCG(A, E, pre, WorkCounter())
    s.step(np.arange(2), 1)
    np.testing.assert_allclose(s.X, np.linalg.solve(A.toarray(), E), atol=1e-10)


def test_ic0_pcg_grid_fewer_iters_than_jacobi():
    side = 12
    rng = np.random.default_rng(0)
    n = side * side
    idx = np.arange(n).reshape(side, side)
    r = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
    c = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
    w = rng.uniform(0.5, 1.5, r.size)
    W = sp.coo_matrix((w, (r, c)), shape=(n, n))
    W = (W + W.T).tocsr()
    A = (sp.diags(np.asarray(W.sum(axis=1)).ravel() + 0.01) - W).tocsr()
    E = np.eye(n)[:, :8]
    ref = np.linalg.solve(A.toarray(), E)
    iters = {}
    for kind in ["jacobi", "ic0"]:
        wc = WorkCounter()
        s = BlockPCG(A, E, build_preconditioner({"kind": kind}, A), wc)
        k = 0
        while np.abs(s.X - ref).max() > 1e-8 and k < 2000:
            s.step(np.arange(8), 1)
            k += 1
        iters[kind] = k
    assert iters["ic0"] < 0.7 * iters["jacobi"]
