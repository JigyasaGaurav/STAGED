"""Cost table pieces: 3D grids, LU flop counts, break-even pool size."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.analysis.cost import break_even_pool, loglog_slope, pcg_flops
from src.graphs.build import build_graph, grid_graph
from src.solvers.direct import factorize, lu_flop_counts


def _naive_lu_flops(A: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Dense right-looking LU without pivoting, counting only nonzero operands."""
    A = A.copy()
    n = A.shape[0]
    flops = 0.0
    for k in range(n):
        rows = np.flatnonzero(A[k + 1 :, k]) + k + 1
        cols = np.flatnonzero(A[k, k + 1 :]) + k + 1
        A[rows, k] /= A[k, k]
        flops += rows.size + 2.0 * rows.size * cols.size
        A[np.ix_(rows, cols)] -= np.outer(A[rows, k], A[k, cols])
    L = np.tril(A, -1) + np.eye(n)
    return flops, L, np.triu(A)


def test_grid2d_unchanged_and_3d_degree() -> None:
    W2, c2 = grid_graph(5, np.random.default_rng(0), 0.5, 1.5)
    W2b, c2b = grid_graph(5, np.random.default_rng(0), 0.5, 1.5, dim=2)
    assert (W2 != W2b).nnz == 0 and np.array_equal(c2, c2b)
    assert c2.shape == (25, 2) and np.allclose(c2[1], [0.25, 0.0])  # x = column index
    W3, c3 = build_graph({"kind": "grid", "dim": 3, "side": 4, "weight_low": 1.0,
                          "weight_high": 1.0}, np.random.default_rng(0))  # fmt: skip
    deg = np.asarray((W3 > 0).sum(axis=1)).ravel()
    assert W3.shape == (64, 64) and c3.shape == (64, 3)
    assert deg.max() == 6 and deg.min() == 3 and (W3 != W3.T).nnz == 0
    assert W3.nnz == 2 * 3 * 4 * 4 * 3  # 3 axes x 16 lines x 3 edges, both directions


def test_dense_lu_flops_formula() -> None:
    n = 30
    L = np.tril(np.ones((n, n)))
    U = np.triu(np.ones((n, n)))
    f, s = lu_flop_counts(sp.csc_matrix(L), sp.csc_matrix(U))
    k = np.arange(n)
    assert f == np.sum(n - 1 - k) + 2 * np.sum((n - 1 - k) ** 2)  # ~ 2 n^3 / 3
    assert s == 2 * n * (n - 1) + n


def test_lu_flops_match_naive_elimination() -> None:
    W, _ = grid_graph(6, np.random.default_rng(1), 0.5, 1.5)
    deg = np.asarray(W.sum(axis=1)).ravel()
    A = (sp.diags(deg + 0.3) - W).tocsr()
    fac = factorize(A, "NATURAL")
    flops, L, U = _naive_lu_flops(A.toarray())
    Lp, Up = fac.lu.L.toarray(), fac.lu.U.toarray()
    assert np.allclose(Lp, L) and np.allclose(Up, U)  # natural order, no pivoting
    # Same count as the naive elimination unless cancellation created exact zeros.
    assert abs(fac.factor_flops - flops) / flops < 1e-12


def test_break_even_and_pcg_flops() -> None:
    assert break_even_pool(100.0, 1.0, 3.0) == 50.0
    assert break_even_pool(100.0, 2.0, 2.0) == float("inf")
    r = {"nnz": 10, "n": 4, "work_equiv": 3.0, "matvecs": 3}
    assert pcg_flops(r, 11.0) == 2 * 10 * 3 + 11 * 4 * 3
    n = np.array([10.0, 100.0, 1000.0])
    assert abs(loglog_slope(n, 5 * n**1.5) - 1.5) < 1e-12
