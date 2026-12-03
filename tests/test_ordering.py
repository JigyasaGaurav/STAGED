"""Grid nested dissection, Cholesky flop counts, multi-direct cost rows."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from src.analysis.cost import analyze
from src.graphs.build import grid_graph
from src.solvers.direct import cholesky_flop_counts, factorize
from src.solvers.ordering import grid_nested_dissection, grid_shape_from_coords


def _A(side: int, dim: int, tau: float = 0.3) -> tuple[sp.csr_matrix, np.ndarray]:
    W, c = grid_graph(side, np.random.default_rng(2), 0.5, 1.5, dim)
    deg = np.asarray(W.sum(axis=1)).ravel()
    return (sp.diags(deg + tau) - W).tocsr(), c


@pytest.mark.parametrize("shape", [(7, 7), (9, 9), (5, 5, 5), (6, 6, 6)])
def test_nd_is_permutation_and_separator_last(shape: tuple[int, ...]) -> None:
    p = grid_nested_dissection(shape, leaf=2)
    n = int(np.prod(shape))
    assert np.array_equal(np.sort(p), np.arange(n))
    # top-level separator = middle plane of the first (longest, ties -> axis 0) axis, ordered last
    sep = np.arange(n).reshape(shape)[(shape[0] // 2,)].ravel()
    assert set(p[-sep.size :]) == set(sep)


def test_shape_recovery_and_rejects_non_grid() -> None:
    _, c = _A(6, 3)
    assert grid_shape_from_coords(c) == (6, 6, 6)
    with pytest.raises(ValueError):
        grid_shape_from_coords(np.random.default_rng(0).uniform(size=(64, 2)))


@pytest.mark.parametrize("dim,side", [(2, 12), (3, 6)])
def test_nd_factor_solves_exactly(dim: int, side: int) -> None:
    A, c = _A(side, dim)
    fac = factorize(A, "ND_GRID", c)
    cols = np.array([0, 3, A.shape[0] - 1])
    X = fac.solve_columns(A.shape[0], cols, batch=2)
    assert np.allclose(X, np.linalg.inv(A.toarray())[:, cols], atol=1e-12)


def test_cholesky_counts_dense_and_against_numpy_pattern() -> None:
    n = 20
    c = np.arange(n)[::-1].astype(float)  # dense lower triangle: c_k = n - 1 - k
    f, s, nnz = cholesky_flop_counts(sp.csc_matrix(np.tril(np.ones((n, n)))))
    assert f == n + np.sum(c * c + 2 * c) and s == 4 * c.sum() + 2 * n
    assert nnz == n * (n + 1) // 2
    A, _ = _A(6, 2)
    fac = factorize(A, "NATURAL")
    Lch = np.linalg.cholesky(A.toarray())
    assert fac.chol_nnz == np.count_nonzero(np.abs(Lch) > 1e-14)
    # naive column Cholesky counting only structurally nonzero operands
    M, flops = A.toarray(), 0.0
    for k in range(M.shape[0]):
        M[k, k] = np.sqrt(M[k, k])
        r = np.flatnonzero(np.abs(M[k + 1 :, k]) > 0) + k + 1
        M[r, k] /= M[k, k]
        flops += 1 + r.size + r.size * (r.size + 1)  # sqrt, divisions, lower-triangle update
        for j in r:
            M[r[r >= j], j] -= M[r[r >= j], k] * M[j, k]
    assert fac.chol_factor_flops == flops


def test_analyze_costs_every_factor_method_as_direct() -> None:
    base = {"step": 0, "n": 100, "nnz": 500, "n_candidates": 10, "wall_seconds": 1.0,
            "is_best": True, "g": 1}  # fmt: skip
    fac = {"factor_flops": 100.0, "solve_flops": 20.0, "factor_nnz": 50, "factor_seconds": 0.5,
           "chol_factor_flops": 50.0, "chol_solve_flops": 20.0, "chol_nnz": 30}  # fmt: skip
    recs = [{**base, **fac, "method": "nd"},
            {**base, **fac, "method": "mmd", "factor_flops": 300.0},
            {**base, "method": "pcg", "work_equiv": 1.0, "matvecs": 1}]  # fmt: skip
    rows = {r["method"]: r for r in analyze(recs, ["g"], "nd", 11.0, "cholesky")}
    assert rows["nd"]["flops"] == 70.0 and rows["mmd"]["flops"] == 70.0  # cholesky fields
    assert rows["mmd"]["lu_flops"] == 320.0 and rows["mmd"]["cholesky_flops"] == 70.0
    assert "break_even_pool" not in rows["mmd"]  # direct vs direct
    rows = {r["method"]: r for r in analyze(recs, ["g"], "nd", 11.0, "lu")}
    assert rows["mmd"]["flops_ratio_vs_direct"] == 320.0 / 120.0
    assert rows["pcg"]["flops_ratio_vs_best_direct"] == rows["pcg"]["flops"] / 120.0
    from src.analysis.cost import to_markdown

    assert to_markdown(list(rows.values()), [], ["g"], "nd").count("/ 120 /") == 0
    with pytest.raises(KeyError):
        analyze(
            [
                {
                    **base,
                    "method": "old",
                    "factor_flops": 1.0,
                    "solve_flops": 1.0,
                    "factor_nnz": 1,
                    "factor_seconds": 0.1,
                }
            ],
            ["g"],
            "old",
            11.0,
            "cholesky",
        )
    assert rows["pcg"]["flops"] == 2.0 * 500 + 11.0 * 100


def test_nd_keeps_order_and_beats_mmd_at_side20() -> None:
    A, c = _A(20, 3, 0.1)
    nd, mmd = factorize(A, "ND_GRID", c), factorize(A, "MMD_AT_PLUS_A")
    assert np.array_equal(nd.lu.perm_c, np.arange(A.shape[0]))  # SuperLU kept our order
    assert nd.chol_factor_flops < mmd.chol_factor_flops
