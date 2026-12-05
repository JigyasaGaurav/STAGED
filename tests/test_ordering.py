"""Grid nested dissection and Cholesky flop counts."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from src.graphs.build import grid_graph, rewired_grid_graph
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


def test_nd_keeps_order_and_beats_mmd_at_side20() -> None:
    A, c = _A(20, 3, 0.1)
    nd, mmd = factorize(A, "ND_GRID", c), factorize(A, "MMD_AT_PLUS_A")
    assert np.array_equal(nd.lu.perm_c, np.arange(A.shape[0]))  # SuperLU kept our order
    assert nd.chol_factor_flops < mmd.chol_factor_flops


def _torus_A(side: int, dim: int, tau: float = 0.1) -> tuple[sp.csr_matrix, np.ndarray]:
    W, c = rewired_grid_graph(side, np.random.default_rng(5), 0.5, 1.5, dim, 0.0)
    deg = np.asarray(W.sum(axis=1)).ravel()
    return (sp.diags(deg + tau) - W).tocsr(), c


def _cycle(n: int) -> sp.csr_matrix:
    i = np.arange(n)
    W = sp.coo_matrix((np.ones(n), (i, (i + 1) % n)), shape=(n, n))
    W = (W + W.T).tocsr()
    return (sp.diags(np.asarray(W.sum(axis=1)).ravel() + 0.5) - W).tocsr()


@pytest.mark.parametrize("n", [5, 12, 31])
def test_cycle_natural_cholesky_has_3n_minus_3_nonzeros(n: int) -> None:
    # Known answer: eliminating C_n in natural order fills the last row: (n-1) + (n-2) + n.
    assert factorize(_cycle(n), "NATURAL").chol_nnz == 3 * n - 3


def test_periodic_nd_on_cycle_uses_two_vertex_separator() -> None:
    n = 16
    p = grid_nested_dissection((n,), leaf=2, periodic=True)
    assert np.array_equal(np.sort(p), np.arange(n))
    assert set(p[-2:]) == {0, n // 2}  # top separator: first slice + middle slice
    # removing {0, n/2} leaves two paths with no edge between them
    lo, hi = set(range(1, n // 2)), set(range(n // 2 + 1, n))
    A = _cycle(n).tocoo()
    assert not any(
        (a in lo and b in hi) or (a in hi and b in lo) for a, b in zip(A.row, A.col, strict=True)
    )


@pytest.mark.parametrize("shape", [(7, 7), (6, 6, 6)])
def test_periodic_top_separator_is_two_slices(shape: tuple[int, ...]) -> None:
    p = grid_nested_dissection(shape, leaf=2, periodic=True)
    assert np.array_equal(np.sort(p), np.arange(int(np.prod(shape))))
    # top-level separator: first and middle slice along axis 0, ordered last
    idx = np.arange(int(np.prod(shape))).reshape(shape)
    sep = np.concatenate([idx[0].ravel(), idx[shape[0] // 2].ravel()])
    assert set(p[-sep.size :]) == set(sep)


def test_torus_nd_solves_exactly_and_beats_naive_nd() -> None:
    A, c = _torus_A(10, 3)
    nd, tor = factorize(A, "ND_GRID", c), factorize(A, "ND_TORUS", c)
    cols = np.array([0, 7, A.shape[0] - 1])
    X = tor.solve_columns(A.shape[0], cols, batch=2)
    assert np.allclose(X, np.linalg.inv(A.toarray())[:, cols], atol=1e-12)
    assert tor.chol_nnz < nd.chol_nnz


def test_spectral_nd_separator_splits_graph_and_solves_exactly() -> None:
    from src.solvers.ordering import fiedler_vectors, spectral_nested_dissection

    A, _ = _torus_A(8, 3)
    p = spectral_nested_dissection(A, leaf=8)
    assert np.array_equal(np.sort(p), np.arange(A.shape[0]))
    # Fiedler vector of a path is monotone: the median split is the middle of the path
    n = 9
    P = sp.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1]).tocsr()
    f = fiedler_vectors(P)[:, 0]
    assert np.all(np.diff(f) > 0) or np.all(np.diff(f) < 0)
    fac = factorize(A, "ND_SPECTRAL", nd_leaf=8)
    cols = np.array([1, 100, A.shape[0] - 1])
    X = fac.solve_columns(A.shape[0], cols, batch=2)
    assert np.allclose(X, np.linalg.inv(A.toarray())[:, cols], atol=1e-12)


def test_spectral_nd_beats_naive_nd_on_torus_and_sparse_path_runs() -> None:
    from src.solvers.ordering import spectral_nested_dissection

    A, c = _torus_A(10, 3)
    # dense_max=0 forces the sparse shift-invert path everywhere
    sp_nd = factorize(A, "ND_SPECTRAL", nd_leaf=8)
    assert sp_nd.chol_nnz < factorize(A, "ND_GRID", c).chol_nnz
    p = spectral_nested_dissection(A, leaf=200, dense_max=0)
    assert np.array_equal(np.sort(p), np.arange(A.shape[0]))


def test_fiedler_solvers_agree_on_path_and_return_lowest_pairs() -> None:
    from src.solvers.ordering import fiedler_vectors

    # Path P_n: Laplacian eigenvalues 2 - 2 cos(pi j / n); eigenvectors cos(pi j (i + 1/2) / n).
    n = 400
    P = sp.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1]).tocsr()
    i = np.arange(n)
    for solver in ("shift_invert", "lobpcg_amg"):
        V = fiedler_vectors(P, n_vec=2, dense_max=0, eig_solver=solver)  # (n, 2)
        for j in (1, 2):
            u = np.cos(np.pi * j * (i + 0.5) / n)
            u /= np.linalg.norm(u)
            assert abs(abs(V[:, j - 1] @ u) - 1.0) < 1e-5, (solver, j)
    D = fiedler_vectors(P, n_vec=2, dense_max=n)
    assert abs(abs(D[:, 0] @ V[:, 0]) - 1.0) < 1e-8


def test_spectral_candidates_find_plane_separator_on_cube() -> None:
    from src.solvers.ordering import _median_split, fiedler_vectors

    # 3D cube side 6: the Fiedler value has multiplicity 3 (one cosine per axis); trying all three
    # vectors of the eigenspace must give a separator no larger than one plane (36 nodes), and the
    # best candidate is never worse than the first.
    A, _ = _A(6, 3)
    G = sp.csr_matrix(A)
    G.setdiag(0.0)
    G.eliminate_zeros()
    V = fiedler_vectors(G, n_vec=3)
    seps = [_median_split(G, V[:, j])[1].size for j in range(3)]
    assert min(seps) <= 36 and min(seps) <= seps[0]
    p = factorize(
        A,
        "ND_SPECTRAL",
        nd_leaf=8,
        nd_spectral={"n_candidates": 3, "dense_max": 50, "eig_solver": "lobpcg_amg"},
    ).perm
    assert np.array_equal(np.sort(p), np.arange(A.shape[0]))


def test_metis_nd_puts_a_separator_last_and_solves_exactly() -> None:
    from scipy.sparse.csgraph import connected_components

    from src.solvers.ordering import metis_nested_dissection

    A, c = _A(10, 3)
    n = A.shape[0]
    perm = metis_nested_dissection(A, seed=1)
    assert np.array_equal(np.sort(perm), np.arange(n))
    # Convention check: with perm = new -> old, the top separator is eliminated last, so some
    # trailing block of perm (at most a 10 x 10 plane plus slack) disconnects the cube.
    G = A.copy()
    G.setdiag(0.0)
    G.eliminate_zeros()
    split = False
    for s in range(1, 2 * 10 * 10):
        keep = np.setdiff1d(np.arange(n), perm[-s:])
        if connected_components(G[keep][:, keep], directed=False)[0] >= 2:
            split = True
            break
    assert split
    fac = factorize(A, "ND_METIS", nd_metis={"seed": 1})
    cols = np.array([0, 7, n - 1])
    X = fac.solve_columns(n, cols, batch=2)
    assert np.allclose(X, np.linalg.inv(A.toarray())[:, cols], atol=1e-12)


def test_metis_nd_beats_mmd_and_tracks_grid_nd_at_side20() -> None:
    A, c = _A(20, 3, 0.1)
    me = factorize(A, "ND_METIS", nd_metis={"seed": 0})
    mmd, nd = factorize(A, "MMD_AT_PLUS_A"), factorize(A, "ND_GRID", c)
    assert me.chol_factor_flops < mmd.chol_factor_flops
    assert me.chol_factor_flops < 1.3 * nd.chol_factor_flops


def test_spectral_log_records_every_split() -> None:
    from src.solvers.ordering import spectral_nested_dissection

    A, _ = _A(8, 3)
    log: list = []
    perm = spectral_nested_dissection(A, leaf=8, dense_max=600, log=log)
    assert perm.size == A.shape[0] and log[0][:2] == (0, A.shape[0])
    assert all(sep < size for _, size, sep in log)
    assert log[0][2] <= 64  # top separator no larger than one 8 x 8 plane
