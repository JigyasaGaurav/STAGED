"""Weighted graph families used as sparsity patterns for the GP precision.

Every builder returns a symmetric CSR adjacency `W` with nonnegative weights and zero
diagonal, plus node coordinates in the unit square (used for regional target sets).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree


def grid_graph(
    side: int, rng: np.random.Generator, weight_low: float, weight_high: float, dim: int = 2
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Nearest-neighbour grid on side^dim nodes with i.i.d. uniform edge weights.

    dim=2 is the 5-point stencil, dim=3 the 7-point stencil (nested-dissection fill grows
    like n^{4/3} there instead of n log n). For dim=2 the edge order is right-then-down as
    before, so 2D graphs are unchanged for a given seed.
    """
    if dim not in (2, 3):
        raise ValueError("grid dim must be 2 or 3")
    n = side**dim
    idx = np.arange(n).reshape((side,) * dim)
    rows, cols = [], []
    for ax in reversed(range(dim)):  # last axis first: right, then down (then depth)
        lo, hi = [slice(None)] * dim, [slice(None)] * dim
        lo[ax], hi[ax] = slice(None, -1), slice(1, None)
        rows.append(idx[tuple(lo)].ravel())
        cols.append(idx[tuple(hi)].ravel())
    r_all, c_all = np.concatenate(rows), np.concatenate(cols)
    w = rng.uniform(weight_low, weight_high, size=r_all.size)
    W = sp.coo_matrix((w, (r_all, c_all)), shape=(n, n))
    W = (W + W.T).tocsr()
    coords = np.stack(np.unravel_index(np.arange(n), (side,) * dim)[::-1], axis=1)  # (n, dim)
    return W, coords / max(side - 1, 1)  # x = last axis, as before


def knn_graph(
    n: int, rng: np.random.Generator, k: int, lengthscale_factor: float
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Symmetrized k-NN graph on uniform points with Gaussian edge weights.

    Weight w_ij = exp(-|p_i - p_j|^2 / ell^2) with ell = factor * median k-NN distance,
    so weights stay O(1) across sizes.
    """
    pts = rng.uniform(size=(n, 2))  # (n, 2)
    dist, nbr = cKDTree(pts).query(pts, k=k + 1)  # (n, k+1); column 0 is the point itself
    dist, nbr = dist[:, 1:], nbr[:, 1:]
    ell = lengthscale_factor * np.median(dist)
    w = np.exp(-((dist / ell) ** 2)).ravel()
    rows = np.repeat(np.arange(n), k)
    W = sp.coo_matrix((w, (rows, nbr.ravel())), shape=(n, n)).tocsr()
    W = W.maximum(W.T).tocsr()  # symmetrize: keep edge if either endpoint lists it
    W.setdiag(0.0)
    W.eliminate_zeros()
    return W, pts


def mirror_knn_graph(
    n: int, rng: np.random.Generator, k: int, lengthscale_factor: float
) -> tuple[sp.csr_matrix, np.ndarray]:
    """k-NN graph on a point cloud that is exactly symmetric under x -> 1 - x.

    n/2 uniform points in [0, 0.5) x [0, 1) plus their reflections. Floating-point
    rounding can break the reflection at the 1e-16 level (and with it k-NN membership near
    distance ties), so W is averaged with its mirror image, P W P^T, which makes the
    weighted graph bitwise mirror-invariant. The Laplacian's row sums are taken in column
    order, which the mirror permutes, so A itself is mirror-invariant only up to ~1e-15:
    with no observations, all targets and all candidates, every node ties with its mirror
    twin up to rounding (rel. gap < 1e-12), and the tie-break between twins is rounding.
    """
    if n % 2:
        raise ValueError("mirror kNN needs an even n")
    half = rng.uniform(size=(n // 2, 2)) * np.array([0.5, 1.0])  # (n/2, 2)
    pts = np.vstack([half, np.column_stack([1.0 - half[:, 0], half[:, 1]])])  # (n, 2)
    dist, nbr = cKDTree(pts).query(pts, k=k + 1)
    dist, nbr = dist[:, 1:], nbr[:, 1:]
    ell = lengthscale_factor * np.median(dist)
    w = np.exp(-((dist / ell) ** 2)).ravel()
    rows = np.repeat(np.arange(n), k)
    W = sp.coo_matrix((w, (rows, nbr.ravel())), shape=(n, n)).tocsr()
    W = W.maximum(W.T).tocsr()
    perm = np.concatenate([np.arange(n // 2, n), np.arange(n // 2)])  # mirror twin of i
    W = (0.5 * (W + W[perm][:, perm])).tocsr()  # exact: a + b == b + a in IEEE arithmetic
    W.setdiag(0.0)
    W.eliminate_zeros()
    return W, pts


def jitter_weights(W: sp.csr_matrix, jitter: float, rng: np.random.Generator) -> sp.csr_matrix:
    """Scale each undirected edge weight by an independent U(1 - j, 1 + j) factor.

    Near-tie knob for graphs whose symmetry makes scores tie exactly at j = 0.
    """
    if not 0.0 <= jitter < 1.0:
        raise ValueError("weight_jitter must be in [0, 1) to keep weights positive")
    U = sp.triu(W, k=1).tocoo()
    f = rng.uniform(1.0 - jitter, 1.0 + jitter, size=U.nnz)
    J = sp.coo_matrix((U.data * f, (U.row, U.col)), shape=W.shape)
    return (J + J.T).tocsr()


def build_graph(cfg: dict[str, Any], rng: np.random.Generator) -> tuple[sp.csr_matrix, np.ndarray]:
    kind = cfg["kind"]
    if kind == "grid":
        # Near-tie knob: weights mid * U(1 - j, 1 + j). On a uniform grid every corner (and
        # every symmetric orbit) ties exactly at j = 0; the top-2 score gap grows ~ linearly in j.
        jitter = cfg.get("weight_jitter")
        if jitter is not None:
            mid, j = float(cfg.get("weight_mid", 1.0)), float(jitter)
            if not 0.0 <= j < 1.0:
                raise ValueError("weight_jitter must be in [0, 1) to keep weights positive")
            low, high = mid * (1.0 - j), mid * (1.0 + j)
        else:
            low, high = cfg["weight_low"], cfg["weight_high"]
        return grid_graph(int(cfg["side"]), rng, low, high, int(cfg.get("dim", 2)))
    if kind in ("knn", "mirror_knn"):
        builder = mirror_knn_graph if kind == "mirror_knn" else knn_graph
        W, coords = builder(int(cfg["n"]), rng, int(cfg["k"]), cfg["lengthscale_factor"])
        jitter = cfg.get("weight_jitter")
        if jitter is not None:
            W = jitter_weights(W, float(jitter), rng)
        return W, coords
    raise ValueError(f"unknown graph kind: {kind}")
