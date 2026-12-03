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
    side: int, rng: np.random.Generator, weight_low: float, weight_high: float
) -> tuple[sp.csr_matrix, np.ndarray]:
    """4-neighbour grid on side x side nodes with i.i.d. uniform edge weights."""
    n = side * side
    idx = np.arange(n).reshape(side, side)
    rows = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])  # right, down
    cols = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
    w = rng.uniform(weight_low, weight_high, size=rows.size)
    W = sp.coo_matrix((w, (rows, cols)), shape=(n, n))
    W = (W + W.T).tocsr()
    r, c = np.divmod(np.arange(n), side)
    coords = np.stack([c, r], axis=1) / max(side - 1, 1)  # (n, 2)
    return W, coords


def knn_weights(
    pts: np.ndarray, k: int, lengthscale_factor: float, bandwidth: str = "global"
) -> sp.csr_matrix:
    """Symmetrized k-NN adjacency with Gaussian weights on points (n, d) -> (n, n).

    global: w_ij = exp(-|p_i - p_j|^2 / ell^2), ell = factor * median k-NN distance, so
        weights stay O(1) across sizes and units. Suits roughly uniform densities.
    local: self-tuning w_ij = exp(-|p_i - p_j|^2 / (factor^2 s_i s_j)), s_i = distance from i
        to its k-th neighbour (Zelnik-Manor & Perona, NIPS 2004). Needed for clustered real
        layouts, where a global ell makes remote nodes' weights underflow to 0 (isolated nodes
        then tie exactly at the prior score).
    """
    n = pts.shape[0]
    dist, nbr = cKDTree(pts).query(pts, k=k + 1)  # (n, k+1); column 0 is the point itself
    dist, nbr = dist[:, 1:], nbr[:, 1:]  # (n, k)
    if bandwidth == "global":
        ell = lengthscale_factor * np.median(dist)
        w = np.exp(-((dist / ell) ** 2)).ravel()  # same rounding as before the refactor (006)
    elif bandwidth == "local":
        s = dist[:, -1]  # (n,) k-th neighbour distance
        if s.min() <= 0.0:
            raise ValueError("local bandwidth needs distinct points (raise min_dist_km)")
        scale2 = lengthscale_factor**2 * s[:, None] * s[nbr]  # (n, k), symmetric in (i, j)
        w = np.exp(-(dist**2) / scale2).ravel()
    else:
        raise ValueError(f"unknown bandwidth: {bandwidth}")
    rows = np.repeat(np.arange(n), k)
    W = sp.coo_matrix((w, (rows, nbr.ravel())), shape=(n, n)).tocsr()
    return W.maximum(W.T).tocsr()  # symmetrize: keep edge if either endpoint lists it


def _finish(W: sp.csr_matrix) -> sp.csr_matrix:
    W.setdiag(0.0)
    W.eliminate_zeros()
    return W


def knn_graph(
    n: int, rng: np.random.Generator, k: int, lengthscale_factor: float
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Symmetrized k-NN graph on uniform points in the unit square."""
    pts = rng.uniform(size=(n, 2))  # (n, 2)
    return _finish(knn_weights(pts, k, lengthscale_factor)), pts


def unit_box(pts: np.ndarray) -> np.ndarray:
    """Shift/scale (n, 2) points into [0, 1]^2 with the aspect ratio kept."""
    lo = pts.min(axis=0)
    return (pts - lo) / (pts.max(axis=0) - lo).max()


def stations_knn_graph(cfg: dict[str, Any]) -> tuple[sp.csr_matrix, np.ndarray]:
    """k-NN graph on real station coordinates (GHCN-Daily list, one US state).

    Deterministic: the seed changes observations, not the graph. Coordinates returned in
    the unit box (aspect kept) so region targets use the same convention as synthetic graphs.
    """
    from src.data.ghcn import load_station_points

    if cfg.get("weight_jitter") is not None:
        raise ValueError("stations_knn does not support weight_jitter")

    pts = load_station_points(cfg["path"], cfg.get("state"), float(cfg.get("min_dist_km", 0.1)))
    bw = cfg.get("bandwidth", "global")
    W = knn_weights(pts, int(cfg["k"]), cfg["lengthscale_factor"], bw)  # km; scale-free
    return _finish(W), unit_box(pts)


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
    W = knn_weights(pts, k, lengthscale_factor)
    perm = np.concatenate([np.arange(n // 2, n), np.arange(n // 2)])  # mirror twin of i
    W = (0.5 * (W + W[perm][:, perm])).tocsr()  # exact: a + b == b + a in IEEE arithmetic
    return _finish(W), pts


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
        return grid_graph(int(cfg["side"]), rng, low, high)
    if kind in ("knn", "mirror_knn"):
        builder = mirror_knn_graph if kind == "mirror_knn" else knn_graph
        W, coords = builder(int(cfg["n"]), rng, int(cfg["k"]), cfg["lengthscale_factor"])
        jitter = cfg.get("weight_jitter")
        if jitter is not None:
            W = jitter_weights(W, float(jitter), rng)
        return W, coords
    if kind == "stations_knn":
        return stations_knn_graph(cfg)
    raise ValueError(f"unknown graph kind: {kind}")
