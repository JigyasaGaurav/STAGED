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
    side: int,
    rng: np.random.Generator,
    weight_low: float,
    weight_high: float,
    dim: int = 2,
    h_power: float = 0.0,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Nearest-neighbour grid on side^dim nodes with i.i.d. uniform edge weights.

    h_power > 0 multiplies every weight by h^-h_power, h = 1/(side-1) the mesh width
    (h_power = 2: the h^-2 scaling of a finite-difference Laplacian on the unit cube, so the
    prior's correlation length stays fixed in physical units as the grid is refined and
    kappa(L + tau I) grows like h^-2). Weights are drawn before scaling, so for a given seed
    the graph differs from h_power = 0 only by that constant factor.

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
    if h_power:
        w = w * float(max(side - 1, 1)) ** h_power
    W = sp.coo_matrix((w, (r_all, c_all)), shape=(n, n))
    W = (W + W.T).tocsr()
    coords = np.stack(np.unravel_index(np.arange(n), (side,) * dim)[::-1], axis=1)  # (n, dim)
    return W, coords / max(side - 1, 1)  # x = last axis, as before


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
    """Shift/scale (n, d) points into [0, 1]^d with the aspect ratio kept."""
    lo = pts.min(axis=0)
    return (pts - lo) / (pts.max(axis=0) - lo).max()


def stations_knn_graph(cfg: dict[str, Any]) -> tuple[sp.csr_matrix, np.ndarray]:
    """k-NN graph on real station coordinates (GHCN-Daily list: one US state, or a country/box).

    Deterministic: the seed changes observations, not the graph. Coordinates returned in
    the unit box (aspect kept) so region targets use the same convention as synthetic graphs.
    """
    from src.data.ghcn import load_station_points

    if cfg.get("weight_jitter") is not None:
        raise ValueError("stations_knn does not support weight_jitter")

    max_nodes = cfg.get("max_nodes")
    pts = load_station_points(
        cfg["path"],
        cfg.get("state"),
        float(cfg.get("min_dist_km", 0.1)),
        cfg.get("id_prefix"),
        cfg.get("box"),
        cfg.get("projection", "equirect"),
        None if max_nodes is None else int(max_nodes),
        int(cfg.get("subsample_seed", 0)),
    )
    bw = cfg.get("bandwidth", "global")
    W = knn_weights(pts, int(cfg["k"]), cfg["lengthscale_factor"], bw)  # km; scale-free
    return _finish(W), unit_box(pts)


def build_graph(cfg: dict[str, Any], rng: np.random.Generator) -> tuple[sp.csr_matrix, np.ndarray]:
    kind = cfg["kind"]
    if kind == "grid":
        return grid_graph(
            int(cfg["side"]),
            rng,
            cfg["weight_low"],
            cfg["weight_high"],
            int(cfg.get("dim", 2)),
            float(cfg.get("h_power", 0.0)),
        )
    if kind == "knn":
        return knn_graph(int(cfg["n"]), rng, int(cfg["k"]), cfg["lengthscale_factor"])
    if kind == "stations_knn":
        return stations_knn_graph(cfg)
    raise ValueError(f"unknown graph kind: {kind}")
