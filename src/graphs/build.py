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
    if kind == "knn":
        return knn_graph(int(cfg["n"]), rng, int(cfg["k"]), cfg["lengthscale_factor"])
    raise ValueError(f"unknown graph kind: {kind}")
