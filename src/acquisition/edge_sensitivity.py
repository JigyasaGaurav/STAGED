"""Adjoint sensitivity of greedy scores to graph edge weights (068, Codex 12-07c idea 1).

Precision A = s (L(W) + tau I) + sigma^-2 diag(1_O), so A = A_fixed + sum_e a_e b_e b_e',
b_e = e_u - e_v, a_e = s w_e. With C = A^{-1}, x_i = C e_i, targets T (W_T = diag(1_T)):
    g_i = q_i / d_i,  q_i = ||x_i[T]||^2,  d_i = sigma2 + C_ii.
dC/da_e = -C b_e b_e' C gives, with the adjoint y_i = C W_T x_i (one extra solve),
    dq_i/da_e = -2 (b_e'x_i)(b_e'y_i),  dd_i/da_e = -(b_e'x_i)^2,
    dg_i/dlog w_e = a_e [q_i (b_e'x_i)^2 - 2 d_i (b_e'x_i)(b_e'y_i)] / d_i^2.
So the gradient of every candidate's score over ALL edges costs two solves (x_i, y_i).
Dense here (station panels have m ~ 100); the formula only needs the two vectors.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.acquisition.failure import observe_cov


def edge_list(W: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upper-triangle edges (u, v, w) of a symmetric weight matrix W (m, m)."""
    u, v = np.nonzero(np.triu(W, k=1))
    return u, v, W[u, v]


def precision(
    m: int, u: np.ndarray, v: np.ndarray, w: np.ndarray, s: float, tau: float,
    obs: np.ndarray, sigma2: float,
) -> np.ndarray:  # fmt: skip
    """A = s (L(W) + tau I) + sigma^-2 diag(1_obs) from an edge list. -> (m, m)."""
    A = np.zeros((m, m))
    np.add.at(A, (u, v), -w)
    np.add.at(A, (v, u), -w)
    A[np.diag_indices(m)] = -A.sum(axis=1) + tau
    A *= s
    A[obs, obs] += 1.0 / sigma2
    return A


def score_and_gradient(
    C: np.ndarray, i: int, targets: np.ndarray, sigma2: float,
    u: np.ndarray, v: np.ndarray, a: np.ndarray,
) -> tuple[float, np.ndarray]:  # fmt: skip
    """(g_i, dg_i/dlog w_e for every edge) from C = A^{-1}; a = s w (edge coefficients in A)."""
    x = C[:, i]  # (m,)
    wx = np.zeros_like(x)
    wx[targets] = x[targets]
    y = C @ wx  # (m,) adjoint solve A y = W_T x
    return gradient_from_vectors(x, y, i, targets, sigma2, u, v, a)


def gradient_from_vectors(
    x: np.ndarray, y: np.ndarray, i: int, targets: np.ndarray, sigma2: float,
    u: np.ndarray, v: np.ndarray, a: np.ndarray,
) -> tuple[float, np.ndarray]:  # fmt: skip
    """(g_i, dg_i/dlog w_e) from x = A^{-1} e_i and the adjoint y = A^{-1} W_T x, each (n,).

    Works with approximate x, y too (072 tie tolerance uses PCG iterates); then the
    result is a plug-in estimate, not a bound."""
    q, d = float(x[targets] @ x[targets]), sigma2 + float(x[i])
    bx, by = x[u] - x[v], y[u] - y[v]  # (E,)
    return q / d, a * (q * bx**2 - 2.0 * d * bx * by) / d**2


def sparse_edges(A: sp.spmatrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Edges (u < v) and a_e = -A_uv of a graph precision A = A_fixed + sum_e a_e b_e b_e'."""
    U = sp.triu(A, k=1).tocoo()
    return U.row, U.col, -U.data


def greedy_set(
    C0: np.ndarray, pool: np.ndarray, targets: np.ndarray, sigma2: float, k: int
) -> tuple[list[int], float]:
    """Exact greedy k-set and its variance reduction F(S) = sum_T (C0 - C_S)_tt."""
    from src.acquisition.failure import greedy_picks

    S = greedy_picks(C0, pool, targets, sigma2, k)
    return S, variance_reduction(C0, S, targets, sigma2)


def variance_reduction(C0: np.ndarray, S: list[int], targets: np.ndarray, sigma2: float) -> float:
    """F(S) = sum_{t in T} (C0 - C_S)_tt by sequential Sherman-Morrison updates."""
    C = C0.copy()
    for j in S:
        observe_cov(C, int(j), sigma2)
    return float(np.sum(np.diag(C0)[targets] - np.diag(C)[targets]))
