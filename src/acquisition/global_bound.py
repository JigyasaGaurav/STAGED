"""Certificate for the whole greedy set, not only the next pick (idea 031).

Objective: F(S) = tr[W (A_0^{-1} - A_S^{-1})], W = R^T R (diagonal, 0/1 target selector), where
A_S = A_0 + sigma^-2 sum_{i in S} e_i e_i^T. The greedy score g_i(S) = F(S + i) - F(S).

Submodularity (needs W diagonal >= 0 and A_0 an M-matrix, true for A_0 = L + tau I + diag(obs)):
with continuous observation precisions z and C = (A_0 + diag z)^{-1} >= 0 entrywise,
    d2F / dz_i dz_j = -2 C_ij (C W C)_ij <= 0,
so integrating over the box between two observation sets gives diminishing returns.

Online bound (Nemhauser-Wolsey-Fisher 1978; Leskovec et al., KDD 2007, "online bound"): for any
prefix S_t and any feasible set S* with |S*| <= k,
    F(S*) <= F(S_t) + sum of the k largest g_i(S_t), i in pool minus S_t
(k, not k - t: S* need not contain S_t). Every prefix gives a bound; take the minimum. With
certified intervals l_i <= g_i <= h_i the bound stays valid with V_t = sum of the chosen h's
in place of F(S_t) and h_i in place of g_i, and F(S_k) >= L_k = sum of the chosen l's.
"""

from __future__ import annotations

import itertools

import numpy as np


def topk_sum(values: np.ndarray, k: int) -> float:
    """Sum of the k largest entries (all of them if fewer than k)."""
    if values.size <= k:
        return float(values.sum())
    return float(np.partition(values, values.size - k)[values.size - k :].sum())


def online_upper(prefix_values: np.ndarray, topk_gains: np.ndarray) -> tuple[float, int]:
    """min_t (F_t + TopSum_t) over prefixes t = 0..T, and the arg-min t. Both inputs (T+1,)."""
    u = prefix_values + topk_gains  # (T+1,)
    t = int(np.argmin(u))
    return float(u[t]), t


def objective(A0: np.ndarray, S: list[int], targets: np.ndarray, sigma2: float) -> float:
    """F(S) by dense inverses (small known-answer checks only). A0 (n, n) dense."""
    A = A0.copy()
    A[S, S] += 1.0 / sigma2
    d0 = np.diag(np.linalg.inv(A0))[targets]
    d1 = np.diag(np.linalg.inv(A))[targets]
    return float(np.sum(d0 - d1))


def brute_force_optimum(
    A0: np.ndarray, pool: np.ndarray, k: int, targets: np.ndarray, sigma2: float
) -> tuple[float, tuple[int, ...]]:
    """max F(S) over all |S| = k subsets of the pool (small n, k only)."""
    best, arg = -np.inf, ()
    for S in itertools.combinations(pool.tolist(), k):
        f = objective(A0, list(S), targets, sigma2)
        if f > best:
            best, arg = f, S
    return best, arg
