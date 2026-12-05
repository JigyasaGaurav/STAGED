"""Single-sensor failure audit of a selected design (idea 034).

F(S) = tr[W (A_0^{-1} - A_S^{-1})], W = R^T R, A_S = A_0 + sigma^-2 sum_{i in S} e_i e_i^T.
Removing the measurement at b in S (rank-one downdate of A_S, Sherman-Morrison with C_S = A_S^{-1}):
    C_{S-b} = C_S + C_S e_b e_b^T C_S / (sigma2 - (C_S)_bb),
so the lost variance reduction is
    d_b = F(S) - F(S - b) = ||R C_S e_b||^2 / (sigma2 - (C_S)_bb).
(C_S)_bb < sigma2 always, since (C_S)_bb = 1 / (1/c + 1/sigma2) for c = (C_{S-b})_bb > 0.
Under the submodularity of 031 (M-matrix A_0, diagonal W >= 0), sum_b d_b <= F(S), so a uniformly
random single failure keeps >= 1 - 1/|S| of F(S) in expectation.
Dense covariance tracking is used: the audit runs on graphs with n of a few thousand.
"""

from __future__ import annotations

import numpy as np


def observe_cov(C: np.ndarray, j: int, sigma2: float) -> None:
    """In place C <- (C^{-1} + sigma^-2 e_j e_j^T)^{-1} (Sherman-Morrison). C (n, n) symmetric."""
    c = C[:, j].copy()  # (n,)
    C -= np.outer(c, c) / (sigma2 + c[j])


def gains(C: np.ndarray, cand: np.ndarray, targets: np.ndarray, sigma2: float) -> np.ndarray:
    """Exact greedy scores g_i = ||R C e_i||^2 / (sigma2 + C_ii) for i in cand. -> (m,)"""
    num = np.einsum("tm,tm->m", C[np.ix_(targets, cand)], C[np.ix_(targets, cand)])
    return num / (sigma2 + C[cand, cand])


def greedy_picks(
    C0: np.ndarray, pool: np.ndarray, targets: np.ndarray, sigma2: float, steps: int
) -> list[int]:
    """Exact greedy path (dense covariance, Sherman-Morrison updates); C0 is not modified."""
    C, cand, picks = C0.copy(), pool.copy(), []
    for _ in range(steps):
        b = int(cand[np.argmax(gains(C, cand, targets, sigma2))])
        picks.append(b)
        observe_cov(C, b, sigma2)
        cand = cand[cand != b]
    return picks


def failure_losses(
    C_S: np.ndarray, S: np.ndarray, targets: np.ndarray, sigma2: float
) -> np.ndarray:
    """d_b = F(S) - F(S - b) for every b in S, from C_S = A_S^{-1}. -> (|S|,)"""
    num = np.einsum("tk,tk->k", C_S[np.ix_(targets, S)], C_S[np.ix_(targets, S)])
    return num / (sigma2 - C_S[S, S])


def objective_dense(A0: np.ndarray, S: np.ndarray, targets: np.ndarray, sigma2: float) -> float:
    """F(S) by explicit dense inverses (reference for tests / spot checks). A0 (n, n)."""
    A = A0.copy()
    A[S, S] += 1.0 / sigma2
    return float(np.sum(np.diag(np.linalg.inv(A0))[targets] - np.diag(np.linalg.inv(A))[targets]))
