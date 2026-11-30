"""Greedy variance-reduction score and its residual-certified interval.

Score for candidate i, with s_i = A^{-1} e_i and R selecting target rows:
    g_i = ||R s_i||^2 / (sigma^2 + (s_i)_i).

Given an iterate x with true residual r = e_i - A x and lambda_min(A) >= lam:
    ||s_i - x|| <= d = ||r|| / lam
    u - d <= ||R s_i|| <= u + d,                      u = ||R x||
    (s_i)_i = q + r^T A^{-1} r,                       q = 2 x_i - x^T A x
    d_- = max(1/A_ii, q) <= (s_i)_i <= d_+ = q + ||r||^2 / lam
    l_i = max(0, u - d)^2 / (sigma^2 + d_+),   h_i = (u + d)^2 / (sigma^2 + d_-).
All inequalities hold in exact arithmetic; tests check containment numerically.
"""

from __future__ import annotations

import numpy as np


def exact_scores(S: np.ndarray, cand: np.ndarray, targets: np.ndarray, sigma2: float) -> np.ndarray:
    """g for columns S = A^{-1}[:, cand] (n, m) -> (m,)."""
    num = np.sum(S[targets, :] ** 2, axis=0)  # (m,)
    diag = S[cand, np.arange(cand.size)]  # (m,) = (s_i)_i
    return num / (sigma2 + diag)


def point_scores(X: np.ndarray, cand: np.ndarray, targets: np.ndarray, sigma2: float) -> np.ndarray:
    """Plug-in score from approximate columns X (n, m). Same formula, no certificate."""
    return exact_scores(X, cand, targets, sigma2)


def score_intervals(
    X: np.ndarray,
    AX: np.ndarray,
    Rres: np.ndarray,
    cand: np.ndarray,
    targets: np.ndarray,
    A_diag: np.ndarray,
    sigma2: float,
    lam: float,
    diag_bound: str = "quadratic",
    energy_ub: np.ndarray | None = None,
    energy_use: str = "both",
) -> tuple[np.ndarray, np.ndarray]:
    """Certified [l, h] for each column. X, AX, Rres are (n, m); returns two (m,) arrays.

    diag_bound="quadratic" uses the bound above (error shrinks with ||r||^2).
    diag_bound="radius" bounds (s_i)_i by x_i +/- d (error shrinks with ||r||): ablation.

    energy_ub (m,): any certified upper bound on the energy error ||s_i - x||_A^2
    (= r^T A^{-1} r = (s_i)_i - q), e.g. Gauss-Radau from the CG coefficients. With
    E = min(||r||^2/lam, energy_ub):
      energy_use="both":        d = sqrt(E/lam) (since ||e||_2^2 <= ||e||_A^2/lam), d_+ = q + E
      energy_use="denominator": only d_+ = q + E (ablation; numerator keeps ||r||/lam).
    With energy_ub=None this reduces exactly to the residual bounds.
    """
    if energy_use not in {"both", "denominator"}:
        raise ValueError(f"unknown energy_use: {energy_use}")
    if energy_ub is not None and diag_bound != "quadratic":
        raise ValueError("energy_ub requires diag_bound='quadratic'")
    m = cand.size
    cols = np.arange(m)
    rnorm = np.linalg.norm(Rres, axis=0)  # (m,)
    d = rnorm / lam
    u = np.linalg.norm(X[targets, :], axis=0)  # (m,)
    x_ii = X[cand, cols]
    floor = 1.0 / A_diag[cand]  # 1/A_ii <= (A^{-1})_ii by Cauchy-Schwarz
    if diag_bound == "quadratic":
        q = 2.0 * x_ii - np.einsum("ij,ij->j", X, AX)  # (m,)
        energy = rnorm**2 / lam  # r^T A^{-1} r <= ||r||^2 / lam
        if energy_ub is not None:
            tighter = energy_ub < energy  # (m,); elsewhere keep the residual radius bit-exact
            energy = np.where(tighter, energy_ub, energy)
            if energy_use == "both":
                d = np.where(tighter, np.sqrt(energy / lam), d)  # (m,); never above ||r||/lam
        d_lo = np.maximum(floor, q)
        d_hi = q + energy
    elif diag_bound == "radius":
        d_lo = np.maximum(floor, x_ii - d)
        d_hi = x_ii + d
    else:
        raise ValueError(f"unknown diag_bound: {diag_bound}")
    lo = np.maximum(0.0, u - d) ** 2 / (sigma2 + d_hi)
    hi = (u + d) ** 2 / (sigma2 + d_lo)
    return lo, hi
