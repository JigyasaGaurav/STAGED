"""Realized (not expected) benefit of observing a design S (idea 039 follow-up, queue 97).

Field f ~ N(0, C) on the current posterior (C = A^{-1}), targets T (R = rows T of I), new noisy
observations y = H f + eps at the k nodes of S, eps ~ N(0, sigma2 I). Posterior-mean prediction of
f_T before (0) and after (K y). The realized benefit is
    D = ||f_T||^2 - ||f_T - K_T y||^2,      K_T = C[T, S] M^{-1},   M = C[S, S] + sigma2 I.
With U = C[T, S] M^{-1/2} (|T|, k): K_T y = U z with z = M^{-1/2} y ~ N(0, I_k), and the error
e = f_T - U z is independent of z with covariance B = C[T, T] - U U^T. Hence
    D = z^T G z + 2 z^T U^T e  =_d  z^T G z + 2 sqrt(z^T J z) xi,
    G = U^T U,  J = U^T B U,  xi ~ N(0, 1) independent of z,
so E D = tr G = F(S) (the greedy objective) and Var D = 2 tr(G^2) + 4 tr(J).
The law needs only k x k matrices; sampling it is cheap. It assumes the GP model is correct.
"""

from __future__ import annotations

import numpy as np


def benefit_law(
    C: np.ndarray, S: np.ndarray, targets: np.ndarray, sigma2: float
) -> tuple[np.ndarray, np.ndarray]:
    """(G, J), each (k, k), of the realized-benefit law for design S (module docstring)."""
    M = C[np.ix_(S, S)] + sigma2 * np.eye(S.size)  # (k, k)
    w, V = np.linalg.eigh(M)
    Mih = (V / np.sqrt(w)) @ V.T  # M^{-1/2}, (k, k)
    U = C[np.ix_(targets, S)] @ Mih  # (|T|, k)
    G = U.T @ U  # (k, k)
    CU = C[np.ix_(targets, targets)] @ U  # (|T|, k)
    J = U.T @ CU - G @ G  # U^T (C_TT - U U^T) U
    J = 0.5 * (J + J.T)  # symmetrize (rounding only)
    return 0.5 * (G + G.T), J


def sample_benefit(G: np.ndarray, J: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """n draws of D = z^T G z + 2 sqrt(z^T J z) xi. -> (n,)"""
    k = G.shape[0]
    z = rng.standard_normal((n, k))  # (n, k)
    q = np.einsum("nk,kl,nl->n", z, J, z)
    # J is PSD in exact arithmetic; clip tiny negative rounding before the square root.
    return np.einsum("nk,kl,nl->n", z, G, z) + 2.0 * np.sqrt(
        np.maximum(q, 0.0)
    ) * rng.standard_normal(n)


def benefit_moments(G: np.ndarray, J: np.ndarray) -> tuple[float, float]:
    """Exact (E D, Var D) = (tr G, 2 tr G^2 + 4 tr J)."""
    return float(np.trace(G)), float(2.0 * np.sum(G * G) + 4.0 * np.trace(J))
