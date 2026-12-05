"""Gauss-Radau upper bounds on quadratic forms r^T f(A) r from k Lanczos steps (queue 65, idea 030).

For SPD A with lambda_min(A) >= a > 0 and f(t) = t^{-1} or t^{-2}, write r^T f(A) r as a
Stieltjes integral over the spectral measure of A seen from r (Golub and Meurant, "Matrices,
Moments and Quadrature with Applications", Princeton 2010, ch. 6). k Lanczos steps on r give the
tridiagonal T_k; extending it by one row so that `a` is an eigenvalue gives the Gauss-Radau rule
with a prescribed node at the left end:
    delta solves (T_k - a I) delta = beta_k^2 e_k,   omega = a + delta_k,
    T~ = [[T_k, beta_k e_k], [beta_k e_k^T, omega]],   Q_k(f) = ||r||^2 e_1^T f(T~) e_1.
The quadrature error is f^{(2k+1)}(eta) / (2k+1)! * int (t - a) prod_j (t - theta_j)^2 dmu(t), with
(t - a) >= 0 on the spectrum. Both f = t^{-1} and f = t^{-2} have odd derivatives < 0 on t > 0, so
the error is <= 0 and Q_k(f) >= r^T f(A) r: an UPPER bound, in exact arithmetic, for every k >= 0
(k = 0 gives ||r||^2 f(a), the plain residual bound). Uses here, with A e = r (e = s - x):
    ||e||_A^2 = r^T A^{-1} r <= Q_k(t^{-1}),     ||e||^2 = r^T A^{-2} r <= Q_k(t^{-2}).
The second bounds the 2-norm error directly, so it does not lose the sqrt(kappa) of
||e|| <= ||e||_A / sqrt(a).

Finite precision: plain Lanczos without reorthogonalization. Loss of orthogonality delays but
does not break such quadrature bounds in practice (Strakos and Tichy, ETNA 13 (2002) 56-80); this
is NOT a rounding-certified bound (cf. 020 fp_safe). Tests check containment against exact values.
Work: k sparse products A V, V (n, m), i.e. k matvecs per column.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def lanczos_coefficients(
    A: sp.spmatrix, R: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """k independent Lanczos runs, one per column of R (n, m).

    Returns (beta0 (m,), alpha (m, k), beta (m, k)): beta0 = ||r||, T_k has diagonal alpha and
    off-diagonal beta[:, :k-1]; beta[:, k-1] couples to the next (Radau) row. A column that breaks
    down (invariant Krylov space, beta ~ 0) is decoupled: beta = 0 from then on, so its Gauss rule
    is already exact; its later alphas are fillers (set to NaN here, replaced by the caller).
    """
    n, m = R.shape
    beta0 = np.linalg.norm(R, axis=0)  # (m,)
    alpha = np.full((m, k), np.nan)
    beta = np.zeros((m, k))
    live = beta0 > 0
    inv = np.zeros(m)
    np.divide(1.0, beta0, out=inv, where=live)  # dead columns get scale 0 (stay zero vectors)
    V = R * inv  # (n, m)
    V_prev = np.zeros((n, m))
    b_prev = np.zeros(m)
    tmp = np.empty((n, m))
    for j in range(k):
        if not live.any():
            break
        W = np.asarray(A @ V)  # (n, n) @ (n, m) -> (n, m); dead columns are 0
        a_j = np.einsum("ij,ij->j", V, W)  # (m,)
        # In-place three-term recurrence (no full-size temporaries besides `tmp`).
        np.multiply(V, a_j, out=tmp)
        W -= tmp
        np.multiply(V_prev, b_prev, out=tmp)
        W -= tmp
        b_j = np.sqrt(np.einsum("ij,ij->j", W, W))  # (m,)
        alpha[live, j] = a_j[live]
        # Breakdown test relative to the column scale (A's norm ~ max |alpha| so far).
        scale = np.nanmax(np.abs(alpha[:, : j + 1]), axis=1, initial=0.0)
        brk = live & (b_j <= 1e-13 * np.maximum(scale, 1e-300))
        b_j[~live | brk] = 0.0
        beta[:, j] = b_j
        live &= ~brk
        inv = np.zeros(m)
        np.divide(1.0, b_j, out=inv, where=live)
        W *= inv  # next Lanczos vector; broken-down / dead columns become 0
        V_prev, V = V, W
        b_prev = b_j
    return beta0, alpha, beta


def radau_bounds(
    beta0: np.ndarray, alpha: np.ndarray, beta: np.ndarray, a: float
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Radau upper bounds (Q(t^-1), Q(t^-2)), each (m,), from Lanczos coefficients."""
    m, k = alpha.shape
    if k == 0:
        return beta0**2 / a, beta0**2 / a**2
    # Fillers after breakdown: any value > a keeps T_k - aI invertible; the block is decoupled.
    al = np.where(np.isnan(alpha), a + 1.0, alpha)  # (m, k)
    T = np.zeros((m, k + 1, k + 1))
    idx = np.arange(k)
    T[:, idx, idx] = al
    T[:, idx[:-1], idx[:-1] + 1] = beta[:, : k - 1]
    T[:, idx[:-1] + 1, idx[:-1]] = beta[:, : k - 1]
    rhs = np.zeros((m, k))
    rhs[:, -1] = beta[:, -1] ** 2
    delta = np.linalg.solve(T[:, :k, :k] - a * np.eye(k), rhs[:, :, None])[:, :, 0]  # (m, k)
    T[:, k, k] = a + delta[:, -1]
    T[:, k - 1, k] = beta[:, -1]
    T[:, k, k - 1] = beta[:, -1]
    theta, U = np.linalg.eigh(T)  # (m, k+1), (m, k+1, k+1): Radau nodes, one equals a
    # Nodes are >= a in exact arithmetic. No clamping: a node rounded slightly below a only
    # raises 1/theta, i.e. errs on the conservative side (a > 0 keeps theta > 0).
    w = beta0[:, None] ** 2 * U[:, 0, :] ** 2  # (m, k+1) quadrature weights
    return np.sum(w / theta, axis=1), np.sum(w / theta**2, axis=1)


def radau_error_bounds(
    A: sp.spmatrix, R: np.ndarray, k: int, a: float
) -> tuple[np.ndarray, np.ndarray]:
    """Residuals R (n, m) of A e = r -> (energy_up >= r^T A^{-1} r, err_up >= ||e||), (m,) each."""
    beta0, alpha, beta = lanczos_coefficients(A, R, k)
    q1, q2 = radau_bounds(beta0, alpha, beta, a)
    return q1, np.sqrt(q2)


def radau_radius(
    A: sp.spmatrix, R: np.ndarray, k: int, lam: float
) -> tuple[np.ndarray, np.ndarray]:
    """Radius d >= ||e||, energy bound >= r^T A^{-1} r; residuals R (n, m), lam <= lam_min.

    d = min(||r|| / lam, sqrt(Q_k(t^-2)), sqrt(Q_k(t^-1) / lam)); all three are valid upper bounds.
    """
    energy, err = radau_error_bounds(A, R, k, lam)  # (m,) each
    d_res = np.linalg.norm(R, axis=0) / lam  # (m,)
    return np.minimum(d_res, np.minimum(err, np.sqrt(energy / lam))), energy
