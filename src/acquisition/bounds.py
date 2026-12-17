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
    radius: np.ndarray | None = None,
    energy_ub: np.ndarray | None = None,
    energy_use: str = "both",
) -> tuple[np.ndarray, np.ndarray]:
    """Certified [l, h] for each column. X, AX, Rres are (n, m); returns two (m,) arrays.

    diag_bound="quadratic" uses the bound above (error shrinks with ||r||^2).
    diag_bound="radius" bounds (s_i)_i by x_i +/- d (error shrinks with ||r||): ablation.
    radius: optional (m,) bound d >= ||s_i - x|| replacing ||r|| / lam (e.g. the exact error
    norm in an oracle audit). Then r^T A^{-1} r = e^T r <= ||r|| d (Cauchy-Schwarz, A e = r).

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
    d = rnorm / lam if radius is None else radius
    u = np.linalg.norm(X[targets, :], axis=0)  # (m,)
    x_ii = X[cand, cols]
    floor = 1.0 / A_diag[cand]  # 1/A_ii <= (A^{-1})_ii by Cauchy-Schwarz
    if diag_bound == "quadratic":
        q = 2.0 * x_ii - np.einsum("ij,ij->j", X, AX)  # (m,)
        energy = rnorm**2 / lam if radius is None else rnorm * radius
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


# ---------------------------------------------------------------------------
# Rounding-aware ("fp-safe") certificate.
#
# Standard model fl(a op b) = (a op b)(1 + delta), |delta| <= u = 2^-53, gamma_k = k u / (1 - k u)
# (Higham, Accuracy and Stability of Numerical Algorithms, ch. 3). The certificate is for
# the STORED matrix A (what the code factorizes / multiplies), not the real-number model;
# the model-vs-stored gap is a weight perturbation of relative size ~u (see 018).
#
#  (R) computed residual r^ = fl(e - fl(A x)) with k = max nonzeros per row:
#      |r^ - (e - A x)| <= eta = gamma_{k+1} (|e| + |A| |x|)            (componentwise)
#      so ||r|| <= ||r^|| + ||eta||.
#  (G) Gershgorin on the stored A (nonpositive off-diagonals, diagonally dominant):
#      lambda_min(A) >= min_i (A_ii - sum_{j != i} |A_ij|); the computed row value is off by
#      at most gamma_k sum_j |A_ij|, which we subtract. This replaces the exact-model floor tau.
#  (Q) q = 2 x_i - x^T A x = x_i + x^T r (true r): |q - fl(x_i + x^T r^)| <=
#      |x|^T eta + gamma_{n+1} (|x_i| + |x|^T |r^|).
# Every derived quantity is then pushed outward by a gamma_c factor covering the few
# remaining flops (norms: gamma_{n+1}; the closing ratio: gamma_8).
# ---------------------------------------------------------------------------

UNIT_ROUNDOFF = 2.0**-53


def gamma(k: int | float) -> float:
    """gamma_k = k u / (1 - k u) in double precision."""
    ku = float(k) * UNIT_ROUNDOFF
    if ku >= 1.0:
        raise ValueError("gamma_k undefined: k u >= 1")
    return ku / (1.0 - ku)


def abs_row_stats(A) -> tuple[np.ndarray, int]:
    """Row sums of |A| (n,) and the max nonzeros per row."""
    absA = abs(A)
    rowabs = np.asarray(absA.sum(axis=1)).ravel()  # (n,)
    k = int(np.diff(A.indptr).max()) if A.nnz else 1
    return rowabs, k


def gershgorin_floor(A) -> float:
    """Certified lower bound on lambda_min of the stored symmetric csr matrix A (rule G)."""
    rowabs, k = abs_row_stats(A)
    diag = A.diagonal()  # (n,)
    c_hat = 2.0 * diag - rowabs  # A_ii - sum_{j != i} |A_ij| (diag > 0 assumed)
    # rowabs carries error <= gamma_k rowabs; 2 diag - rowabs adds one more rounding.
    lam = float(np.min(c_hat - gamma(k + 2) * (rowabs + 2.0 * diag)))
    if not np.all(diag > 0) or lam <= 0.0:
        raise ValueError(f"Gershgorin floor not positive ({lam:.3e}); no fp-safe certificate")
    return lam


def residual_error_norm(
    A,
    X: np.ndarray,
    cand: np.ndarray,
    mode: str = "cheap",
    stats: tuple[np.ndarray, int] | None = None,
) -> np.ndarray:
    """Upper bound on ||eta_j||_2 (m,) for rule (R), right-hand sides e_{cand_j}.

    mode="exact" forms |A| |X| (one extra sparse product per column).
    mode="cheap" uses (|A||x|)_i <= rowabs_i * ||x||_inf, which gives the closed form
    ||eta_j||^2 = g^2 (||x_j||_inf^2 ||rowabs||^2 + 2 ||x_j||_inf rowabs_{c_j} + 1):
    no extra product and no (n, m) temporary.
    """
    rowabs, k = stats if stats is not None else abs_row_stats(A)
    n, m = X.shape
    g = gamma(k + 1) * (1.0 + gamma(k + 3))  # (1 + gamma_{k+3}): rounding in forming eta
    if mode == "exact":
        B = abs(A) @ np.abs(X)  # (n, m) = |A||X|
        B[cand, np.arange(m)] += 1.0  # + |e_j|
        return g * np.linalg.norm(B, axis=0) * (1.0 + gamma(n + 2))
    if mode == "cheap":
        xinf = np.abs(X).max(axis=0)  # (m,)
        ra2 = float(rowabs @ rowabs)
        nrm = np.sqrt(xinf**2 * ra2 + 2.0 * xinf * rowabs[cand] + 1.0)  # (m,)
        return g * nrm * (1.0 + gamma(n + 8))  # n + 8: the dot product and the few flops above
    raise ValueError(f"unknown fp_eta mode {mode!r}")


def score_intervals_fp(
    X: np.ndarray,
    Rres: np.ndarray,
    eta_norm: np.ndarray,
    cand: np.ndarray,
    targets: np.ndarray,
    A_diag: np.ndarray,
    sigma2: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rounding-aware version of `score_intervals` (quadratic diag bound).

    X (n, m) iterates, Rres (n, m) computed residuals r^, eta_norm (m,) from
    `residual_error_norm`, lam from `gershgorin_floor`. Returns (lo, hi, ||r^||), each (m,);
    [lo, hi] contains the exact score of the stored matrix whenever the standard model holds.
    The two error dot products of rule (Q) are bounded by Cauchy-Schwarz,
    |x|^T eta <= ||x|| ||eta|| and |x|^T |r^| <= ||x|| ||r^||, to avoid (n, m) temporaries.
    """
    n, m = X.shape
    cols = np.arange(m)
    g_n = gamma(n + 1)
    rhat = np.linalg.norm(Rres, axis=0)  # (m,)
    xnorm = np.linalg.norm(X, axis=0) * (1.0 + g_n)  # (m,), rounded up
    # ||r|| <= ||r^|| + ||eta||, each norm computed with relative error <= gamma_{n+1}.
    rup = (rhat * (1.0 + g_n) + eta_norm) * (1.0 + gamma(2))  # (m,)
    d = rup / lam * (1.0 + gamma(2))
    g_t = gamma(targets.size + 1)
    u_hat = np.linalg.norm(X[targets, :], axis=0)  # (m,)
    u_lo, u_hi = u_hat * (1.0 - g_t), u_hat * (1.0 + g_t)
    x_ii = X[cand, cols]
    q_hat = x_ii + np.einsum("ij,ij->j", X, Rres)  # (m,) = x_i + x^T r^
    dot_err = g_n * (np.abs(x_ii) + xnorm * rhat * (1.0 + g_n))  # (m,)
    dq = (xnorm * eta_norm + dot_err) * (1.0 + gamma(4))  # (m,)
    floor = (1.0 / A_diag[cand]) * (1.0 - gamma(1))  # 1/A_ii rounded down
    d_lo = np.maximum(floor, (q_hat - dq) * (1.0 - gamma(1)))
    d_hi = (q_hat + dq + rup**2 / lam) * (1.0 + gamma(4))
    g_c = gamma(8)  # remaining flops in the closing ratio
    lo = np.maximum(0.0, u_lo - d) ** 2 / (sigma2 + d_hi) * (1.0 - g_c)
    hi = (u_hi + d) ** 2 / (sigma2 + d_lo) * (1.0 + g_c)
    return lo, hi, rhat
