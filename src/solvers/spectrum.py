"""Extreme eigenvalues of the (preconditioned) posterior precision, for analysis only.

CG's energy error after k steps is at most 2 rho^k times the initial one, with
rho = (sqrt(kappa) - 1) / (sqrt(kappa) + 1). Recording kappa lets the gap analysis
compare measured iterations per decade of gap with the bound's ln(10) / -ln(rho).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# Below this a dense eigvalsh is exact and fast enough (n=2923: ~3 s). Raised from 2048 for the
# real-station graph (011), where ARPACK's largest-eigenvalue run hit its iteration cap.
DENSE_MAX_N = 4096


def _extremes(B: sp.csr_matrix) -> tuple[float, float]:
    n = B.shape[0]
    if n <= DENSE_MAX_N:
        ev = np.linalg.eigvalsh(B.toarray())  # (n,)
        return float(ev[0]), float(ev[-1])
    hi = spla.eigsh(B, k=1, which="LA", return_eigenvectors=False)[0]
    lo = spla.eigsh(B, k=1, sigma=0.0, which="LM", return_eigenvectors=False)[0]
    return float(lo), float(hi)


def cg_rate(kappa: float) -> float:
    """Chebyshev contraction factor per CG step for condition number kappa."""
    s = np.sqrt(kappa)
    return float((s - 1.0) / (s + 1.0))


def condition_numbers(A: sp.csr_matrix) -> dict[str, float]:
    """kappa(A) and kappa(D^-1/2 A D^-1/2) (Jacobi-preconditioned)."""
    d = 1.0 / np.sqrt(A.diagonal())  # (n,)
    out = {}
    for name, B in (("none", A), ("jacobi", sp.diags(d) @ A @ sp.diags(d))):
        lo, hi = _extremes(sp.csr_matrix(B))
        out[f"kappa_{name}"] = hi / lo
    return out
