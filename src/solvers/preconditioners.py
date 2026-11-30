"""SPD preconditioners for PCG. Each maps a block of residuals (n, k) -> (n, k)."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve_triangular


class Preconditioner(Protocol):
    name: str

    def apply(self, R: np.ndarray) -> np.ndarray: ...

    def spectral_floor(self, lam_floor: float) -> float:
        """Certified lower bound on lambda_min(M^-1/2 A M^-1/2) given lambda_min(A) >= floor."""
        ...


class Identity:
    name = "none"

    def apply(self, R: np.ndarray) -> np.ndarray:
        return R.copy()

    def spectral_floor(self, lam_floor: float) -> float:
        return lam_floor


class Jacobi:
    """M = diag(A)."""

    name = "jacobi"

    def __init__(self, A: sp.csr_matrix) -> None:
        self.inv_diag = 1.0 / A.diagonal()  # (n,)

    def apply(self, R: np.ndarray) -> np.ndarray:
        return self.inv_diag[:, None] * R  # (n, k)

    def spectral_floor(self, lam_floor: float) -> float:
        # Rayleigh quotient: v^T A v / v^T D v >= lam_floor |v|^2 / (max_j D_jj |v|^2).
        return lam_floor * float(self.inv_diag.min())


class SSOR:
    """Symmetric SOR: M = (D + wL) D^{-1} (D + wU) / (w (2 - w)), SPD for 0 < w < 2.

    Applied with two sparse triangular solves per column, so it costs roughly two
    extra sparse products per PCG iteration. That cost is logged separately.
    """

    name = "ssor"

    def __init__(self, A: sp.csr_matrix, omega: float) -> None:
        if not 0.0 < omega < 2.0:
            raise ValueError("SSOR needs 0 < omega < 2")
        d = A.diagonal()
        self.d = d
        self.omega = omega
        self.lower = (sp.diags(d) + omega * sp.tril(A, k=-1)).tocsr()
        self.upper = (sp.diags(d) + omega * sp.triu(A, k=1)).tocsr()

    def apply(self, R: np.ndarray) -> np.ndarray:
        y = spsolve_triangular(self.lower, R, lower=True)  # (n, k)
        y = self.d[:, None] * y
        z = spsolve_triangular(self.upper, y, lower=False)
        return self.omega * (2.0 - self.omega) * z

    def spectral_floor(self, lam_floor: float) -> float:
        raise NotImplementedError("no certified spectral floor for SSOR-preconditioned CG yet")


def build_preconditioner(cfg: dict[str, Any], A: sp.csr_matrix) -> Preconditioner:
    kind = cfg["kind"]
    if kind == "none":
        return Identity()
    if kind == "jacobi":
        return Jacobi(A)
    if kind == "ssor":
        return SSOR(A, float(cfg.get("omega", 1.0)))
    raise ValueError(f"unknown preconditioner: {kind}")
