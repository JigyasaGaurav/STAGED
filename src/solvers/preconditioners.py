"""SPD preconditioners for PCG. Each maps a block of residuals (n, k) -> (n, k)."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve_triangular


class Preconditioner(Protocol):
    name: str

    def apply(self, R: np.ndarray) -> np.ndarray: ...


class Identity:
    name = "none"

    def apply(self, R: np.ndarray) -> np.ndarray:
        return R.copy()


class Jacobi:
    """M = diag(A)."""

    name = "jacobi"

    def __init__(self, A: sp.csr_matrix) -> None:
        self.inv_diag = 1.0 / A.diagonal()  # (n,)

    def apply(self, R: np.ndarray) -> np.ndarray:
        return self.inv_diag[:, None] * R  # (n, k)


class ConstantCoarse:
    """Jacobi with a one-vector coarse space u = 1/sqrt(n) (the soft mode of L + tau I).

    balancing (Mandel's BNN / A-DEF2 form):  M^-1 = P^T D^-1 P + u u^T / a
    additive:                                M^-1 = D^-1 + u u^T / a
    with a = u^T A u, P = I - A u u^T / a. Both are SPD. Balancing removes the constant
    mode from the PCG spectrum (Frank & Vuik 2001; Tang et al. 2009), so the effective
    condition number drops from ~lambda_max/tau towards ~lambda_max/(lambda_2 + tau).
    Cost: one matvec A u at build, O(n k) vector work per apply (no extra sparse product).
    """

    def __init__(self, A: sp.csr_matrix, balancing: bool) -> None:
        n = A.shape[0]
        self.name = "jacobi_bnn" if balancing else "jacobi_add"
        self.inv_diag = 1.0 / A.diagonal()  # (n,)
        self.u = np.full(n, 1.0 / np.sqrt(n))
        self.Au = A @ self.u  # (n,)
        self.a = float(self.u @ self.Au)
        self.balancing = balancing

    def apply(self, R: np.ndarray) -> np.ndarray:
        c = (self.u @ R) / self.a  # (k,) coarse solve u^T r / a
        if not self.balancing:
            return self.inv_diag[:, None] * R + np.outer(self.u, c)  # (n, k)
        Z = self.inv_diag[:, None] * (R - np.outer(self.Au, c))  # D^-1 P r
        return Z - np.outer(self.u, (self.Au @ Z) / self.a) + np.outer(self.u, c)  # P^T ... + u c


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


class AMG:
    """One smoothed-aggregation algebraic multigrid V-cycle (pyamg) as M^{-1}.

    Symmetric smoothing (pyamg's default symmetric Gauss-Seidel pre/post sweeps) keeps the
    V-cycle a symmetric positive definite operator, as PCG requires. Applied column by
    column. Cycle complexity (work per apply in fine-level matvecs) is stored for logging.
    """

    name = "amg"

    def __init__(self, A: sp.csr_matrix, max_coarse: int = 10) -> None:
        import pyamg

        self.ml = pyamg.smoothed_aggregation_solver(
            A.tocsr(), symmetry="symmetric", max_coarse=max_coarse
        )
        self.M = self.ml.aspreconditioner(cycle="V")
        self.cycle_complexity = float(self.ml.cycle_complexity(cycle="V"))

    def apply(self, R: np.ndarray) -> np.ndarray:
        Z = np.empty_like(R)  # (n, k)
        for j in range(R.shape[1]):
            Z[:, j] = self.M.matvec(R[:, j])
        return Z


def build_preconditioner(cfg: dict[str, Any], A: sp.csr_matrix) -> Preconditioner:
    kind = cfg["kind"]
    if kind == "none":
        return Identity()
    if kind == "jacobi":
        return Jacobi(A)
    if kind == "ssor":
        return SSOR(A, float(cfg.get("omega", 1.0)))
    if kind in ("jacobi_bnn", "jacobi_add"):
        return ConstantCoarse(A, balancing=kind == "jacobi_bnn")
    if kind == "amg":
        return AMG(A, int(cfg.get("max_coarse", 10)))
    raise ValueError(f"unknown preconditioner: {kind}")
