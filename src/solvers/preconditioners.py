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


def split_long_edges(
    A: sp.csr_matrix, coords: np.ndarray, radius: float
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Split the off-diagonal entries of A into local and long edges by coordinate length.

    An edge is long when its Euclidean length exceeds `radius` times the median edge length
    (on a grid with a few long links the median is the grid spacing). Returns (A_local, u, v, w):
    A with the long entries a_uv = -w zeroed (diagonal untouched), and the long edges u < v
    with weights w = -a_uv >= 0.
    """
    U = sp.triu(A, k=1).tocoo()
    length = np.linalg.norm(coords[U.row] - coords[U.col], axis=1)  # (n_edges,)
    is_long = length > radius * np.median(length)
    u, v, w = U.row[is_long], U.col[is_long], -U.data[is_long]
    drop = sp.coo_matrix((w, (u, v)), shape=A.shape)
    A_local = (A + drop + drop.T).tocsr()  # a_uv = -w -> 0
    A_local.eliminate_zeros()
    return A_local, u, v, w


class SupportGraph:
    """Support-graph preconditioner: M = P, with P = A minus its long edges, factored once.

    A = L_G + D (D = tau I + observation diagonal) with L_G a weighted Laplacian. Removing the
    Laplacian of the long edges gives P = A - sum_e w_e b_e b_e^T (b_e = e_u - e_v), so
    A = P + U U^T with U = [sqrt(w_e) b_e] and P^{-1} A has eigenvalues >= 1 (drop mode).
    `lump` keeps the dropped weight on the diagonal instead (only the off-diagonals are removed):
    P = A + sum_e w_e (e_u + e_v)(e_u + e_v)^T >= A, eigenvalues of P^{-1} A in (0, 1].
    Both P are SPD (lambda_min(P) >= tau in drop mode), so PCG and the certificate (which uses
    only A's lambda_min floor) are unchanged. P has only local edges, so its nested-dissection
    factor stays small (049: the long edges are what blow up the fill). Apply = two triangular
    solves with the factor of P; cost per apply in matvec equivalents = Cholesky solve flops /
    (2 nnz(A)); the one-time factor flops are reported as setup_flops.
    """

    name = "support"

    def __init__(
        self, A: sp.csr_matrix, coords: np.ndarray, radius: float, mode: str, ordering: str
    ) -> None:
        from src.solvers.direct import factorize

        if mode not in ("drop", "lump"):
            raise ValueError(f"unknown support mode {mode!r}")
        P, u, v, w = split_long_edges(A, coords, radius)
        if mode == "lump":
            P = (P + sp.coo_matrix((w, (u, u)), shape=A.shape)
                 + sp.coo_matrix((w, (v, v)), shape=A.shape)).tocsr()  # fmt: skip
        else:  # drop: also remove the long edges' diagonal contribution
            n = A.shape[0]
            d = (np.bincount(u, w, n) + np.bincount(v, w, n)).astype(np.float64)  # (n,)
            P = (P - sp.diags(d)).tocsr()
        self.fac = factorize(P, ordering)
        self.n_long = int(u.size)
        self.matvec_equiv = self.fac.chol_solve_flops_per_rhs / (2.0 * A.nnz)
        self.setup_flops = self.fac.chol_factor_flops
        self.info = {
            "precond_n_long": self.n_long,
            "precond_factor_nnz": self.fac.chol_nnz,
            "precond_factor_seconds": self.fac.setup_seconds,
            "precond_setup_flops": self.setup_flops,
            "precond_matvec_equiv": self.matvec_equiv,
        }

    def apply(self, R: np.ndarray) -> np.ndarray:
        perm = self.fac.perm
        if perm is None:
            return self.fac.lu.solve(np.ascontiguousarray(R))  # type: ignore[attr-defined]
        Z = np.empty_like(R)
        Z[perm] = self.fac.lu.solve(np.ascontiguousarray(R[perm]))  # type: ignore[attr-defined]
        return Z


def build_preconditioner(
    cfg: dict[str, Any], A: sp.csr_matrix, coords: np.ndarray | None = None
) -> Preconditioner:
    """Build cfg["kind"]; `support` needs node coordinates (to tell long from local edges)."""
    kind = cfg["kind"]
    if kind == "none":
        return Identity()
    if kind == "jacobi":
        return Jacobi(A)
    if kind == "ssor":
        return SSOR(A, float(cfg.get("omega", 1.0)))
    if kind == "amg":
        return AMG(A, int(cfg.get("max_coarse", 10)))
    if kind == "support":
        if coords is None:
            raise ValueError("support preconditioner needs node coordinates")
        return SupportGraph(
            A, coords, float(cfg.get("radius", 1.5)), cfg.get("mode", "drop"),
            cfg.get("ordering", "ND_METIS"),
        )  # fmt: skip
    raise ValueError(f"unknown preconditioner: {kind}")
