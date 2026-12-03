"""SPD preconditioners for PCG. Each maps a block of residuals (n, k) -> (n, k)."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee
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


ORDERINGS = ("natural", "rcm", "random")


def node_ordering(A: sp.csr_matrix, kind: str, seed: int = 0) -> np.ndarray:
    """Permutation p (n,) so that A[p][:, p] is the matrix the sweep runs over.

    natural: index order of the graph builder. rcm: reverse Cuthill-McKee (bandwidth
    reduction, scipy.sparse.csgraph). random: uniform permutation from `seed` (control
    with no locality at all).
    """
    n = A.shape[0]
    if kind == "natural":
        return np.arange(n)
    if kind == "rcm":
        return np.asarray(reverse_cuthill_mckee(A.tocsr(), symmetric_mode=True), dtype=np.int64)
    if kind == "random":
        return np.random.default_rng(seed).permutation(n)
    raise ValueError(f"unknown ordering: {kind} (choose from {ORDERINGS})")


class SSOR:
    """Symmetric SOR: M = (D + wL) D^{-1} (D + wU) / (w (2 - w)), SPD for 0 < w < 2.

    Applied with two sparse triangular solves per column, so it costs roughly two
    extra sparse products per PCG iteration. That cost is logged separately.

    With an ordering p the sweeps run over B = P A P^T (P e_i = e_{p_i}) and the
    preconditioner is M_p = P^T M(B) P, still SPD, so PCG and the residual-based
    certificate (true residual of A, lambda_min(A)) are unchanged; only the iterates differ.
    """

    name = "ssor"

    def __init__(
        self, A: sp.csr_matrix, omega: float, ordering: str = "natural", order_seed: int = 0
    ) -> None:
        if not 0.0 < omega < 2.0:
            raise ValueError("SSOR needs 0 < omega < 2")
        self.perm = node_ordering(A, ordering, order_seed)  # (n,)
        self.identity_perm = bool(np.array_equal(self.perm, np.arange(A.shape[0])))
        B = A if self.identity_perm else A.tocsr()[self.perm][:, self.perm]
        d = B.diagonal()
        self.d = d
        self.omega = omega
        self.ordering = ordering
        self.lower = (sp.diags(d) + omega * sp.tril(B, k=-1)).tocsr()
        self.upper = (sp.diags(d) + omega * sp.triu(B, k=1)).tocsr()

    def apply(self, R: np.ndarray) -> np.ndarray:
        Rp = R if self.identity_perm else R[self.perm]  # (n, k), rows in sweep order
        y = spsolve_triangular(self.lower, Rp, lower=True)  # (n, k)
        y = self.d[:, None] * y
        z = self.omega * (2.0 - self.omega) * spsolve_triangular(self.upper, y, lower=False)
        if self.identity_perm:
            return z
        out = np.empty_like(z)
        out[self.perm] = z  # (n, k), back to graph order
        return out

    def spectral_floor(self, lam_floor: float) -> float:
        raise NotImplementedError("no certified spectral floor for SSOR-preconditioned CG yet")


def build_preconditioner(cfg: dict[str, Any], A: sp.csr_matrix) -> Preconditioner:
    kind = cfg["kind"]
    if kind == "none":
        return Identity()
    if kind == "jacobi":
        return Jacobi(A)
    if kind == "ssor":
        return SSOR(
            A,
            float(cfg.get("omega", 1.0)),
            ordering=str(cfg.get("ordering", "natural")),
            order_seed=int(cfg.get("order_seed", 0)),
        )
    raise ValueError(f"unknown preconditioner: {kind}")
