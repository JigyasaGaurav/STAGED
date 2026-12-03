"""Block preconditioned CG over many right-hand sides with per-column control.

Columns share one sparse product per iteration (A @ P[:, active]) but are otherwise
independent CG runs, so any subset can be advanced, paused, or retired. Work is counted
in single-vector sparse matrix-vector products: a block product on k columns counts k.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from src.solvers.preconditioners import Preconditioner


@dataclass
class WorkCounter:
    matvecs: int = 0  # sparse A-products, including true-residual checks
    check_matvecs: int = 0  # subset of matvecs spent on true-residual checks
    precond_applies: int = 0  # single-column preconditioner applications

    def as_dict(self) -> dict[str, int]:
        return {
            "matvecs": self.matvecs,
            "check_matvecs": self.check_matvecs,
            "precond_applies": self.precond_applies,
        }


class BlockPCG:
    """PCG for A X = B, column j started from X0[:, j] (default zero)."""

    RHO_FLOOR = 1e-60

    def __init__(
        self,
        A: sp.csr_matrix,
        B: np.ndarray,
        M: Preconditioner,
        work: WorkCounter,
        X0: np.ndarray | None = None,
        R0: np.ndarray | None = None,
    ) -> None:
        """R0, if given, must equal B - A X0 (the caller already paid for it)."""
        self.A, self.M, self.work = A, M, work
        n, m = B.shape
        self.X = np.zeros((n, m)) if X0 is None else X0.copy()  # (n, m)
        if X0 is None:
            self.R = B.copy()  # (n, m) recursive residual
        elif R0 is not None:
            self.R = R0.copy()
        else:
            self.R = B - A @ self.X
            work.matvecs += m
        self.Z = M.apply(self.R)  # (n, m)
        work.precond_applies += m
        self.P = self.Z.copy()
        self.rho = np.einsum("ij,ij->j", self.R, self.Z)  # (m,)
        self.iters = np.zeros(m, dtype=int)
        # Freeze a column once r^T M^-1 r has dropped by RHO_FLOOR relative to its start.
        # The true residual saturates near machine precision long before that, so further
        # iterations only drive rho and p^T A p toward underflow (0/0 in alpha).
        self.rho_stop = self.rho * self.RHO_FLOOR
        self.done = self.rho <= 0.0

    @property
    def state_bytes(self) -> int:
        return self.X.nbytes + self.R.nbytes + self.Z.nbytes + self.P.nbytes

    def recursive_norms(self, cols: np.ndarray) -> np.ndarray:
        return np.linalg.norm(self.R[:, cols], axis=0)

    def step(self, cols: np.ndarray, k: int = 1) -> None:
        """Advance the given columns by k CG iterations (frozen columns are skipped)."""
        for _ in range(k):
            c = cols[~self.done[cols]]
            if c.size == 0:
                return
            P = self.P[:, c]
            AP = self.A @ P  # (n, |c|)
            self.work.matvecs += c.size
            pAp = np.einsum("ij,ij->j", P, AP)
            alpha = self.rho[c] / pAp
            self.X[:, c] += alpha * P
            self.R[:, c] -= alpha * AP
            Z = self.M.apply(self.R[:, c])
            self.work.precond_applies += c.size
            rho_new = np.einsum("ij,ij->j", self.R[:, c], Z)
            beta = np.divide(rho_new, self.rho[c], out=np.zeros_like(rho_new), where=rho_new > 0)
            self.Z[:, c] = Z
            self.P[:, c] = Z + beta * P
            self.rho[c] = rho_new
            self.iters[c] += 1
            self.done[c] |= rho_new <= self.rho_stop[c]

    def true_residual(self, cols: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Recompute r = b - A x for the given columns (counted as check work).

        Returns (AX, R) restricted to `cols`, each (n, |cols|).
        """
        AX = self.A @ self.X[:, cols]  # (n, |cols|)
        self.work.matvecs += cols.size
        self.work.check_matvecs += cols.size
        return AX, B - AX
