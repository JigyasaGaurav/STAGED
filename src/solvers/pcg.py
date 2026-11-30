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
        radau_mu: float | None = None,
    ) -> None:
        """radau_mu: a certified lower bound on lambda_min(M^{-1/2} A M^{-1/2}). If given,
        track the Gauss-Radau upper bound on the energy error ||x* - x_k||_A^2 per column."""
        self.A, self.M, self.work = A, M, work
        n, m = B.shape
        self.X = np.zeros((n, m)) if X0 is None else X0.copy()  # (n, m)
        self.R = B - A @ self.X if X0 is not None else B.copy()  # (n, m) recursive residual
        if X0 is not None:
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
        # Gauss-Radau (prescribed node mu below the spectrum) via the CG coefficients
        # (Meurant and Tichy): ||x* - x_k||_A^2 <= gamma_k * rho_k with gamma_0 = 1/mu,
        # gamma_{k+1} = (gamma_k - alpha_k) / (mu (gamma_k - alpha_k) + beta_{k+1}).
        # Exact-arithmetic bound; late iterations can lose it numerically, so a column whose
        # gamma becomes non-finite or non-positive is marked NaN and callers fall back.
        self.radau_mu = radau_mu
        self.gamma = np.full(m, np.nan if radau_mu is None else 1.0 / radau_mu)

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
            if self.radau_mu is not None:
                g = self.gamma[c] - alpha  # (|c|,)
                with np.errstate(divide="ignore", invalid="ignore"):
                    g = g / (self.radau_mu * g + beta)
                g[~np.isfinite(g) | (g <= 0)] = np.nan
                self.gamma[c] = g
            self.Z[:, c] = Z
            self.P[:, c] = Z + beta * P
            self.rho[c] = rho_new
            self.iters[c] += 1
            self.done[c] |= rho_new <= self.rho_stop[c]

    def energy_upper(self, cols: np.ndarray) -> np.ndarray:
        """Gauss-Radau bound on ||x* - x||_A^2 for the given columns; inf where unavailable."""
        ub = self.gamma[cols] * self.rho[cols]  # (|cols|,)
        return np.where(np.isfinite(ub), ub, np.inf)

    def true_residual(self, cols: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Recompute r = b - A x for the given columns (counted as check work).

        Returns (AX, R) restricted to `cols`, each (n, |cols|).
        """
        AX = self.A @ self.X[:, cols]  # (n, |cols|)
        self.work.matvecs += cols.size
        self.work.check_matvecs += cols.size
        return AX, B - AX
