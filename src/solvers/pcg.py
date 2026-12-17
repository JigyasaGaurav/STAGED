"""Block preconditioned CG over many right-hand sides with per-column control.

Columns share one sparse product per iteration (A @ P[:, active]) but are otherwise
independent CG runs, so any subset can be advanced, paused, or retired. Work is counted
in single-vector sparse matrix-vector products: a block product on k columns counts k.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp

from src.solvers.preconditioners import Preconditioner, build_preconditioner


def col_index(c: np.ndarray) -> slice | np.ndarray:
    """Column index for c: a slice when c is one contiguous increasing run.

    Writing through a slice is ~30x faster than fancy-index scatter on C-ordered state.
    """
    if c.size and c[-1] - c[0] == c.size - 1 and (c.size == 1 or np.all(np.diff(c) == 1)):
        return slice(int(c[0]), int(c[-1]) + 1)
    return c


@dataclass
class WorkCounter:
    matvecs: int = 0  # sparse A-products, including true-residual checks
    check_matvecs: int = 0  # subset of matvecs spent on true-residual checks
    precond_applies: int = 0  # single-column preconditioner applications
    low_matvecs: int = 0  # subset of matvecs done in float32 (mixed precision)
    restarts: int = 0  # mixed precision: refinement restarts (one per column restart)
    # Preconditioners with a per-instance apply cost (support: factor solve flops / 2 nnz(A))
    # set these from their `matvec_equiv` / `info`; < 0 means "use the per-kind table".
    precond_cost: float = -1.0
    precond_info: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, int]:
        return {
            "matvecs": self.matvecs,
            "check_matvecs": self.check_matvecs,
            "precond_applies": self.precond_applies,
            "low_matvecs": self.low_matvecs,
            "restarts": self.restarts,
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
        rho_floor: float | None = None,
        radau_mu: float | None = None,
    ) -> None:
        """R0, if given, must equal B - A X0 (the caller already paid for it).

        The working precision is B's dtype (float64, or float32 inside MixedPCG); A and M
        must produce that dtype too. rho_floor overrides RHO_FLOOR (float32 underflows it).
        radau_mu, if given, must be a lower spectral bound for preconditioned A.
        """
        self.A, self.M, self.work = A, M, work
        if hasattr(M, "matvec_equiv"):
            work.precond_cost = float(M.matvec_equiv)  # type: ignore[attr-defined]
            work.precond_info = dict(M.info)  # type: ignore[attr-defined]
        n, m = B.shape
        self.low = B.dtype == np.float32
        self.X = np.zeros((n, m), dtype=B.dtype) if X0 is None else X0.copy()  # (n, m)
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
        self.rho_floor = self.RHO_FLOOR if rho_floor is None else rho_floor
        self.rho_stop = self.rho * self.rho_floor
        self.done = self.rho <= 0.0
        # Gauss-Radau (prescribed node mu below the spectrum) via the CG coefficients
        # (Meurant and Tichy): ||x* - x_k||_A^2 <= gamma_k * rho_k with gamma_0 = 1/mu,
        # gamma_{k+1} = (gamma_k - alpha_k) / (mu (gamma_k - alpha_k) + beta_{k+1}).
        # Exact-arithmetic bound; late iterations can lose it numerically, so a column whose
        # gamma becomes non-finite or non-positive is marked NaN and callers fall back.
        self.radau_mu = radau_mu
        self.gamma = None if radau_mu is None else np.full(m, 1.0 / radau_mu)

    def reset(self, cols: np.ndarray, R: np.ndarray) -> None:
        """Restart the given columns from X = 0 with residual (= right-hand side) R.

        Iteration counts are kept (they measure total work per column).
        """
        self.X[:, cols] = 0.0
        self.R[:, cols] = R
        Z = self.M.apply(R)  # (n, |cols|)
        self.work.precond_applies += cols.size
        self.Z[:, cols] = Z
        self.P[:, cols] = Z
        rho = np.einsum("ij,ij->j", R, Z)
        self.rho[cols] = rho
        self.rho_stop[cols] = rho * self.rho_floor
        self.done[cols] = rho <= 0.0
        if self.gamma is not None:
            self.gamma[cols] = 1.0 / self.radau_mu

    def iterate(self, cols: np.ndarray) -> np.ndarray:
        return np.take(self.X, cols, axis=1)  # (n, |cols|)

    def full_iterate(self) -> np.ndarray:
        return self.X

    def after_check(self, cols: np.ndarray, R_true: np.ndarray) -> None:
        """Hook called with fresh true residuals; plain PCG does nothing."""

    @property
    def state_bytes(self) -> int:
        gamma_bytes = 0 if self.gamma is None else self.gamma.nbytes
        return self.X.nbytes + self.R.nbytes + self.Z.nbytes + self.P.nbytes + gamma_bytes

    def recursive_norms(self, cols: np.ndarray) -> np.ndarray:
        return np.linalg.norm(self.R[:, cols], axis=0)

    def step(self, cols: np.ndarray, k: int = 1) -> None:
        """Advance the given columns by k CG iterations (frozen columns are skipped)."""
        for _ in range(k):
            c = cols[~self.done[cols]]
            if c.size == 0:
                return
            # np.take returns a C-ordered block; P[:, c] returns an F-ordered one that
            # scipy then copies before the product (several times slower, worst in float32).
            ix = col_index(c)
            P = np.take(self.P, c, axis=1)  # (n, |c|)
            AP = self.A @ P  # (n, |c|)
            self.work.matvecs += c.size
            if self.low:
                self.work.low_matvecs += c.size
            pAp = np.einsum("ij,ij->j", P, AP)
            alpha = self.rho[c] / pAp
            self.X[:, ix] = np.take(self.X, c, axis=1) + alpha * P
            R = np.take(self.R, c, axis=1) - alpha * AP
            self.R[:, ix] = R
            Z = self.M.apply(R)
            self.work.precond_applies += c.size
            rho_new = np.einsum("ij,ij->j", R, Z)
            beta = np.divide(rho_new, self.rho[c], out=np.zeros_like(rho_new), where=rho_new > 0)
            if self.radau_mu is not None:
                g = self.gamma[c] - alpha  # (|c|,)
                with np.errstate(divide="ignore", invalid="ignore"):
                    g = g / (self.radau_mu * g + beta)
                g[~np.isfinite(g) | (g <= 0)] = np.nan
                self.gamma[c] = g
            self.Z[:, ix] = Z
            self.P[:, ix] = Z + beta * P
            self.rho[c] = rho_new
            self.iters[c] += 1
            self.done[c] |= rho_new <= self.rho_stop[c]

    def energy_upper(self, cols: np.ndarray) -> np.ndarray:
        """Gauss-Radau bound on ||x* - x||_A^2 for the given columns; inf where unavailable."""
        if self.gamma is None:
            return np.full(cols.size, np.inf)
        ub = self.gamma[cols] * self.rho[cols]  # (|cols|,)
        return np.where(np.isfinite(ub), ub, np.inf)

    def true_residual(
        self, cols: np.ndarray, B: np.ndarray, X: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Recompute r = b - A x for the given columns (counted as check work).

        X, if given, must be self.iterate(cols) (saves recomputing it).
        Returns (AX, R) restricted to `cols`, each (n, |cols|).
        """
        AX = self.A @ (self.iterate(cols) if X is None else X)  # (n, |cols|)
        self.work.matvecs += cols.size
        self.work.check_matvecs += cols.size
        return AX, B - AX


class _CastPreconditioner:
    """Run a preconditioner and return float32 (SSOR's triangular solves upcast)."""

    def __init__(self, M: Preconditioner) -> None:
        self.M, self.name = M, M.name

    def apply(self, R: np.ndarray) -> np.ndarray:
        return self.M.apply(R).astype(np.float32, copy=False)


class MixedPCG:
    """Mixed-precision PCG: float32 inner CG, float64 iterate and true residuals.

    Column j keeps a float64 base point x_j and runs float32 PCG on the correction
    A d = r_j / s_j, with r_j the float64 true residual at the last restart and s_j its
    norm, so the iterate is x_j + s_j d_j (computed in float64). Only the inner
    Krylov recurrence is float32; true residuals b - A x are float64, so anything
    certified from (x, b - A x) is exactly as valid as in plain float64 PCG.

    Restart rule (iterative refinement), checked whenever a true residual is computed:
    restart column j from its current iterate when the float32 recursive residual has
    drifted from the true one, ||r_true - s_j r_rec|| > drift_tol ||r_true||, or the
    inner run froze (rho floor). After max_restarts restarts a column freezes.
    """

    def __init__(
        self,
        A: sp.csr_matrix,
        B: np.ndarray,
        M32: Preconditioner,
        work: WorkCounter,
        X0: np.ndarray | None = None,
        R0: np.ndarray | None = None,
        drift_tol: float = 0.1,
        max_restarts: int = 20,
        rho_floor: float = 1e-12,
    ) -> None:
        self.A, self.work = A, work
        self.A32 = A.astype(np.float32)
        n, m = B.shape
        self.base = np.zeros((n, m)) if X0 is None else X0.copy()  # (n, m) float64
        if X0 is None:
            R = B
        elif R0 is not None:
            R = R0
        else:
            R = B - A @ self.base
            work.matvecs += m
        self.scale = np.linalg.norm(R, axis=0)  # (m,)
        zero = self.scale == 0.0
        self.scale[zero] = 1.0
        self.drift_tol, self.max_restarts = drift_tol, max_restarts
        self.n_restarts = np.zeros(m, dtype=int)
        self.inner = BlockPCG(
            self.A32, (R / self.scale).astype(np.float32), M32, work, rho_floor=rho_floor
        )
        self.inner.done |= zero
        self.frozen = zero.copy()  # exact (zero residual) or out of restarts

    @property
    def done(self) -> np.ndarray:
        return self.inner.done

    @property
    def iters(self) -> np.ndarray:
        return self.inner.iters

    @property
    def state_bytes(self) -> int:
        return self.inner.state_bytes + self.base.nbytes

    def iterate(self, cols: np.ndarray) -> np.ndarray:
        base = np.take(self.base, cols, axis=1)  # (n, |cols|)
        return base + self.scale[cols] * np.take(self.inner.X, cols, axis=1)

    def full_iterate(self) -> np.ndarray:
        return self.iterate(np.arange(self.base.shape[1]))

    def recursive_norms(self, cols: np.ndarray) -> np.ndarray:
        return self.scale[cols] * np.linalg.norm(self.inner.R[:, cols], axis=0)

    def step(self, cols: np.ndarray, k: int = 1) -> None:
        self.inner.step(cols, k)

    def true_residual(
        self, cols: np.ndarray, B: np.ndarray, X: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        AX = self.A @ (self.iterate(cols) if X is None else X)  # (n, |cols|) float64
        self.work.matvecs += cols.size
        self.work.check_matvecs += cols.size
        return AX, B - AX

    def after_check(self, cols: np.ndarray, R_true: np.ndarray) -> None:
        tnorm = np.linalg.norm(R_true, axis=0)  # (|cols|,)
        R_rec = np.take(self.inner.R, cols, axis=1)  # (n, |cols|) float32
        drift = np.linalg.norm(R_true - self.scale[cols] * R_rec, axis=0)
        want = (self.inner.done[cols] | (drift > self.drift_tol * tnorm)) & ~self.frozen[cols]
        can = want & (tnorm > 0.0) & (self.n_restarts[cols] < self.max_restarts)
        stop = cols[want & ~can]  # exact (zero residual) or out of restarts
        self.frozen[stop] = True
        self.inner.done[stop] = True
        if not can.any():
            return
        c = cols[can]
        self.base[:, c] = self.iterate(c)
        self.scale[c] = tnorm[can]
        self.inner.reset(c, (R_true[:, can] / tnorm[can]).astype(np.float32))
        self.n_restarts[c] += 1
        self.work.restarts += c.size


def make_pcg(
    A: sp.csr_matrix,
    B: np.ndarray,
    cfg: dict[str, Any],
    work: WorkCounter,
    X0: np.ndarray | None = None,
    R0: np.ndarray | None = None,
    coords: np.ndarray | None = None,
    *,
    radau_lam_floor: float | None = None,
    M: Preconditioner | None = None,
) -> BlockPCG | MixedPCG:
    """Build the PCG solver a method config asks for.

    cfg keys: precond (preconditioner config), precision (float64 | mixed, default
    float64), drift_tol and max_restarts (mixed only, see MixedPCG).
    M: a prebuilt preconditioner (e.g. one frozen across greedy steps); None builds one on A.
    """
    precision = cfg.get("precision", "float64")
    if precision == "float64":
        M = build_preconditioner(cfg["precond"], A, coords) if M is None else M
        mu = None
        if radau_lam_floor is not None:
            if not hasattr(M, "spectral_floor"):
                raise NotImplementedError(f"no certified spectral floor for {M.name}")
            mu = M.spectral_floor(radau_lam_floor)
        return BlockPCG(A, B, M, work, X0, R0, radau_mu=mu)
    if precision == "mixed":
        if M is not None:
            raise ValueError("a prebuilt preconditioner is only supported in float64")
        # Preconditioner built from the float32 matrix so Jacobi stays float32 throughout.
        M32 = _CastPreconditioner(build_preconditioner(cfg["precond"], A.astype(np.float32)))
        return MixedPCG(
            A, B, M32, work, X0, R0,
            float(cfg.get("drift_tol", 0.1)), int(cfg.get("max_restarts", 20)),
        )  # fmt: skip
    raise ValueError(f"unknown precision {precision!r}")
