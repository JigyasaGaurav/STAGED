"""Constant-mode deflation of the residual certificate (scalar Schur complement).

A = L + tau I + D with L a graph Laplacian (L 1 = 0) and D >= 0 diagonal. The plain
certificate charges every residual with 1/lambda_min(A) >= 1/tau, which is huge for a
likelihood-fit tau (045: tau ~ 3.5e-3), although only the constant direction is that soft.

Let u = 1/sqrt(n), a = u^T A u, b = A u - a u (= P A u, P = I - u u^T). For any iterate x
with true residual r = e_i - A x, the corrected copy x_c = x + u (u^T r)/a has residual
r_c = r - A u (u^T r)/a, orthogonal to u up to rounding. Split r_c = w + eta u, w = P r_c.
In the basis (u-perp, u), A = [[A11, b], [b^T, a]] and the u-perp block of A^{-1} is
S^{-1}, S = A11 - b b^T / a. For z perp u,
    z^T S z = min_t (z + t u)^T A (z + t u) >= (lambda_2(L) + tau) |z|^2,
so with mu_S = lambda_2 + tau (both certified floors):
    ||A^{-1} w||_2       <= gamma |w| / mu_S,     gamma = sqrt(1 + |b|^2 / a^2)
    w^T A^{-1} w          = w^T S^{-1} w <= |w|^2 / mu_S
and the rounding part eta u adds at most |eta|/lam (2-norm) or |eta|/sqrt(lam) (A^-1 norm).
Both bounds are combined with the plain ones by min(), so the certificate never loosens.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

# Backward error of a dense symmetric eigensolver is O(n eps ||L||); 1e-9 ||L||_inf is a
# wide margin for n <= 1e4, so lam2_floor stays a certified lower bound on lambda_2(L).
_EIG_MARGIN = 1e-9
_LAM2_CACHE: dict[str, float] = {}


def _laplacian_part(A: sp.csr_matrix) -> sp.csr_matrix:
    """Graph Laplacian of A's off-diagonal pattern: L = A_off + diag(-rowsum(A_off))."""
    off = (A - sp.diags(A.diagonal())).tocsr()  # (n, n), entries -w_ij <= 0
    return (off - sp.diags(np.asarray(off.sum(axis=1)).ravel())).tocsr()


def lam2_floor(A: sp.csr_matrix, max_dense: int = 6000) -> float:
    """Certified lower bound on lambda_2 of A's Laplacian part (dense eigvalsh - margin).

    Cached on the off-diagonal entries: greedy steps only change A's diagonal.
    """
    L = _laplacian_part(A)
    key = hashlib.sha1(L.indptr.tobytes() + L.indices.tobytes() + L.data.tobytes()).hexdigest()
    if key not in _LAM2_CACHE:
        n = L.shape[0]
        if n > max_dense:
            raise ValueError(f"dense lambda_2 floor needs n <= {max_dense}, got {n}")
        ev = np.linalg.eigvalsh(L.toarray())  # ascending, ev[0] ~ 0
        norm_inf = float(abs(L).sum(axis=1).max())
        _LAM2_CACHE[key] = max(float(ev[1]) - _EIG_MARGIN * norm_inf, 0.0)
    return _LAM2_CACHE[key]


@dataclass
class ConstantDeflation:
    """Per-problem constants of the scalar Schur certificate (one matvec A u)."""

    u: np.ndarray  # (n,) unit constant vector
    Au: np.ndarray  # (n,)
    a: float  # u^T A u
    gamma: float  # sqrt(1 + |b|^2 / a^2)
    mu_S: float  # certified lambda_min(S) >= lambda_2 + tau
    lam: float  # certified lambda_min(A)
    schur: bool  # False: corrected iterate with the plain certificate (control)

    @classmethod
    def build(cls, A: sp.csr_matrix, lam: float, cfg: dict[str, Any]) -> ConstantDeflation:
        n = A.shape[0]
        L = _laplacian_part(A)
        shift = A.diagonal() - L.diagonal()  # (n,) = tau + D_ii
        if shift.min() < lam * (1.0 - 1e-12):
            raise ValueError("deflation needs A = L + tau I + D with D >= 0 and tau >= lam_floor")
        u = np.full(n, 1.0 / np.sqrt(n))
        Au = A @ u  # (n,)
        a = float(u @ Au)
        b = Au - a * u
        lam2 = float(cfg["lam2"]) if "lam2" in cfg else lam2_floor(A)
        return cls(u, Au, a, float(np.sqrt(1.0 + (b @ b) / a**2)), lam2 + lam, lam,
                   cfg["kind"] == "schur")  # fmt: skip

    def correct(
        self, X: np.ndarray, R: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """(X, R) (n, k) -> corrected (X_c, R_c) and Schur (radius, energy) bounds (k,) or None."""
        c = (self.u @ R) / self.a  # (k,)
        Xc = X + np.outer(self.u, c)  # (n, k)
        Rc = R - np.outer(self.Au, c)  # (n, k), true residual of Xc up to rounding
        if not self.schur:
            return Xc, Rc, None, None
        eta = self.u @ Rc  # (k,), rounding level
        wnorm = np.linalg.norm(Rc - np.outer(self.u, eta), axis=0)  # (k,) = |P r_c|
        radius = self.gamma * wnorm / self.mu_S + np.abs(eta) / self.lam
        energy = (wnorm / np.sqrt(self.mu_S) + np.abs(eta) / np.sqrt(self.lam)) ** 2
        return Xc, Rc, radius, energy


def make_deflation(
    A: sp.csr_matrix, lam: float, cfg: dict[str, Any] | None
) -> ConstantDeflation | None:
    """cfg `deflation`: None/{kind: none} plain, {kind: correct} control, {kind: schur, [lam2]}."""
    if not cfg or cfg.get("kind", "none") == "none":
        return None
    if cfg["kind"] not in ("correct", "schur"):
        raise ValueError(f"unknown deflation kind {cfg['kind']!r}")
    return ConstantDeflation.build(A, lam, cfg)
