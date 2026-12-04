"""Graph-geometry diagnostics for the patch vs. global-solver comparison (queue 56, idea 027).

Not a selector in the usual sense: it records how the hop geometry and the spectrum of A
look for the current problem, so the rewiring sweep can show "same spectral enclosure,
different locality". Its pick is a placeholder (first candidate) and its wall time is
meaningless; analysis reads only `extra`.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.sparse.linalg import eigsh

from src.acquisition.patch import graph_balls
from src.acquisition.selectors import Selection
from src.gp.model import GraphGPProblem


def gershgorin_upper(A: sp.csr_matrix) -> float:
    """max_i (A_ii + sum_{j != i} |A_ij|): an upper bound on lambda_max(A)."""
    absA = abs(A).tocsr()
    return float(np.max(np.asarray(absA.sum(axis=1)).ravel()))


def laplacian_spectrum(
    A: sp.csr_matrix, tau: float, observed: np.ndarray, sigma2: float, thresholds: list[float]
) -> dict[str, float]:
    """Full spectrum of the graph Laplacian L = A - tau I - (1/sigma2) P_obs (dense; small n only).

    Records lam_2(L) (the spectral gap; lam_1 = 0 for a connected graph) and how many
    eigenvalues of L lie below each threshold: the size of the smooth-mode cluster that sits
    just above tau in the spectrum of A and slows CG down.
    """
    n = A.shape[0]
    if n > 10_000:
        raise ValueError("laplacian_spectrum is dense: use n <= 10000")
    obs = np.zeros(n)
    obs[observed] = 1.0 / sigma2
    L = A.toarray() - np.diag(tau + obs)  # (n, n) dense
    ev = np.linalg.eigvalsh(L)  # ascending
    out = {"lap_lam2": float(ev[1]), "lap_lam1": float(ev[0])}
    for t in thresholds:
        out[f"lap_count_below_{t:g}"] = int(np.sum(ev < t))
    return out


def select_geometry_stats(prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
    """Ball volumes at cfg `radii`, mean hop distance, and the extreme eigenvalues of A."""
    t0 = time.perf_counter()
    A, cand = prob.A, prob.candidates
    extra: dict[str, Any] = {}
    for r in cfg.get("radii", [1, 2, 3, 4]):
        balls = graph_balls(A, cand, int(r))  # (n, m) indicator
        sizes = np.diff(balls.indptr)  # (m,) nodes per ball
        extra[f"ball_r{r}_mean"] = float(sizes.mean())
    n_src = min(int(cfg.get("distance_sources", 32)), cand.size)
    # Hop distances on the sparsity pattern (abs: A's off-diagonals are negative).
    D = shortest_path(abs(A), unweighted=True, indices=cand[:n_src])  # (n_src, n)
    finite = D[np.isfinite(D) & (D > 0)]
    extra["hop_mean"] = float(finite.mean())
    extra["hop_max"] = float(finite.max())
    extra["connected"] = bool(np.isfinite(D).all())
    tol = float(cfg.get("eig_tol", 1e-8))
    extra["lam_max"] = float(eigsh(A, k=1, which="LA", tol=tol, return_eigenvectors=False)[0])
    # Shift-invert at 0 (A is SPD, lam_min >= tau > 0): the factor is dense-ish on expanders,
    # fine at the n <= 10^4 used for this diagnostic.
    extra["lam_min"] = float(
        eigsh(A.tocsc(), k=1, sigma=0.0, which="LM", tol=tol, return_eigenvectors=False)[0]
    )
    if cfg.get("laplacian_spectrum", False):
        # build_problem sets lam_floor = tau (A = L + tau I + obs), so L = A - lam_floor I - obs.
        extra.update(laplacian_spectrum(A, prob.lam_floor, prob.observed, prob.sigma2,
                                        cfg.get("count_below", [0.5, 1.0])))  # fmt: skip
    extra["gershgorin_upper"] = gershgorin_upper(A)
    extra["lam_floor"] = float(prob.lam_floor)
    return Selection(
        method=cfg["name"], chosen=int(cand[0]), status="diagnostic",
        wall_seconds=time.perf_counter() - t0,
        work={"matvecs": 0, "check_matvecs": 0, "precond_applies": 0, "work_equiv": 0.0},
        peak_state_bytes=0, extra=extra,
    )  # fmt: skip
