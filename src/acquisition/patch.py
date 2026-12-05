"""Local patch solves as a certified warm start for the elimination (queue 45, idea 024).

For candidate i let B = the graph ball of radius rho around i (hop distance in the
sparsity graph of A). Solve the small system A_BB y = e_i|_B and extend y by zero:
x = [y; 0]. Its TRUE global residual is
    r = e_i - A x = [0 on B; -A_{B'B} y on the outer layer B' = N(B) minus B],
so it is supported on one layer of nodes and the usual interval of bounds.py applies
unchanged (it needs only x, A x and r). Why this can beat global PCG at equal radius:
k steps of (Jacobi-)PCG from zero give an iterate in span{e_j : j in ball_k(i)}, and x is
the A-norm-best vector in that span (Galerkin projection), so ||s_i - x||_A is no larger
than after k PCG steps, while the patch costs a local factorization instead of k global
block products. Survivors then continue with certified PCG from x (warm start).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from src.acquisition.bounds import exact_scores, score_intervals
from src.acquisition.selectors import Selection, _unit_rhs, adaptive_selection, eliminate
from src.gp.model import GraphGPProblem
from src.solvers.direct import factorize
from src.solvers.pcg import WorkCounter
from src.solvers.quadrature import radau_radius


def graph_balls(A: sp.csr_matrix, cand: np.ndarray, radius: int) -> sp.csc_matrix:
    """Indicator of the hop-distance balls: column j marks ball_radius(cand[j]). (n, m)."""
    n, m = A.shape[0], cand.size
    P = A.copy().tocsr()
    P.data = np.ones_like(P.data)  # sparsity pattern only; A has a nonzero diagonal
    M = sp.csc_matrix((np.ones(m), (cand, np.arange(m))), shape=(n, m))
    for _ in range(radius):
        M = (P @ M).tocsc()  # (n, n) @ (n, m) -> (n, m): grow every ball by one hop
        M.data = np.ones_like(M.data)
    return M


def patch_warm_start(
    A: sp.csr_matrix, cand: np.ndarray, radius: int, rhs: np.ndarray | None = None
) -> tuple[np.ndarray, dict[str, float]]:
    """Patch iterates X0 (n, m): column j solves A_BB y = rhs_j|_B on the ball B of cand[j],
    zero outside. Default rhs = e_{cand[j]} (one-level patch); a residual rhs gives the local
    correction step of the two-level method (two_level.py)."""
    n, m = A.shape[0], cand.size
    balls = graph_balls(A, cand, radius)
    X0 = np.zeros((n, m))
    sizes = np.empty(m)
    fill = 0
    for j in range(m):
        B = balls.indices[balls.indptr[j] : balls.indptr[j + 1]]  # sorted node ids
        sizes[j] = B.size
        A_BB = A[B][:, B].tocsc()  # (|B|, |B|) SPD principal submatrix
        b = (B == cand[j]).astype(float) if rhs is None else rhs[B, j]  # (|B|,)
        lu = splu(A_BB, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
        fill += lu.L.nnz + lu.U.nnz
        X0[B, j] = lu.solve(b)
    stats = {"ball_size_mean": float(sizes.mean()), "ball_size_max": float(sizes.max()),
             "patch_fill": float(fill)}  # fmt: skip
    return X0, stats


def warm_intervals(
    prob: GraphGPProblem, cfg: dict[str, Any], X0: np.ndarray, R0: np.ndarray, work: WorkCounter
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Certified intervals (m,) x2 and the error radius used (m,) for warm iterates X0
    with true residuals R0 (n, m).

    Default: the residual radius ||r|| / lam (bounds.py). With cfg `radau: {k: K}` (030), K
    Lanczos steps on each residual give Gauss-Radau upper bounds (quadrature.py) on
    ||e||_A^2 = r^T A^{-1} r and ||e||^2 = r^T A^{-2} r; the radius is the smallest of
    ||r|| / lam, sqrt(Q(t^-2)) and sqrt(Q(t^-1) / lam), and Q(t^-1) also tightens the diagonal
    bound. Costs K matvecs per column (counted in `work`).
    """
    cand, m = prob.candidates, prob.candidates.size
    E = _unit_rhs(prob.n, cand)  # (n, m)
    args = (X0, E - R0, R0, cand, prob.targets, prob.A.diagonal(), prob.sigma2, prob.lam_floor,
            cfg.get("diag_bound", "quadratic"))  # fmt: skip
    d_res = np.linalg.norm(R0, axis=0) / prob.lam_floor  # (m,) residual radius
    rcfg = cfg.get("radau")
    if rcfg is None:
        lo, hi = score_intervals(*args)
        return lo, hi, d_res, {}
    k = int(rcfg["k"])
    t0 = time.perf_counter()
    radius, energy = radau_radius(prob.A, R0, k, prob.lam_floor)  # (m,) each
    work.matvecs += k * m
    lo, hi = score_intervals(*args, radius=radius, energy_upper=energy)
    extra = {
        "radau_k": k,
        "radau_seconds": time.perf_counter() - t0,
        "radau_radius_median": float(np.median(radius)),
        "radau_over_residual_median": float(np.median(radius / np.maximum(d_res, 1e-300))),
    }
    return lo, hi, radius, extra


def select_patch_adaptive(prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
    """Certified elimination warm-started from local patch solves (radius cfg `patch_radius`)."""
    t0 = time.perf_counter()
    work = WorkCounter()
    cand = prob.candidates
    m = cand.size
    X0, stats = patch_warm_start(prob.A, cand, int(cfg["patch_radius"]))
    t_patch = time.perf_counter() - t0
    E = _unit_rhs(prob.n, cand)  # (n, m)
    R0 = E - prob.A @ X0  # true residual, computed globally: counted as one check per column
    work.matvecs += m
    work.check_matvecs += m
    lo, hi, _, rstats = warm_intervals(prob, cfg, X0, R0, work)
    retired0 = float(np.mean(hi < lo.max()))  # fraction certified out before any PCG step
    el = eliminate(prob, cfg, work, X0, R0, lo, hi)
    extra = {
        **rstats,
        "patch_radius": int(cfg["patch_radius"]),
        "patch_seconds": t_patch,
        "warm_retired_frac": retired0,
        "warm_rnorm_median": float(np.median(np.linalg.norm(R0, axis=0))),
        **stats,
    }
    return adaptive_selection(prob, cfg, el, work, t0, extra)


def select_patch_oracle(prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
    """DIAGNOSTIC ONLY (queue 55): how pessimistic is the radius ||r|| / lam for patch iterates?

    Uses the exact columns S = A^{-1} E (direct solve), i.e. the answer itself, so its wall
    time and pick mean nothing. For each candidate: d* = ||s_i - x|| (exact error norm),
    d_floor = ||r|| / lam (the certified radius), chi = d_floor / d*. Retirement before any
    PCG step is measured with the certified intervals and with oracle intervals (radius d*),
    each as hi < max lo over the pool.
    """
    t0 = time.perf_counter()
    cand = prob.candidates
    E = _unit_rhs(prob.n, cand)  # (n, m)
    if "coarse" in cfg:  # two-level iterate (028); lazy import: two_level imports this module
        from src.acquisition.two_level import two_level_warm_start

        X0, R0, stats = two_level_warm_start(prob.A, cand, cfg)
    else:
        X0, stats = patch_warm_start(prob.A, cand, int(cfg["patch_radius"]))
        R0 = E - prob.A @ X0  # (n, m) true residual
    fac = factorize(prob.A, cfg["ordering"], prob.coords, int(cfg.get("nd_leaf", 2)))
    S = fac.solve_columns(prob.n, cand, int(cfg.get("batch", 256)))  # (n, m) exact columns
    g = exact_scores(S, cand, prob.targets, prob.sigma2)  # (m,)
    d_star = np.linalg.norm(S - X0, axis=0)  # (m,)
    d_floor = np.linalg.norm(R0, axis=0) / prob.lam_floor  # (m,)
    args = (X0, E - R0, R0, cand, prob.targets, prob.A.diagonal(), prob.sigma2, prob.lam_floor,
            cfg.get("diag_bound", "quadratic"))  # fmt: skip
    lo_c, hi_c = score_intervals(*args)
    lo_o, hi_o = score_intervals(*args, radius=d_star)
    # Containment must hold for both (exact arithmetic); a violation would be a bug.
    tol = 1e-10 * max(float(g.max()), 1e-300)
    contained = bool(
        ((lo_c <= g + tol) & (g <= hi_c + tol) & (lo_o <= g + tol) & (g <= hi_o + tol)).all()
    )
    chi = d_floor / np.maximum(d_star, 1e-300)
    rad_extra: dict[str, Any] = {}
    if "radau" in cfg:  # 030: how close does the Gauss-Radau radius get to d*?
        lo_r, hi_r, d_rad, rst = warm_intervals(prob, cfg, X0, R0, WorkCounter())
        ok_r = (lo_r <= g + tol) & (g <= hi_r + tol) & (d_star <= d_rad * (1 + 1e-10))
        contained &= bool(ok_r.all())
        chi_r = d_rad / np.maximum(d_star, 1e-300)
        rad_extra = {**rst, "chi_radau_median": float(np.median(chi_r)),
                     "chi_radau_min": float(chi_r.min()), "chi_radau_max": float(chi_r.max()),
                     "retired_radau": float(np.mean(hi_r < lo_r.max()))}  # fmt: skip
    extra = {
        **rad_extra,
        "patch_radius": int(cfg["patch_radius"]),
        "chi_median": float(np.median(chi)),
        "chi_min": float(chi.min()),
        "chi_max": float(chi.max()),
        "d_star_median": float(np.median(d_star)),
        "d_floor_median": float(np.median(d_floor)),
        "retired_certified": float(np.mean(hi_c < lo_c.max())),
        "retired_oracle": float(np.mean(hi_o < lo_o.max())),
        "intervals_contain_exact": contained,
        **stats,
    }
    return Selection(
        method=cfg["name"], chosen=int(cand[np.argmax(g)]), status="oracle",
        wall_seconds=time.perf_counter() - t0,
        work={"matvecs": 0, "check_matvecs": 0, "precond_applies": 0, "work_equiv": 0.0},
        peak_state_bytes=0, extra=extra,
    )  # fmt: skip
