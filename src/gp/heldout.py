"""Held-out validation of the graph GP on real temperatures (043).

Prior on station anomalies: f ~ N(0, Q^{-1}), Q = s (L + tau I); measurements y = f + eps,
eps ~ N(0, sigma2 I). tau is fixed by config (the project's two settings); the scale s and the
noise sigma2 are fit by maximum likelihood on the TRAINING year only (days as independent
replicates, each day using its observed stations). Predictions for a design use the posterior
mean at the targets given that day's measurements at the observed nodes:
    m_T = C[T, O] (C[O, O] + sigma2 I)^{-1} y_O,   C = Q^{-1}.

045 adds two optional model terms (config `model`):
- common mode: f = g + c 1 with g ~ N(0, Q^{-1}) and a state-wide offset c ~ N(0, v_c), so
  C = Q^{-1} + v_c 1 1'. In the joint (g-plus-offset f, c) the precision is an arrowhead
  (sparse Q plus one dense row/column), see `arrowhead_precision`, so sparse solvers still apply.
- tau fit by ML instead of fixed.

139 adds a seasonal amplitude: on day d the signal covariance is a_d^2 C with
log a_d^2 = sum_h c_{2h-1} cos(2 pi h doy/365.25) + c_{2h} sin(2 pi h doy/365.25) (zero annual mean,
so the overall level stays in s); the instrument noise sigma2 is not scaled. See `season_scale`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.linalg as sla
from scipy.optimize import minimize


def monthly_climatology(Y: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Per-station monthly means (12, m) from a training panel Y (days, m); NaN-aware."""
    clim = np.full((12, Y.shape[1]), np.nan)
    for mo in range(12):
        clim[mo] = np.nanmean(Y[months == mo + 1], axis=0)
    return clim


def season_scale(doy: np.ndarray, coef: np.ndarray | list[float]) -> np.ndarray:
    """a_d^2 (days,) = exp(sum_h c_{2h-1} cos(2 pi h doy/365.25) + c_{2h} sin(...)) (139).

    len(coef) = 2 x number of harmonics; empty coef gives all ones (no seasonality).
    """
    doy = np.asarray(doy, dtype=float)
    logs = np.zeros(doy.shape)
    for h in range(len(coef) // 2):
        w = 2.0 * np.pi * (h + 1) * doy / 365.25
        logs += coef[2 * h] * np.cos(w) + coef[2 * h + 1] * np.sin(w)
    return np.exp(logs)


def _neg_loglik_scaled(C: np.ndarray, sigma2: float, Y: np.ndarray, a2: np.ndarray) -> float:
    """-log p(Y) for rows y_d ~ N(0, a2_d C + sigma2 I) on each row's observed entries (139).

    Per missingness pattern one eigendecomposition C_pp = U diag(lam) U'; then each day's
    covariance is U diag(a2_d lam + sigma2) U', so logdet and quadratic form are O(|p|) per day.
    """
    mask = ~np.isnan(Y)
    pats, inv = np.unique(mask, axis=0, return_inverse=True)
    total = 0.0
    for p_i, pat in enumerate(pats):
        idx = np.flatnonzero(pat)
        if idx.size == 0:
            continue
        sel = inv.ravel() == p_i
        lam, U = np.linalg.eigh(C[np.ix_(idx, idx)])  # (|idx|,), (|idx|, |idx|)
        if lam[0] <= 0:
            raise np.linalg.LinAlgError("signal covariance not positive definite")
        Z = Y[sel][:, idx] @ U  # (r, |idx|) rotated observations
        den = a2[sel][:, None] * lam[None, :] + sigma2  # (r, |idx|) per-day eigenvalues
        total += 0.5 * float(
            np.sum(np.log(den)) + sel.sum() * idx.size * np.log(2 * np.pi) + np.sum(Z**2 / den)
        )
    return total


def neg_loglik(C: np.ndarray, sigma2: float, Y: np.ndarray, a2: np.ndarray | None = None) -> float:
    """-log p(Y) for rows y_d ~ N(0, C + sigma2 I) restricted to each row's observed entries.

    Rows with the same missingness pattern share one Cholesky factor. Y (days, m), NaN missing.
    a2 (days,): optional per-day signal scale (139), covariance a2_d C + sigma2 I.
    """
    if a2 is not None:
        return _neg_loglik_scaled(C, sigma2, Y, np.asarray(a2, dtype=float))
    mask = ~np.isnan(Y)
    pats, inv = np.unique(mask, axis=0, return_inverse=True)
    total = 0.0
    for p_i, pat in enumerate(pats):
        idx = np.flatnonzero(pat)
        if idx.size == 0:
            continue
        rows = Y[inv.ravel() == p_i][:, idx]  # (r, |idx|)
        K = C[np.ix_(idx, idx)] + sigma2 * np.eye(idx.size)
        cf = sla.cho_factor(K, lower=True)
        Z = sla.cho_solve(cf, rows.T)  # (|idx|, r)
        logdet = 2.0 * np.sum(np.log(np.diag(cf[0])))
        total += 0.5 * (
            rows.shape[0] * (logdet + idx.size * np.log(2 * np.pi)) + np.sum(rows.T * Z)
        )
    return float(total)


def fit_scale_noise(
    Qbase: np.ndarray,
    Y: np.ndarray,
    x0: tuple[float, float] = (1.0, 1.0),
    sigma2_floor: float = 0.0,
) -> tuple[float, float, float]:
    """ML fit of (s, sigma2) for C = (s Qbase)^{-1} on training anomalies Y. -> (s, sigma2, nll).

    sigma2 = sigma2_floor + exp(theta): on an irregular graph the GMRF's per-node conditional
    variance already acts like a nugget, so unconstrained ML drives sigma2 to ~1e-14 (043 probe),
    which makes C + sigma2 I near-singular and the greedy objective degenerate. The floor is the
    instrument error the data cannot identify; set it from config and log it.
    """
    fit = fit_gp(Qbase, Y, 0.0, x0, sigma2_floor)
    return fit["s"], fit["sigma2"], fit["nll"]


def _sym_inv(A: np.ndarray) -> np.ndarray:
    Ainv = np.linalg.inv(A)
    return 0.5 * (Ainv + Ainv.T)


def region_indicator(pts: np.ndarray, r: int, seed: int) -> np.ndarray:
    """(m, r) 0/1 membership of k-means clusters of station coordinates pts (m, 2) (110).

    Uses only locations (known for every station), never measurements, so no train/test leakage.
    Deterministic for a given seed; empty clusters are dropped, so the result may have < r columns.
    """
    from scipy.cluster.vq import kmeans2

    _, lab = kmeans2(np.asarray(pts, dtype=float), int(r), minit="++", seed=int(seed))
    B = (lab[:, None] == np.arange(int(r))[None, :]).astype(float)  # (m, r)
    return B[:, B.sum(axis=0) > 0]


def prior_cov(
    L: np.ndarray,
    tau: float,
    s: float,
    v_c: float = 0.0,
    B: np.ndarray | None = None,
    v_r: float = 0.0,
) -> np.ndarray:
    """C = (s (L + tau I))^{-1} + v_c 1 1' + v_r B B'  (m, m); v_c = v_r = 0 is the 043 model.

    B (m, r): regional-mode membership (110); one independent offset per region, variance v_r.
    """
    m = L.shape[0]
    C = _sym_inv(s * (L + tau * np.eye(m))) + v_c * np.ones((m, m))
    if B is not None and v_r > 0:
        C = C + v_r * (B @ B.T)
    return C


def bordered_precision(Q: np.ndarray, M: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Joint precision (m+p, m+p) of (f, c) for f | c ~ N(M c, Q^{-1}), c ~ N(0, diag(v)).

    -log p = (f - Mc)' Q (f - Mc)/2 + c' diag(v)^{-1} c/2 gives
        [[Q, -Q M], [-M'Q, M'Q M + diag(1/v)]];
    its f-block marginal covariance is Q^{-1} + M diag(v) M' (Schur complement).
    M (m, p), v (p,) > 0.
    The border Q M is as sparse as Q's neighbourhood of each column's support.
    """
    m, p = M.shape
    QM = Q @ M  # (m, p)
    A = np.zeros((m + p, m + p))
    A[:m, :m] = Q
    A[:m, m:] = -QM
    A[m:, :m] = -QM.T
    A[m:, m:] = M.T @ QM + np.diag(1.0 / np.asarray(v, dtype=float))
    return 0.5 * (A + A.T)


def arrowhead_precision(Q: np.ndarray, v_c: float) -> np.ndarray:
    """Joint precision (m+1, m+1) of (f, c) for f | c ~ N(c 1, Q^{-1}), c ~ N(0, v_c) (045).

    Special case of `bordered_precision` with M = 1: [[Q, -Q 1], [-1'Q, 1'Q1 + 1/v_c]].
    For Q = s(L + tau I) the border Q 1 = s tau 1 because L 1 = 0.
    """
    return bordered_precision(Q, np.ones((Q.shape[0], 1)), np.array([v_c]))


def fit_gp(
    L: np.ndarray,
    Y: np.ndarray,
    tau: float,
    x0: tuple[float, ...] = (1.0, 1.0),
    sigma2_floor: float = 0.0,
    fit_tau: bool = False,
    common_mode: bool = False,
    maxiter: int = 400,
    restarts: int = 0,
    B: np.ndarray | None = None,
    doy: np.ndarray | None = None,
    harmonics: int = 0,
) -> dict[str, float]:
    """ML fit of the graph GP on training anomalies Y (days, m). -> dict(s, sigma2, tau, v_c, nll).

    Parameters (log scale): s, sigma2 - floor, then tau if `fit_tau`, then v_c if `common_mode`,
    then v_r if a regional membership B (m, r) is given (110: C += v_r B B').
    With both flags off and `L` = L + tau I, tau = 0, this is exactly the 043 fit.
    x0 holds the initial values in the same order.
    harmonics > 0 (139, needs doy (days,) of Y's rows): 2 x harmonics seasonal coefficients
    c_1.. (`season_scale`) are appended to the parameter vector on their RAW scale (they are
    already logs); x0 does not include them, they start at 0 (constant amplitude). Output key
    "season" holds the fitted list (empty when harmonics = 0).
    restarts > 0 re-runs Nelder-Mead from the best point with a wide simplex (+0.5 in each log
    parameter): x0 = 1 gives log 0, for which scipy's default simplex is only 0.00025 wide and the
    4-parameter fit stalls (045 synthetic test). restarts = 0 is the 043 behaviour.
    """
    names = ["s", "sigma2"] + (["tau"] if fit_tau else []) + (["v_c"] if common_mode else [])
    names += ["v_r"] if B is not None else []
    if len(x0) != len(names):
        raise ValueError(f"x0 needs {len(names)} values for {names}, got {len(x0)}")
    n_log, n_seas = len(names), 2 * int(harmonics)
    if n_seas and doy is None:
        raise ValueError("seasonal fit needs doy for the rows of Y")
    m = L.shape[0]
    C1 = None if fit_tau else _sym_inv(L + tau * np.eye(m))  # (m, m) unit-scale covariance
    BB = None if B is None else B @ B.T  # (m, m) regional co-membership

    def unpack(th: np.ndarray) -> dict[str, Any]:
        p: dict[str, Any] = dict(zip(names, np.exp(th[:n_log]), strict=True))
        p["season"] = [float(c) for c in th[n_log:]]
        p["sigma2"] = sigma2_floor + float(p["sigma2"])
        p.setdefault("tau", tau)
        p.setdefault("v_c", 0.0)
        p.setdefault("v_r", 0.0)
        return p

    def f(th: np.ndarray) -> float:
        p = unpack(th)
        try:
            C = C1 / p["s"] if C1 is not None else _sym_inv(p["s"] * (L + p["tau"] * np.eye(m)))
            if common_mode:
                C = C + p["v_c"]
            if BB is not None:
                C = C + p["v_r"] * BB
            a2 = season_scale(doy, p["season"]) if n_seas else None
            return neg_loglik(C, p["sigma2"], Y, a2)
        except (np.linalg.LinAlgError, sla.LinAlgError):
            # Nelder-Mead probes extreme log-parameters (s -> 0, v_c or tau^-1 -> 1e10) where
            # C + sigma2 I loses positive definiteness in floating point, or tau -> 0 where
            # L + tau I itself is singular (058 with regions); reject the point.
            return np.inf

    opts = {"xatol": 1e-4, "fatol": 1e-3, "maxiter": maxiter}
    th0 = np.concatenate([np.log(np.asarray(x0, dtype=float)), np.zeros(n_seas)])
    res = minimize(f, th0, method="Nelder-Mead", options=opts)
    n_iter = int(res.nit)
    for _ in range(restarts):
        dim = n_log + n_seas
        simplex = res.x + np.vstack([np.zeros(dim), 0.5 * np.eye(dim)])
        new = minimize(f, res.x, method="Nelder-Mead", options={**opts, "initial_simplex": simplex})
        n_iter += int(new.nit)
        improved = new.fun < res.fun - opts["fatol"]
        if new.fun < res.fun:
            res = new
        if not improved:
            break
    out: dict[str, Any] = {k: (v if k == "season" else float(v)) for k, v in unpack(res.x).items()}
    out.update(nll=float(res.fun), n_iter=n_iter, converged=bool(res.success))
    return out


def predict_targets(
    C: np.ndarray,
    sigma2: float,
    obs: np.ndarray,
    targets: np.ndarray,
    Y: np.ndarray,
    a2: np.ndarray | None = None,
) -> np.ndarray:
    """Posterior means at targets for each day of Y (days, m), using that day's available
    measurements at `obs` only. -> (days, |T|); prior mean 0 when nothing is observed.
    a2 (days,): optional per-day signal scale (139); day d uses covariance a2_d C + sigma2 I."""
    if a2 is not None:
        return _predict_scaled(C, sigma2, obs, targets, Y, np.asarray(a2, dtype=float))
    out = np.zeros((Y.shape[0], targets.size))
    Yo = Y[:, obs]  # (days, |O|)
    mask = ~np.isnan(Yo)
    pats, inv = np.unique(mask, axis=0, return_inverse=True)
    for p_i, pat in enumerate(pats):
        o = obs[pat]
        if o.size == 0:
            continue
        rows = inv.ravel() == p_i
        K = C[np.ix_(o, o)] + sigma2 * np.eye(o.size)
        W = sla.solve(K, C[np.ix_(o, targets)], assume_a="pos")  # (|o|, |T|)
        out[rows] = Yo[rows][:, pat] @ W
    return out


def _predict_scaled(
    C: np.ndarray,
    sigma2: float,
    obs: np.ndarray,
    targets: np.ndarray,
    Y: np.ndarray,
    a2: np.ndarray,
) -> np.ndarray:
    """`predict_targets` with day-specific covariance a2_d C + sigma2 I (139).

    Per pattern C_oo = U diag(lam) U'; the kriging weights for day d are
    U diag(a2_d / (a2_d lam + sigma2)) U' C_ot, applied in the rotated basis.
    """
    out = np.zeros((Y.shape[0], targets.size))
    Yo = Y[:, obs]  # (days, |O|)
    mask = ~np.isnan(Yo)
    pats, inv = np.unique(mask, axis=0, return_inverse=True)
    for p_i, pat in enumerate(pats):
        o = obs[pat]
        if o.size == 0:
            continue
        rows = inv.ravel() == p_i
        lam, U = np.linalg.eigh(C[np.ix_(o, o)])  # (|o|,), (|o|, |o|)
        Bm = U.T @ C[np.ix_(o, targets)]  # (|o|, |T|)
        Z = Yo[rows][:, pat] @ U  # (r, |o|)
        w = a2[rows][:, None] / (a2[rows][:, None] * lam[None, :] + sigma2)  # (r, |o|)
        out[rows] = (Z * w) @ Bm
    return out


def predicted_mse_scaled(
    C: np.ndarray, sigma2: float, obs: np.ndarray, targets: np.ndarray, a2: np.ndarray
) -> np.ndarray:
    """Model-predicted MSE at the targets per day (days,) when all of `obs` is measured (139):
    mean_t [a2 C_tt - a2^2 C_to (a2 C_oo + sigma2 I)^{-1} C_ot] + sigma2.
    With a2 = 1 this is the 043 `pred_mse` of the plain model."""
    a2 = np.asarray(a2, dtype=float)
    ctt = np.diag(C)[targets]  # (|T|,)
    if obs.size == 0:
        return a2 * ctt.mean() + sigma2
    lam, U = np.linalg.eigh(C[np.ix_(obs, obs)])
    B2 = (U.T @ C[np.ix_(obs, targets)]) ** 2  # (|O|, |T|)
    red = (a2[:, None] ** 2 / (a2[:, None] * lam[None, :] + sigma2)) @ B2.sum(axis=1)  # (days,)
    return a2 * ctt.mean() - red / targets.size + sigma2


def design_mse(
    C: np.ndarray,
    sigma2: float,
    obs: np.ndarray,
    targets: np.ndarray,
    Y: np.ndarray,
    a2: np.ndarray | None = None,
    days: np.ndarray | None = None,
) -> float:
    """Mean squared error of target predictions over all available (day, target) entries.
    a2: optional per-day signal scale (139); days: optional boolean (days,) row subset."""
    if days is not None:
        Y = Y[days]
        a2 = None if a2 is None else np.asarray(a2)[days]
    pred = predict_targets(C, sigma2, obs, targets, Y, a2)  # (days, |T|)
    truth = Y[:, targets]
    ok = ~np.isnan(truth)
    return float(np.mean((truth[ok] - pred[ok]) ** 2))
