"""Held-out validation of the graph GP on real temperatures (043).

Prior on station anomalies: f ~ N(0, Q^{-1}), Q = s (L + tau I); measurements y = f + eps,
eps ~ N(0, sigma2 I). tau is fixed by config (the project's two settings); the scale s and the
noise sigma2 are fit by maximum likelihood on the TRAINING year only (days as independent
replicates, each day using its observed stations). Predictions for a design use the posterior
mean at the targets given that day's measurements at the observed nodes:
    m_T = C[T, O] (C[O, O] + sigma2 I)^{-1} y_O,   C = Q^{-1}.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
from scipy.optimize import minimize


def monthly_climatology(Y: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Per-station monthly means (12, m) from a training panel Y (days, m); NaN-aware."""
    clim = np.full((12, Y.shape[1]), np.nan)
    for mo in range(12):
        clim[mo] = np.nanmean(Y[months == mo + 1], axis=0)
    return clim


def neg_loglik(C: np.ndarray, sigma2: float, Y: np.ndarray) -> float:
    """-log p(Y) for rows y_d ~ N(0, C + sigma2 I) restricted to each row's observed entries.

    Rows with the same missingness pattern share one Cholesky factor. Y (days, m), NaN missing.
    """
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
    C1 = np.linalg.inv(Qbase)  # (m, m) unit-scale prior covariance
    C1 = 0.5 * (C1 + C1.T)

    def f(th: np.ndarray) -> float:
        return neg_loglik(C1 / np.exp(th[0]), sigma2_floor + float(np.exp(th[1])), Y)

    res = minimize(f, np.log(np.asarray(x0, dtype=float)), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 400})  # fmt: skip
    return float(np.exp(res.x[0])), sigma2_floor + float(np.exp(res.x[1])), float(res.fun)


def predict_targets(
    C: np.ndarray, sigma2: float, obs: np.ndarray, targets: np.ndarray, Y: np.ndarray
) -> np.ndarray:
    """Posterior means at targets for each day of Y (days, m), using that day's available
    measurements at `obs` only. -> (days, |T|); prior mean 0 when nothing is observed."""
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


def design_mse(
    C: np.ndarray, sigma2: float, obs: np.ndarray, targets: np.ndarray, Y: np.ndarray
) -> float:
    """Mean squared error of target predictions over all available (day, target) entries."""
    pred = predict_targets(C, sigma2, obs, targets, Y)  # (days, |T|)
    truth = Y[:, targets]
    ok = ~np.isnan(truth)
    return float(np.mean((truth[ok] - pred[ok]) ** 2))
