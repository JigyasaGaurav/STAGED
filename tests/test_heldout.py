"""Held-out validation pieces (043): prediction formula, likelihood, panel parsing."""

from __future__ import annotations

import numpy as np
from scipy.stats import multivariate_normal

from src.data.ghcn_daily import read_tmax
from src.gp.heldout import (
    arrowhead_precision,
    bordered_precision,
    design_mse,
    fit_gp,
    fit_scale_noise,
    neg_loglik,
    predict_targets,
    prior_cov,
    region_indicator,
)


def test_two_node_prediction_known_answer():
    # Q = [[2,-1],[-1,2]], sigma2 1, C = Q^-1 = [[2,1],[1,2]]/3: observe node 0 -> node 1 is y/5.
    C = np.linalg.inv(np.array([[2.0, -1.0], [-1.0, 2.0]]))
    Y = np.array([[5.0, 0.0], [np.nan, 1.0], [-10.0, 3.0]])
    pred = predict_targets(C, 1.0, np.array([0]), np.array([1]), Y)
    assert np.allclose(pred[:, 0], [1.0, 0.0, -2.0])  # missing day falls back to prior mean 0
    assert np.isclose(design_mse(C, 1.0, np.array([0]), np.array([1]), Y), (1 + 1 + 25) / 3)


def test_neg_loglik_matches_scipy_with_missing():
    rng = np.random.default_rng(0)
    B = rng.standard_normal((4, 4))
    C = B @ B.T + np.eye(4)
    Y = rng.standard_normal((6, 4))
    Y[1, 2] = Y[4, 0] = Y[4, 3] = np.nan
    ref = 0.0
    for y in Y:
        o = ~np.isnan(y)
        ref -= multivariate_normal(
            np.zeros(o.sum()), C[np.ix_(o, o)] + 0.3 * np.eye(o.sum())
        ).logpdf(y[o])
    assert np.isclose(neg_loglik(C, 0.3, Y), ref)


def test_fit_recovers_scale_and_noise():
    rng = np.random.default_rng(1)
    m = 12
    Q = np.diag(np.full(m, 2.2)) - 1.0 * (np.eye(m, k=1) + np.eye(m, k=-1))
    C = np.linalg.inv(3.0 * Q)  # true s 3
    Y = rng.multivariate_normal(np.zeros(m), C + 0.05 * np.eye(m), size=4000)
    s, s2, _ = fit_scale_noise(Q, Y)
    assert abs(s / 3.0 - 1) < 0.1 and abs(s2 / 0.05 - 1) < 0.15


def test_read_tmax_drops_quality_flags(tmp_path):
    p = tmp_path / "X.csv"
    p.write_text(
        '"STATION","DATE","TMAX","TMAX_ATTRIBUTES"\n'
        '"X","2023-01-01","  -33",",,7,"\n'
        '"X","2023-01-02","  100",",I,7,"\n'
        '"X","2023-01-03","",""\n'
        '"X","2024-01-01","  5",",,7,"\n'
    )
    assert read_tmax(p, "2023-01-01", "2023-12-31") == {"2023-01-01": -3.3}


def test_arrowhead_marginal_is_common_mode_covariance():
    # path graph, tau 0.5, s 2, v_c 3: f-block of inv(arrowhead) == Q^-1 + v_c 11' (Schur)
    m = 5
    L = np.diag([1.0, 2, 2, 2, 1]) - (np.eye(m, k=1) + np.eye(m, k=-1))
    Q = 2.0 * (L + 0.5 * np.eye(m))
    A = arrowhead_precision(Q, 3.0)
    assert np.allclose(A[:m, m], -2.0 * 0.5)  # border = -s tau 1 since L 1 = 0
    assert np.allclose(np.linalg.inv(A)[:m, :m], prior_cov(L, 0.5, 2.0, 3.0))
    assert np.allclose(prior_cov(L, 0.5, 2.0, 3.0), np.linalg.inv(Q) + 3.0)


def test_common_mode_offset_day_predicted_from_one_sensor():
    # strong common mode, tiny local variance and noise: a constant-offset day is recovered
    # everywhere from a single sensor (queue 105 known answer).
    m = 5
    L = np.diag([1.0, 2, 2, 2, 1]) - (np.eye(m, k=1) + np.eye(m, k=-1))
    C = prior_cov(L, 1.0, 1e6, 100.0)
    Y = np.full((1, m), 7.0)
    pred = predict_targets(C, 1e-6, np.array([0]), np.arange(1, m), Y)
    assert np.allclose(pred, 7.0, atol=1e-3)


def test_fit_gp_recovers_common_mode_and_tau():
    rng = np.random.default_rng(2)
    m = 15
    L = np.diag(np.r_[1.0, np.full(m - 2, 2.0), 1.0]) - (np.eye(m, k=1) + np.eye(m, k=-1))
    C = prior_cov(L, 0.8, 3.0, 2.0)
    Y = rng.multivariate_normal(np.zeros(m), C + 0.05 * np.eye(m), size=6000)
    fit = fit_gp(L, Y, 1.0, (1.0, 1.0, 1.0, 1.0), 0.0, True, True, 3000, restarts=5)
    assert fit["nll"] <= neg_loglik(C, 0.05, Y) + 1e-6  # at least as good as the truth
    assert abs(fit["s"] / 3.0 - 1) < 0.15 and abs(fit["tau"] / 0.8 - 1) < 0.2
    assert abs(fit["v_c"] / 2.0 - 1) < 0.15 and abs(fit["sigma2"] / 0.05 - 1) < 0.3
    # flags off == the 043 fit_scale_noise path
    s, s2, nll = fit_scale_noise(L + 0.8 * np.eye(m), Y[:500])
    f0 = fit_gp(L, Y[:500], 0.8)
    assert (
        np.isclose(f0["nll"], nll, rtol=1e-10)
        and np.isclose(f0["s"], s)
        and np.isclose(f0["sigma2"], s2)
    )


def _chain_laplacian(m: int) -> np.ndarray:
    W = np.eye(m, k=1) + np.eye(m, k=-1)
    return np.diag(W.sum(axis=1)) - W


def test_bordered_precision_marginal_and_arrowhead_case():
    # 110: f-block of the bordered inverse is Q^-1 + M diag(v) M'; M = 1 is the 045 arrowhead.
    m = 6
    L = _chain_laplacian(m)
    Q = 2.0 * (L + 0.3 * np.eye(m))
    B = np.zeros((m, 2))
    B[:3, 0] = B[3:, 1] = 1.0
    M = np.hstack([np.ones((m, 1)), B])
    A = bordered_precision(Q, M, np.array([0.7, 1.5, 1.5]))
    ref = np.linalg.inv(Q) + 0.7 * np.ones((m, m)) + 1.5 * B @ B.T
    assert np.allclose(np.linalg.inv(A)[:m, :m], ref)
    assert np.allclose(ref, prior_cov(L, 0.3, 2.0, 0.7, B, 1.5))
    q1 = Q @ np.ones(m)
    arrow = np.block([[Q, -q1[:, None]], [-q1[None, :], np.array([[q1.sum() + 1 / 0.7]])]])
    assert np.allclose(arrowhead_precision(Q, 0.7), arrow)


def test_regional_offset_known_answer():
    # Two regions {0,1,2} and {3,4,5}, huge v_r, weak GMRF: observing node 0 = 5 (sigma2 tiny)
    # sets region 0's offset, so nodes 1, 2 predict ~5 and the other region stays near 0.
    m = 6
    L = _chain_laplacian(m)
    L[2, 3] = L[3, 2] = 0.0  # cut the link between the regions
    L[2, 2] -= 1.0
    L[3, 3] -= 1.0
    B = np.zeros((m, 2))
    B[:3, 0] = B[3:, 1] = 1.0
    C = prior_cov(L, 1.0, 1e3, 0.0, B, 1e4)
    pred = predict_targets(C, 1e-6, np.array([0]), np.arange(1, m), np.array([[5.0] + [0.0] * 5]))
    assert np.allclose(pred[0], [5, 5, 0, 0, 0], atol=1e-3)


def test_region_indicator_partitions_two_blobs():
    rng = np.random.default_rng(0)
    pts = np.vstack([rng.normal(0, 1, (20, 2)), rng.normal(100, 1, (15, 2))])
    B = region_indicator(pts, 2, seed=3)
    assert B.shape == (35, 2) and np.all(B.sum(axis=1) == 1)
    assert sorted(B.sum(axis=0).tolist()) == [15, 20]
    assert len({tuple(r) for r in B[:20]}) == 1 and len({tuple(r) for r in B[20:]}) == 1
    assert np.array_equal(B, region_indicator(pts, 2, seed=3))  # deterministic


def test_fit_gp_recovers_regional_variance():
    rng = np.random.default_rng(5)
    m = 16
    L = _chain_laplacian(m)
    B = np.zeros((m, 4))
    B[np.arange(m), np.arange(m) // 4] = 1.0
    C = prior_cov(L, 0.5, 2.0, 0.0, B, 1.2)
    Y = rng.multivariate_normal(np.zeros(m), C + 0.1 * np.eye(m), size=6000)
    fit = fit_gp(L, Y, 0.5, (1.0, 1.0, 1.0), restarts=3, maxiter=2000, B=B)
    assert abs(fit["s"] / 2.0 - 1) < 0.15 and abs(fit["v_r"] / 1.2 - 1) < 0.15
    assert fit["nll"] <= neg_loglik(C, 0.1, Y) + 1e-6


def test_fit_gp_rejects_singular_tau_probe():
    # 058: tau ~ 0 makes L + tau I exactly singular; the objective must return inf, not raise
    # (two 058 runs crashed in np.linalg.inv before this guard).
    m = 8
    L = _chain_laplacian(m)
    rng = np.random.default_rng(2)
    Y = rng.multivariate_normal(np.zeros(m), prior_cov(L, 0.5, 1.0) + 0.1 * np.eye(m), size=300)
    bad = fit_gp(L, Y, 0.5, (1.0, 1.0, 1e-300), fit_tau=True, maxiter=50)
    assert bad["nll"] == np.inf
    good = fit_gp(L, Y, 0.5, (1.0, 1.0, 0.5), fit_tau=True, maxiter=2000, restarts=2)
    assert np.isfinite(good["nll"]) and abs(good["tau"] / 0.5 - 1) < 0.5


def test_season_scale_known_values():
    from src.gp.heldout import season_scale

    doy = np.array([0.0, 365.25 / 4, 365.25 / 2])
    assert np.allclose(season_scale(doy, []), 1.0)
    # log a^2 = 0.5 cos(w) + 0.2 sin(w): w = 0, pi/2, pi
    assert np.allclose(season_scale(doy, [0.5, 0.2]), np.exp([0.5, 0.2, -0.5]))


def test_scaled_neg_loglik_matches_scipy_with_missing():
    rng = np.random.default_rng(2)
    G = rng.standard_normal((4, 4))
    C = G @ G.T + np.eye(4)
    Y = rng.standard_normal((6, 4))
    Y[1, 2] = Y[4, 0] = Y[4, 3] = np.nan
    a2 = np.array([0.5, 1.0, 2.0, 3.0, 0.7, 1.3])
    ref = 0.0
    for y, a in zip(Y, a2, strict=True):
        o = ~np.isnan(y)
        ref -= multivariate_normal(
            np.zeros(o.sum()), a * C[np.ix_(o, o)] + 0.3 * np.eye(o.sum())
        ).logpdf(y[o])
    assert np.isclose(neg_loglik(C, 0.3, Y, a2), ref)
    assert np.isclose(neg_loglik(C, 0.3, Y, np.ones(6)), neg_loglik(C, 0.3, Y))


def test_scaled_prediction_known_answer_and_unit_case():
    from src.gp.heldout import predicted_mse_scaled

    # C = [[2,1],[1,2]]/3, sigma2 1: weight on y0 is a2 C01 / (a2 C00 + 1) = a2/3 / (2 a2/3 + 1)
    C = np.linalg.inv(np.array([[2.0, -1.0], [-1.0, 2.0]]))
    Y = np.array([[5.0, 0.0], [np.nan, 1.0], [-10.0, 3.0]])
    a2 = np.array([1.0, 2.0, 3.0])
    pred = predict_targets(C, 1.0, np.array([0]), np.array([1]), Y, a2)
    assert np.allclose(pred[:, 0], [1.0, 0.0, -10.0 * 1.0 / 3.0])  # a2 3: (1)/(2+1) = 1/3
    unit = predict_targets(C, 1.0, np.array([0]), np.array([1]), Y, np.ones(3))
    assert np.allclose(unit, predict_targets(C, 1.0, np.array([0]), np.array([1]), Y))
    # predicted MSE: a2 C11 - a2^2 C10^2 / (a2 C00 + 1) + sigma2; a2 = 3 -> 2 - 1/3 + 1
    pm = predicted_mse_scaled(C, 1.0, np.array([0]), np.array([1]), a2)
    assert np.isclose(pm[2], 2.0 - 1.0 / 3.0 + 1.0)
    # a2 = 1 matches the dense posterior-variance formula on a random problem
    rng = np.random.default_rng(3)
    G = rng.standard_normal((6, 6))
    C6 = G @ G.T + np.eye(6)
    o, t = np.array([0, 2, 5]), np.array([1, 4])
    post = C6[np.ix_(t, t)] - C6[np.ix_(t, o)] @ np.linalg.solve(
        C6[np.ix_(o, o)] + 0.4 * np.eye(3), C6[np.ix_(o, t)]
    )
    assert np.isclose(
        predicted_mse_scaled(C6, 0.4, o, t, np.ones(1))[0], np.diag(post).mean() + 0.4
    )


def test_fit_gp_recovers_seasonal_amplitude():
    from src.gp.heldout import fit_gp, season_scale

    rng = np.random.default_rng(4)
    m, days = 10, 1500
    L = _chain_laplacian(m)
    tau, s_true, coef = 0.5, 2.0, [0.6, -0.3]
    C = np.linalg.inv(s_true * (L + tau * np.eye(m)))
    doy = np.arange(days) % 365 + 1
    a = np.sqrt(season_scale(doy, coef))
    Y = a[:, None] * rng.multivariate_normal(np.zeros(m), C, size=days)
    Y += np.sqrt(0.05) * rng.standard_normal((days, m))
    fit = fit_gp(L, Y, tau, (1.0, 0.1), 0.0, restarts=3, maxiter=3000, doy=doy, harmonics=1)
    assert np.allclose(fit["season"], coef, atol=0.08)
    assert abs(fit["s"] / s_true - 1) < 0.1
    flat = fit_gp(L, Y, tau, (1.0, 0.1), 0.0, restarts=3, maxiter=3000)
    assert flat["season"] == [] and fit["nll"] < flat["nll"] - 50
