"""Held-out validation pieces (043): prediction formula, likelihood, panel parsing."""

from __future__ import annotations

import numpy as np
from scipy.stats import multivariate_normal

from src.data.ghcn_daily import read_tmax
from src.gp.heldout import (
    arrowhead_precision,
    design_mse,
    fit_gp,
    fit_scale_noise,
    neg_loglik,
    predict_targets,
    prior_cov,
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
