"""Held-out validation pieces (043): prediction formula, likelihood, panel parsing."""

from __future__ import annotations

import numpy as np
from scipy.stats import multivariate_normal

from src.data.ghcn_daily import read_tmax
from src.gp.heldout import design_mse, fit_scale_noise, neg_loglik, predict_targets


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
