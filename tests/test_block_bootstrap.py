"""170: per-day losses and the season-stratified block bootstrap."""

from __future__ import annotations

import numpy as np

from src.analysis.block_bootstrap import block_indices, bootstrap
from src.gp.heldout import daily_sq_error, design_mse


def test_daily_sq_error_sums_to_design_mse() -> None:
    rng = np.random.default_rng(0)
    m, days = 8, 30
    X = rng.standard_normal((m, m))
    C = X @ X.T / m + 0.1 * np.eye(m)
    Y = rng.standard_normal((days, m))
    Y[rng.random((days, m)) < 0.2] = np.nan
    obs, T = np.array([0, 2, 5]), np.array([1, 3, 7])
    sse, cnt = daily_sq_error(C, 0.3, obs, T, Y)
    assert sse.shape == (days,) and cnt.sum() == np.sum(~np.isnan(Y[:, T]))
    assert np.isclose(sse.sum() / cnt.sum(), design_mse(C, 0.3, obs, T, Y))


def test_block_indices_keep_seasons_and_blocks() -> None:
    rng = np.random.default_rng(1)
    groups = [np.arange(0, 10), np.arange(10, 25)]
    idx = block_indices(groups, 4, rng)
    assert idx.size == 25
    assert np.all(idx[:10] < 10) and np.all(idx[10:] >= 10)  # each season resampled within itself
    first = idx[:4]  # one block = 4 consecutive (circular) season days
    assert np.all(np.diff(first) % 10 == 1)


def test_bootstrap_known_answer_toy() -> None:
    # Codex 12-07e toy: d = (1,1,1,1,-1,-1,-1,-1) in one season; R = mean(resampled d) / 10.
    # IID: var of the mean 1/8. Circular blocks of 4 (8 starts): block means 1, .5, 0, -.5, -1, -.5,
    # 0, .5 -> variance 3/8; two blocks -> 3/16 (Codex's non-circular 2-block toy gives 1/2).
    d = np.array([1, 1, 1, 1, -1, -1, -1, -1], float)
    sse_r = np.full(8, 10.0)
    sse_g = sse_r - d  # R = mean(d) / 10 per resample
    dates = np.array([f"2024-07-{i + 1:02d}" for i in range(8)])
    out = bootstrap(sse_g, sse_r, dates, [1, 4], 4000, 0)
    assert np.isclose(out["R"], 0.0)
    se1, se4 = out["per_block"]["1"]["se"], out["per_block"]["4"]["se"]
    assert abs(se1 - np.sqrt(1 / 8) / 10) < 0.004  # IID: sd of mean = sqrt(1/8), scaled by 1/10
    assert abs(se4 - np.sqrt(3 / 16) / 10) < 0.004
