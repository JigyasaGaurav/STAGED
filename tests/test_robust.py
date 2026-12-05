"""Range-robust design (041): modular known answer and brute-force validity of the ratio bound."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from src.acquisition.failure import observe_cov
from src.acquisition.priority import group_gains
from src.acquisition.robust import mixture_weights, online_bound, robust_greedy, saturate
from src.experiments.priority import greedy_path, path_values


def _set_values(C0, S, T1, T2, s2):
    """(F1, F2) of set S by direct Sherman-Morrison updates."""
    C, pool, f = C0.copy(), np.arange(C0.shape[0]), np.zeros(2)
    for b in S:
        g1, g2 = group_gains(C, pool, T1, T2, s2)
        f += (g1[b], g2[b])
        observe_cov(C, b, s2)
    return f


def _endpoint_V(C0, pool, T1, T2, s2, ends, k):
    vals = []
    for a in ends:
        f = path_values(*greedy_path(C0, pool, T1, T2, s2, float(a), k), k)
        vals.append(a * f[0] + (1 - a) * f[1])
    return np.array(vals)


def test_modular_known_answer():
    """Independent equal nodes, 4 north (T1) + 4 south (T2), k 2, range [0.25, 0.75].

    Greedy at 0.75 takes 2 north: V = 1.5 g. One of each gives ratio (0.75 + 0.25) g / 1.5 g = 2/3,
    the best possible (bound 2/3 at w = 1/2); the tie-broken
    alpha0 = 0.5 design takes 2 north: 1/3."""
    n, s2, k = 8, 1.0, 2
    C0, pool = np.eye(n), np.arange(n)
    T1, T2, ends = np.arange(4), np.arange(4, 8), np.array([0.25, 0.75])
    V = _endpoint_V(C0, pool, T1, T2, s2, ends, k)
    g = 0.5 / 4  # C_ii^2 / (s2 + C_ii) / |T_g|
    np.testing.assert_allclose(V, [1.5 * g, 1.5 * g])
    picks, f, _ = robust_greedy(C0, pool, T1, T2, s2, ends, V, k)
    assert min(picks) < 4 <= max(picks)  # one north, one south
    r = (ends * f[0] + (1 - ends) * f[1]) / V
    assert r.min() == pytest.approx(2 / 3)
    mid = greedy_path(C0, pool, T1, T2, s2, 0.5, k)[0]
    fm = _set_values(C0, mid, T1, T2, s2)
    assert ((ends * fm[0] + (1 - ends) * fm[1]) / V).min() == pytest.approx(1 / 3)
    u = mixture_weights(ends, V, 0.5)
    G = greedy_path(C0, pool, T1, T2, s2, u[0] / sum(u), k)[0]
    assert online_bound(C0, pool, T1, T2, s2, u, G, k) == pytest.approx(2 / 3)
    _, f_sat, c = saturate(C0, pool, T1, T2, s2, ends, V, k, 30)
    assert c == pytest.approx(2 / 3, abs=1e-6)
    assert ((ends * f_sat[0] + (1 - ends) * f_sat[1]) / V).min() == pytest.approx(2 / 3)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bound_dominates_brute_force(seed):
    """U = min_w online bound >= max over all k-sets of the worse-endpoint ratio >= every design."""
    rng = np.random.default_rng(seed)
    n, s2, k = 10, 0.5, 3
    B = rng.standard_normal((n, n))
    C0 = B @ B.T / n + 0.3 * np.eye(n)  # (n, n) SPD covariance
    pool, T1, T2, ends = np.arange(n), np.arange(5), np.arange(5, n), np.array([0.25, 0.75])
    V = _endpoint_V(C0, pool, T1, T2, s2, ends, k)

    def worst(f):
        return float(((ends * f[0] + (1 - ends) * f[1]) / V).min())

    best = max(worst(_set_values(C0, S, T1, T2, s2)) for S in combinations(range(n), k))
    U = np.inf
    for w in np.linspace(0, 1, 11):
        u = mixture_weights(ends, V, float(w))
        G = greedy_path(C0, pool, T1, T2, s2, u[0] / sum(u), k)[0]
        U = min(U, online_bound(C0, pool, T1, T2, s2, u, G, k))
    assert U >= best - 1e-12
    _, f_mm, _ = robust_greedy(C0, pool, T1, T2, s2, ends, V, k)
    picks, f_sat, c = saturate(C0, pool, T1, T2, s2, ends, V, k, 20)
    assert len(picks) == k and len(set(picks)) == k
    for f in (f_mm, f_sat):
        assert worst(f) <= best + 1e-12
    assert worst(f_sat) >= c - 1e-12
    np.testing.assert_allclose(f_sat, _set_values(C0, picks, T1, T2, s2), rtol=1e-10)
