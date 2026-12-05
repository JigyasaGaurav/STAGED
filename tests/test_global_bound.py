"""Global certificate (031): known-answer path, submodularity, online bound >= optimum."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from src.acquisition.global_bound import brute_force_optimum, objective, online_upper, topk_sum
from src.acquisition.selectors import select_adaptive
from tests.test_core import dense_scores, small_problem

CERT = {"name": "c", "chunk": 2, "max_iters": 2000, "eps_abs": 0.0, "eps_rel": 1e-9,
        "precond": {"kind": "jacobi"}, "diag_bound": "quadratic",
        "keep_intervals": True}  # fmt: skip


def _path4() -> np.ndarray:
    L = np.diag([1.0, 2.0, 2.0, 1.0]) - np.eye(4, k=1) - np.eye(4, k=-1)
    return L + np.eye(4)  # tau = 1, unit weights


def test_path_known_answer():
    """Unit 4-path, tau = sigma2 = 1, all targets: optimum pair = endpoints, F = 128/231, and
    the t = 0 online bound (two largest initial gains) is 199/357."""
    A0, T = _path4(), np.arange(4)
    best, arg = brute_force_optimum(A0, np.arange(4), 2, T, 1.0)
    assert arg == (0, 3)
    assert Fraction(best).limit_denominator(10_000) == Fraction(128, 231)
    g0 = np.array([objective(A0, [i], T, 1.0) for i in range(4)])
    assert Fraction(topk_sum(g0, 2)).limit_denominator(10_000) == Fraction(199, 357)


def test_topk_and_online_upper():
    assert topk_sum(np.array([3.0, 1.0, 2.0]), 2) == 5.0
    assert topk_sum(np.array([3.0]), 2) == 3.0
    assert online_upper(np.array([0.0, 2.0, 3.0]), np.array([5.0, 2.5, 4.0])) == (4.5, 1)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_diminishing_returns(seed):
    """M-matrix A_0, 0/1 targets: g_i(S) >= g_i(T) for S subset of T (random nested sets)."""
    prob = small_problem(seed, kind="knn", tau=0.05)
    A0, T, s2 = prob.A.toarray(), prob.targets, prob.sigma2
    rng = np.random.default_rng(seed)
    nodes = rng.permutation(prob.n)
    S, Tset, i = list(nodes[:3]), list(nodes[:8]), int(nodes[10])
    gS = objective(A0, S + [i], T, s2) - objective(A0, S, T, s2)
    gT = objective(A0, Tset + [i], T, s2) - objective(A0, Tset, T, s2)
    assert gS >= gT - 1e-12


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("k", [2, 3])
def test_online_bounds_cover_optimum(seed, k):
    """Exact and certified online bounds (greedy path, certified intervals) are >= the true
    optimum over all k-subsets of a 16-node pool, and the certified lower value <= F(greedy)."""
    prob = small_problem(seed, kind="grid", tau=0.2)
    prob.candidates = prob.candidates[:: max(1, prob.candidates.size // 16)][:16]
    A0, T, s2 = prob.A.toarray(), prob.targets, prob.sigma2
    opt, _ = brute_force_optimum(A0, prob.candidates, k, T, s2)
    F, V, top_g, top_h, L = [0.0], [0.0], [], [], 0.0
    p = prob
    for t in range(k + 1):
        g = dense_scores(p)
        sel = select_adaptive(p, CERT)
        lo, hi = np.asarray(sel.extra["lo"]), np.asarray(sel.extra["hi"])
        assert (lo <= g * (1 + 1e-9) + 1e-15).all() and (g <= hi * (1 + 1e-9) + 1e-15).all()
        top_g.append(topk_sum(g, k))
        top_h.append(topk_sum(hi, k))
        b = int(np.argmax(g))
        assert sel.chosen == int(p.candidates[b])
        if t < k:
            F.append(F[-1] + g[b])
            V.append(V[-1] + hi[b])
            L += lo[b]
            p = p.observe(int(p.candidates[b]))
    U, _ = online_upper(np.array(F), np.array(top_g))
    Uc, _ = online_upper(np.array(V), np.array(top_h))
    assert F[-1] <= opt * (1 + 1e-12) <= U * (1 + 1e-9) <= Uc * (1 + 1e-9) + 1e-15
    assert L <= F[-1] * (1 + 1e-9)
    assert F[-1] / opt >= 1 - 1 / np.e  # Nemhauser guarantee, sanity


@pytest.mark.parametrize("seed", [0, 1])
def test_tighten_topk_keeps_pick_and_meets_rule(seed):
    """033: the tighten phase keeps the pick, keeps exact gains inside the intervals, and ends
    with TopSum_k(h) - TopSum_k(l) <= rel * TopSum_k(l); off (k = 0) spends nothing."""
    prob = small_problem(seed, kind="knn", tau=0.05)
    g = dense_scores(prob)
    base = select_adaptive(prob, CERT)
    k, rel = 5, 0.01
    tight = select_adaptive(prob, {**CERT, "tighten_topk": k, "tighten_rel": rel})
    assert base.extra["tighten_matvecs"] == 0
    assert tight.chosen == base.chosen == int(prob.candidates[np.argmax(g)])
    lo, hi = np.asarray(tight.extra["lo"]), np.asarray(tight.extra["hi"])
    assert (lo <= g * (1 + 1e-9) + 1e-15).all() and (g <= hi * (1 + 1e-9) + 1e-15).all()
    s_lo = topk_sum(lo, k)
    assert topk_sum(hi, k) - s_lo <= rel * s_lo * (1 + 1e-12)
    assert topk_sum(hi, k) <= topk_sum(np.asarray(base.extra["hi"]), k)
    assert tight.work["matvecs"] == base.work["matvecs"] + tight.extra["tighten_matvecs"]


def test_tighten_to_zero_recovers_exact_ratio():
    """Known answer (queue 72): with a vanishing tolerance the certified online bound and the
    certified value both equal their exact counterparts, so the certified ratio = exact ratio."""
    prob = small_problem(0, kind="grid", tau=0.2)
    k = 3
    cfg = {**CERT, "tighten_topk": prob.candidates.size, "tighten_rel": 1e-12}
    F, V, L, top_g, top_h, p = [0.0], [0.0], 0.0, [], [], prob
    for t in range(k + 1):
        g = dense_scores(p)
        sel = select_adaptive(p, cfg)
        lo, hi = np.asarray(sel.extra["lo"]), np.asarray(sel.extra["hi"])
        top_g.append(topk_sum(g, k))
        top_h.append(topk_sum(hi, k))
        b = int(np.argmax(g))
        if t < k:
            F.append(F[-1] + g[b])
            V.append(V[-1] + hi[b])
            L += lo[b]
            p = p.observe(int(p.candidates[b]))
    U, _ = online_upper(np.array(F), np.array(top_g))
    Uc, _ = online_upper(np.array(V), np.array(top_h))
    assert np.isclose(L / Uc, F[-1] / U, rtol=1e-6)


def test_scope_nondiagonal_weights_break_submodularity():
    """Scope of the 031 proposition (round 12-05a): with a NON-diagonal W = R^T R the objective
    can be supermodular even for an M-matrix A_0. A = [[2, -1], [-1, 2]], R = (1, -1), sigma2 = 1:
    F({1}) = F({2}) = 1/15 but F({1, 2}) = 1/6 > 2/15, so the online bound would undercount. With
    R = I (diagonal W) the same A gives 1/3 each and 7/12 <= 2/3 (diminishing returns)."""

    def F(A0: np.ndarray, S: list[int], W: np.ndarray) -> float:
        A = A0.copy()
        A[S, S] += 1.0
        return float(np.trace(W @ (np.linalg.inv(A0) - np.linalg.inv(A))))

    A0 = np.array([[2.0, -1.0], [-1.0, 2.0]])
    R = np.array([[1.0, -1.0]])
    W = R.T @ R
    fr = [Fraction(F(A0, S, W)).limit_denominator(1000) for S in ([0], [1], [0, 1])]
    assert fr == [Fraction(1, 15), Fraction(1, 15), Fraction(1, 6)]
    assert fr[2] > fr[0] + fr[1]  # supermodular pair
    assert topk_sum(np.array([1 / 15, 1 / 15]), 2) < 1 / 6  # t = 0 online bound below OPT
    fi = [Fraction(F(A0, S, np.eye(2))).limit_denominator(1000) for S in ([0], [1], [0, 1])]
    assert fi == [Fraction(1, 3), Fraction(1, 3), Fraction(7, 12)] and fi[2] <= fi[0] + fi[1]
