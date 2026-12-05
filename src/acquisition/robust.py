"""Range-robust greedy design over a priority interval (idea 041, queue 96).

Two target groups with W(a) = a W1 + (1 - a) W2, so for a fixed set S the objective
F_a(S) = a F1(S) + (1 - a) F2(S) is affine in a (039). Let V_a be the value of the plain greedy
design at priority a (same budget k). The endpoint ratios r_a(S) = F_a(S) / V_a, a in {lo, hi},
measure how close S comes to what greedy would reach had the priority been known.

Designs:
- `robust_greedy` with cap None: picks argmax_i min_a r_a(S + i) (maximin greedy, a heuristic).
- `robust_greedy` with a cap c: greedy on sum_a min(r_a(S), c) (SATURATE's truncated objective,
  Krause, McMahan, Guestrin, Gupta, JMLR 2008), stopping when every ratio reaches c.
- `saturate`: binary search on c for the largest c the capped greedy reaches within k picks
  (the fixed-budget variant; the paper relaxes the budget by a log factor for its guarantee),
  remaining picks filled by maximin greedy.

Upper bound on any design (`online_bound` + `mixture_weights`): for weights w in [0, 1],
min_a r_a(S) <= w r_lo(S) + (1 - w) r_hi(S) = u1 F1(S) + u2 F2(S) =: F_u(S), a nonnegative
combination of the group objectives (diagonal nonnegative W, so F_u is monotone submodular, 031).
For any set G, max_{|S| <= k} F_u(S) <= F_u(G) + sum of the k largest marginal gains of F_u at G
(Nemhauser-Wolsey online bound; we take the min over the prefixes of a greedy path),
so U = min_w [that bound] caps max_S min_a r_a(S): no k-set can
lose less than 1 - U at the worse endpoint.
"""

from __future__ import annotations

import numpy as np

from src.acquisition.failure import observe_cov
from src.acquisition.priority import group_gains


def robust_greedy(
    C0: np.ndarray, pool: np.ndarray, T1: np.ndarray, T2: np.ndarray, s2: float,
    alphas: np.ndarray, V: np.ndarray, k: int, cap: float | None = None,
    start: list[int] | None = None,
) -> tuple[list[int], np.ndarray, bool]:  # fmt: skip
    """Greedy on min_a r_a (cap None) or sum_a min(r_a, cap), from the picks `start`.

    alphas (p,), V (p,) endpoint priorities and greedy values. Returns (picks, (F1, F2), reached),
    reached = every ratio >= cap (always False when cap is None). Stops at k picks or when reached.
    """
    C, cand, picks = C0.copy(), pool.copy(), []
    f = np.zeros(2)  # (F1, F2) of the current set
    for b in start or []:
        g1, g2 = group_gains(C, cand, T1, T2, s2)
        j = int(np.flatnonzero(cand == b)[0])
        f += (g1[j], g2[j])
        picks.append(b)
        observe_cov(C, b, s2)
        cand = cand[cand != b]

    def ratios(f1: np.ndarray, f2: np.ndarray) -> np.ndarray:
        """(p, m) endpoint ratios for candidate group values f1, f2 (m,)."""
        return (alphas[:, None] * f1 + (1 - alphas[:, None]) * f2) / V[:, None]

    tol = 1e-12  # treat ratios within rounding of the cap as reached
    while len(picks) < k:
        if cap is not None and np.all(ratios(f[:1], f[1:]) >= cap - tol):
            return picks, f, True
        g1, g2 = group_gains(C, cand, T1, T2, s2)  # (m,), (m,)
        r = ratios(f[0] + g1, f[1] + g2)  # (p, m)
        score = r.min(axis=0) if cap is None else np.minimum(r, cap).sum(axis=0)
        j = int(np.argmax(score))
        b = int(cand[j])
        f += (g1[j], g2[j])
        picks.append(b)
        observe_cov(C, b, s2)
        cand = cand[cand != b]
    reached = cap is not None and bool(np.all(ratios(f[:1], f[1:]) >= cap - tol))
    return picks, f, reached


def saturate(
    C0: np.ndarray, pool: np.ndarray, T1: np.ndarray, T2: np.ndarray, s2: float,
    alphas: np.ndarray, V: np.ndarray, k: int, iters: int,
) -> tuple[list[int], np.ndarray, float]:  # fmt: skip
    """Fixed-budget SATURATE: largest cap c in [0, 1] reached within k picks (bisection, `iters`
    steps), then fill to k picks with maximin greedy. Returns (picks, (F1, F2), c)."""
    lo, hi, best = 0.0, 1.0, []
    for _ in range(iters):
        c = 0.5 * (lo + hi)
        picks, _, reached = robust_greedy(C0, pool, T1, T2, s2, alphas, V, k, cap=c)
        if reached:
            lo, best = c, picks
        else:
            hi = c
    picks, f, _ = robust_greedy(C0, pool, T1, T2, s2, alphas, V, k, start=best)
    return picks, f, lo


def online_bound(
    C0: np.ndarray, pool: np.ndarray, T1: np.ndarray, T2: np.ndarray, s2: float,
    u: tuple[float, float], G: list[int], k: int,
) -> float:  # fmt: skip
    """Upper bound on max_{|S| <= k} u1 F1(S) + u2 F2(S).

    min over prefixes G_t (t = 0..|G|) of F_u(G_t) + the k largest marginal gains at G_t; t = 0 is
    the sum of the k best singletons (exact for a modular objective)."""
    C, cand, val, best = C0.copy(), pool.copy(), 0.0, np.inf
    for t in range(len(G) + 1):
        g1, g2 = group_gains(C, cand, T1, T2, s2)
        gu = u[0] * g1 + u[1] * g2  # (m,) marginal gains of F_u at G_t
        best = min(best, val + float(np.sort(gu)[-k:].sum()))
        if t == len(G):
            break
        j = int(np.flatnonzero(cand == G[t])[0])
        val += float(gu[j])
        observe_cov(C, G[t], s2)
        cand = cand[cand != G[t]]
    return best


def mixture_weights(alphas: np.ndarray, V: np.ndarray, w: float) -> tuple[float, float]:
    """(u1, u2) with w r_lo(S) + (1 - w) r_hi(S) = u1 F1(S) + u2 F2(S); alphas = (lo, hi)."""
    c = np.array([w / V[0], (1 - w) / V[1]])  # (2,)
    return float(c @ alphas), float(c @ (1 - alphas))
