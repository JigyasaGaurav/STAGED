"""Positive-bucket screening: upper bounds on every candidate's score from k shared solves.

The posterior precision A = L + tau I + sigma^-2 sum_O e_j e_j^T is an irreducible M-matrix
(nonpositive off-diagonals, SPD), so A^{-1} >= 0 entrywise and s_i = A^{-1} e_i >= 0.
Partition the targets T into buckets B_1..B_k and solve A z_b = R^T h_b, h_b = 1 on B_b. By
symmetry z_b(i) = sum_{t in B_b} s_i(t), so

    U_i = sum_b z_b(i)^2 = sum_b (sum_{t in B_b} s_i(t))^2 >= sum_t s_i(t)^2 = ||R s_i||^2,

because every cross term s_i(t) s_i(t') is >= 0. This holds for every partition; randomness
only changes tightness (E U_i = q_i + (||R s_i||_1^2 - q_i) / k for uniform random buckets).
With (s_i)_i = (A^{-1})_ii >= 1 / A_ii (Cauchy-Schwarz), g_i <= U_i / (sigma^2 + 1 / A_ii).

If z_b is only approximate with residual r_b = R^T h_b - A zhat_b, then |z_b(i) - zhat_b(i)|
<= ||A^{-1} r_b||_2 <= ||r_b|| / lam, so z_b(i) <= zhat_b(i) + ||r_b|| / lam keeps U_i valid.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
from scipy.stats import norm


def bucket_rhs(n: int, targets: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Random balanced partition of targets into k buckets; returns R^T H as (n, k) 0/1."""
    k = min(k, targets.size)
    labels = rng.permutation(np.arange(targets.size) % k)  # (t,) balanced bucket ids
    H = np.zeros((n, k))
    H[targets, labels] = 1.0
    return H


def is_m_matrix(A: sp.spmatrix) -> bool:
    """Nonpositive off-diagonals and positive diagonal (with SPD this gives A^{-1} >= 0)."""
    C = sp.coo_matrix(A)
    off = C.row != C.col
    return bool(np.all(C.data[off] <= 0.0) and np.all(A.diagonal() > 0.0))


def bucket_upper_bounds(
    Z: np.ndarray,
    cand: np.ndarray,
    A_diag: np.ndarray,
    sigma2: float,
    slack: np.ndarray | None = None,
) -> np.ndarray:
    """Score upper bounds for candidates from bucket solves Z (n, k) -> (m,).

    slack: optional (k,) bound on |z_b(i) - zhat_b(i)| (||r_b|| / lam) for inexact Z.
    """
    Zc = Z[cand, :]  # (m, k)
    if slack is not None:
        Zc = Zc + slack[None, :]
    Zc = np.maximum(Zc, 0.0)  # true z_b >= 0, so clipping keeps the bound valid
    U = np.sum(Zc**2, axis=1)  # (m,)
    return U / (sigma2 + 1.0 / A_diag[cand])


def bucket_q_bracket(Zc: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bracket [lo_i, hi_i] on q_i = ||R s_i||^2 from exact bucket solves Zc = Z[cand] (m, k).

    hi: sum_b z_b(i)^2 >= q_i (M-matrix, cross terms >= 0; see module docstring).
    lo: Cauchy-Schwarz per bucket, (sum_{t in B_b} s_i(t))^2 <= |B_b| sum_{t in B_b} s_i(t)^2,
    so sum_b z_b(i)^2 / |B_b| <= q_i (needs no sign condition). sizes: (k,) bucket sizes.
    """
    Z2 = np.maximum(Zc, 0.0) ** 2  # (m, k); true z_b >= 0, clipping only removes round-off
    return Z2 @ (1.0 / sizes), Z2.sum(axis=1)


def screened_argmax(
    ub: np.ndarray,
    exact: Callable[[np.ndarray], np.ndarray],
    batch: int,
    init: tuple[int, float] | None = None,
) -> tuple[int, float, int]:
    """Exact argmax of g over candidates given ub >= g, evaluating as few as possible.

    Visits candidates in decreasing ub order, `batch` at a time, calling exact(idx) -> g[idx];
    stops when the next unvisited ub is below the best exact score so far (those cannot win).
    init: (index, exact score) of an already-evaluated best (e.g. from a pilot); give the
    evaluated candidates ub = -inf so they are not visited again.
    Returns (argmax index, best score, number of candidates evaluated).
    """
    order = np.argsort(-ub, kind="stable")
    best_i, best_g, n_eval = (-1, -np.inf, 0) if init is None else (int(init[0]), init[1], 0)
    for s in range(0, order.size, batch):
        if ub[order[s]] < best_g:
            break
        idx = order[s : s + batch]
        idx = idx[ub[idx] > -np.inf]  # skip already-evaluated (pilot) entries in a mixed block
        if idx.size == 0:
            break
        g = exact(idx)
        n_eval += idx.size
        j = int(np.argmax(g))
        if g[j] > best_g:
            best_i, best_g = int(idx[j]), float(g[j])
    return best_i, best_g, n_eval


def predicted_cost(
    g_pilot: np.ndarray, neff_pilot: np.ndarray, k: int, n_rest: int, g_ref: float
) -> tuple[float, float]:
    """Predicted (solves, pruned fraction) of screening n_rest candidates with k buckets.

    Uses E U_i ~ q_i (1 + N_eff_i / k) (060): pilot i is predicted pruned when
    g_i (1 + N_eff_i / k) < g_ref, the predicted best score. g_pilot, neff_pilot: (m0,).
    """
    pruned = float(np.mean(g_pilot * (1.0 + neff_pilot / k) < g_ref))
    return k + (1.0 - pruned) * n_rest, pruned


def reference_score(g_pilot: np.ndarray, pool: int, kind: str) -> float:
    """Predicted best score of the pool from the pilot (never below the pilot max).

    pilot_max: max(g_pilot) (conservative: the pool max is larger).
    lognormal: fit log g ~ N(mu, s^2) on the pilot, take the 1 - 1/pool quantile.
    """
    gmax = float(g_pilot.max())
    if kind == "pilot_max":
        return gmax
    if kind == "lognormal":
        lg = np.log(g_pilot)
        q = float(np.exp(lg.mean() + lg.std(ddof=1) * norm.ppf(1.0 - 1.0 / pool)))
        return max(gmax, q)
    raise ValueError(f"unknown reference {kind!r}")


def choose_buckets(
    g_pilot: np.ndarray,
    neff_pilot: np.ndarray,
    pool: int,
    rule: dict,
) -> tuple[int, dict]:
    """Bucket count from a pilot of exact columns; 0 means skip screening.

    rule["kind"] == "predict": k in powers of two [k_min, pool / cap_div] minimizing
      predicted_cost against reference_score(rule["ref"]); screen only if that cost
      <= margin * (pool - m0).
    rule["kind"] == "neff": k = c * median N_eff clipped to [k_min, pool / cap_div]; skip when
      the predicted inflation 1 + N_eff / k exceeds the pilot spread max(g) / median(g).
    Returns (k, info) with the prediction for logging.
    """
    m0 = g_pilot.size
    n_rest = pool - m0
    k_min, k_cap = int(rule.get("k_min", 16)), pool // int(rule.get("cap_div", 8))
    if k_cap < k_min:
        return 0, {"reason": "pool too small"}
    if rule["kind"] == "predict":
        g_ref = reference_score(g_pilot, pool, rule.get("ref", "pilot_max"))
        grid = [k_min * 2**e for e in range(64) if k_min * 2**e <= k_cap]
        costs = {k: predicted_cost(g_pilot, neff_pilot, k, n_rest, g_ref) for k in grid}
        k = min(grid, key=lambda kk: costs[kk][0])
        cost, pruned = costs[k]
        info = {"pred_cost": cost, "pred_pruned": pruned, "pred_ratio": cost / n_rest,
                "ref_over_pilot_max": g_ref / float(g_pilot.max())}  # fmt: skip
        return (k if cost <= float(rule.get("margin", 0.8)) * n_rest else 0), info
    if rule["kind"] == "neff":
        neff = float(np.median(neff_pilot))
        k = int(np.clip(round(float(rule.get("c", 1.0)) * neff), k_min, k_cap))
        infl, spread = 1.0 + neff / k, float(g_pilot.max() / np.median(g_pilot))
        return (k if infl <= spread else 0), {"pred_infl": infl, "pilot_spread": spread}
    raise ValueError(f"unknown bucket rule {rule['kind']!r}")


def update_buckets(
    Z: np.ndarray, H: np.ndarray, s_j: np.ndarray, j: int, sigma2: float
) -> np.ndarray:
    """Bucket solves after observing j: A' = A + e_j e_j' / sigma2 (Sherman-Morrison).

    A'^-1 = A^-1 - s_j s_j' / (sigma2 + s_j[j]), s_j = A^-1 e_j, so
    z_b' = z_b - s_j (h_b' s_j) / (sigma2 + s_j[j]). Z, H: (n, k); s_j: (n,) -> (n, k).
    """
    c = H.T @ s_j  # (k,) bucket sums of the picked column
    return Z - np.outer(s_j, c / (sigma2 + s_j[j]))


def split_buckets(
    H: np.ndarray,
    Z: np.ndarray,
    cols: np.ndarray,
    solve: Callable[[np.ndarray], np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Split buckets `cols` in two random halves; returns (H', Z', number of new solves).

    Linearity: z(parent) = z(half 1) + z(half 2), so each split needs one new solve
    (half 1); half 2 = parent - half 1. Buckets with < 2 targets are skipped.
    H, Z: (n, k) -> (n, k + splits).
    """
    new_h = []
    keep = []
    for b in cols:
        members = np.flatnonzero(H[:, b])
        if members.size < 2:
            continue
        half = rng.choice(members, size=members.size // 2, replace=False)
        h = np.zeros(H.shape[0])
        h[half] = 1.0
        new_h.append(h)
        keep.append(int(b))
    if not keep:
        return H, Z, 0
    Hn = np.stack(new_h, axis=1)  # (n, s)
    Zn = solve(Hn)  # (n, s)
    H, Z = H.copy(), Z.copy()
    H[:, keep] -= Hn
    Z[:, keep] -= Zn
    return np.hstack([H, Hn]), np.hstack([Z, Zn]), len(keep)


def split_priority(Z: np.ndarray, survivors: np.ndarray, n_split: int) -> np.ndarray:
    """Buckets carrying most of the surviving candidates' bound mass: top n_split of
    sum_{i in survivors} z_b(i)^2 (these cross terms inflate the bounds that did not prune)."""
    mass = np.sum(Z[survivors, :] ** 2, axis=0)  # (k,)
    return np.argsort(-mass, kind="stable")[:n_split]
