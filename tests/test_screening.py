"""Positive-bucket screening: known answer, validity on random partitions, exact argmax."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.acquisition.bounds import exact_scores
from src.acquisition.screening import bucket_rhs, bucket_upper_bounds, is_m_matrix, screened_argmax
from src.gp.model import laplacian


def test_known_answer_separate_and_merged_buckets() -> None:
    # A = [[3,-1],[-1,2]], A^-1 = [[2,1],[1,3]]/5, R = I, sigma2 = 1: g = (1/7, 1/4).
    A = np.array([[3.0, -1.0], [-1.0, 2.0]])
    S = np.linalg.inv(A)
    cand, targets = np.array([0, 1]), np.array([0, 1])
    g = exact_scores(S, cand, targets, 1.0)
    assert np.allclose(g, [1 / 7, 1 / 4])
    # separate buckets: U = q, ub = (3/20, 4/15); certified 1/4 prunes candidate 0
    ub = bucket_upper_bounds(S @ np.eye(2), cand, np.diag(A), 1.0)
    assert np.allclose(ub, [3 / 20, 4 / 15])
    assert ub[0] < g[1]
    # one merged bucket: z = (3/5, 4/5), ub_0 = 27/100 > 1/4, no pruning
    ub1 = bucket_upper_bounds(S @ np.ones((2, 1)), cand, np.diag(A), 1.0)
    assert np.isclose(ub1[0], 27 / 100)
    assert ub1[0] > g[1]


def _random_problem(rng: np.random.Generator, n: int = 60) -> sp.csr_matrix:
    W = sp.random(n, n, density=0.08, random_state=rng, data_rvs=lambda s: rng.uniform(0.2, 2.0, s))
    W = sp.triu(W, 1)
    W = (W + W.T).tocsr()
    obs = np.zeros(n)
    obs[rng.choice(n, 5, replace=False)] = 2.0
    return (laplacian(W) + sp.diags(0.05 + obs)).tocsr()


def test_bounds_valid_for_every_random_partition_and_slack() -> None:
    rng = np.random.default_rng(3407)
    A = _random_problem(rng)
    assert is_m_matrix(A)
    n = A.shape[0]
    S = np.linalg.inv(A.toarray())
    cand, targets = np.arange(n), rng.choice(n, 25, replace=False)
    g = exact_scores(S, cand, targets, 0.5)
    for k in (1, 3, 7, 25):
        H = bucket_rhs(n, targets, k, rng)
        assert np.allclose(H.sum(axis=1)[targets], 1.0) and H.sum() == targets.size
        Z = S @ H  # (n, k)
        ub = bucket_upper_bounds(Z, cand, A.diagonal(), 0.5)
        assert np.all(ub >= g * (1 - 1e-12))
        # perturbed Z with slack = max error stays valid
        E = rng.uniform(-1e-3, 1e-3, Z.shape)
        ub_s = bucket_upper_bounds(Z + E, cand, A.diagonal(), 0.5, slack=np.full(Z.shape[1], 1e-3))
        assert np.all(ub_s >= g * (1 - 1e-12))
    # k = |targets| gives U = q exactly
    Z = S @ bucket_rhs(n, targets, targets.size, rng)
    U = bucket_upper_bounds(Z, cand, A.diagonal(), 0.0) / A.diagonal()  # sigma2 0: ub = U A_ii
    assert np.allclose(U, np.sum(S[targets, :] ** 2, axis=0))


def test_not_m_matrix_detected() -> None:
    assert not is_m_matrix(sp.csr_matrix(np.array([[2.0, 0.5], [0.5, 2.0]])))


def test_screened_argmax_exact_and_prunes() -> None:
    rng = np.random.default_rng(1)
    g = rng.uniform(0, 1, 200)
    ub = g + rng.uniform(0, 0.05, 200)
    calls: list[int] = []

    def exact(idx: np.ndarray) -> np.ndarray:
        calls.append(idx.size)
        return g[idx]

    i, best, n_eval = screened_argmax(ub, exact, 4)
    assert i == int(np.argmax(g)) and best == g.max()
    assert n_eval == sum(calls) < 200
    # a useless bound evaluates everything and is still exact
    i2, _, n2 = screened_argmax(np.full(200, 2.0), lambda j: g[j], 16)
    assert i2 == int(np.argmax(g)) and n2 == 200


def test_summary_aggregate_by_hand() -> None:
    from src.analysis.bucket_screen_summary import aggregate

    base = {"gp.tau": 0.1, "targets.kind": "all", "k": 4, "pool": 8, "violations": 0,
            "n_eval": 2, "infl_median": 2.0, "neff_median": 10.0, "ratio_solve": 0.5}  # fmt: skip
    recs = [
        {**base, "seed": 1, "pruned_oracle": 0.5, "ratio_rhs": 0.75, "same_pick": True},
        {**base, "seed": 2, "pruned_oracle": 0.25, "ratio_rhs": 1.25, "same_pick": True},
    ]
    row = aggregate(recs)[(0.1, "all", 4, 8)]
    assert row["pruned_oracle"] == (0.375, 0.25, 0.5)
    assert row["wins_rhs"] == 1 and row["n_seeds"] == 2 and row["all_same_pick"]


def test_update_buckets_matches_fresh_solve_and_stays_valid() -> None:
    from src.acquisition.screening import update_buckets

    rng = np.random.default_rng(7)
    A = _random_problem(rng)
    n, sigma2 = A.shape[0], 0.5
    targets = rng.choice(n, 30, replace=False)
    H = bucket_rhs(n, targets, 6, rng)
    Ad = A.toarray()
    Z = np.linalg.solve(Ad, H)
    for j in (3, 17, 41):  # three greedy observations in a row
        s_j = np.linalg.solve(Ad, np.eye(n)[:, j])
        Z = update_buckets(Z, H, s_j, j, sigma2)
        Ad[j, j] += 1.0 / sigma2
        np.testing.assert_allclose(Z, np.linalg.solve(Ad, H), atol=1e-12)
    S = np.linalg.inv(Ad)
    cand = np.arange(n)
    g = exact_scores(S, cand, targets, sigma2)
    assert np.all(bucket_upper_bounds(Z, cand, np.diag(Ad), sigma2) >= g * (1 - 1e-12))


def test_greedy_totals_by_hand() -> None:
    from src.analysis.bucket_screen_summary import greedy_totals

    rs = [
        {"seed": 1, "step": s, "k": 4, "n_eval": e, "pool": p, "bucket0_seconds": b,
         "screened_seconds": 1.0, "unscreened_seconds": 4.0, "violations": 0, "same_pick": True}
        for s, e, p, b in [(0, 2, 10, 0.5), (1, 4, 9, 0.0)]
    ]  # fmt: skip
    t = greedy_totals(rs)[1]
    assert t["rhs_ratio"] == (4 + 2 + 4) / 19 and t["wall_ratio"] == 2.5 / 8.0
    assert t["eval_per_step"] == [2, 4] and t["drift"] == 0.0


def test_split_buckets_matches_fresh_partition_and_tightens() -> None:
    from src.acquisition.screening import split_buckets, split_priority

    rng = np.random.default_rng(11)
    A = _random_problem(rng)
    n = A.shape[0]
    Ad = A.toarray()
    targets = rng.choice(n, 40, replace=False)
    H = bucket_rhs(n, targets, 4, rng)
    Z = np.linalg.solve(Ad, H)
    cand = np.arange(n)
    ub0 = bucket_upper_bounds(Z, cand, A.diagonal(), 0.5)
    cols = split_priority(Z, cand[:10], 2)
    assert cols.size == 2
    H2, Z2, s = split_buckets(H, Z, cols, lambda B: np.linalg.solve(Ad, B), rng)
    assert s == 2 and H2.shape[1] == 6
    np.testing.assert_allclose(H2.sum(axis=1), H.sum(axis=1))  # still a partition of the targets
    assert set(np.unique(H2)) <= {0.0, 1.0}
    np.testing.assert_allclose(Z2, np.linalg.solve(Ad, H2), atol=1e-12)
    ub1 = bucket_upper_bounds(Z2, cand, A.diagonal(), 0.5)
    g = exact_scores(np.linalg.inv(Ad), cand, targets, 0.5)
    assert np.all(ub1 <= ub0 * (1 + 1e-12)) and np.all(ub1 >= g * (1 - 1e-12))


def test_choose_buckets_known_answers() -> None:
    from src.acquisition.screening import choose_buckets, predicted_cost, reference_score

    # pilot: one strong column (g 1) and three weak ones (g 0.1, N_eff 10)
    g = np.array([1.0, 0.1, 0.1, 0.1])
    neff = np.array([10.0, 10.0, 10.0, 10.0])
    # k 16: weak ub 0.1 * (1 + 10/16) = 0.1625 < 1 -> 3/4 pruned; cost 16 + 0.25 * 1020
    assert predicted_cost(g, neff, 16, 1020, 1.0) == (16 + 0.25 * 1020, 0.75)
    k, info = choose_buckets(g, neff, 1024, {"kind": "predict", "k_min": 16, "margin": 0.8})
    assert k == 16 and np.isclose(info["pred_ratio"], (16 + 255) / 1020)
    # flat scores: nothing predicted pruned -> skip
    k0, _ = choose_buckets(np.full(4, 0.5), neff, 1024, {"kind": "predict"})
    assert k0 == 0
    # neff rule: k = 2 * 10 -> clipped to k_min 16 ... cap 1024 / 8 = 128
    k1, i1 = choose_buckets(g, np.full(4, 100.0), 1024, {"kind": "neff", "c": 2.0})
    assert k1 == 128 and np.isclose(i1["pred_infl"], 1 + 100 / 128)  # spread 10 > 1.78
    k2, _ = choose_buckets(np.full(4, 0.5), np.full(4, 100.0), 1024, {"kind": "neff", "c": 2.0})
    assert k2 == 0  # spread 1 < inflation
    assert choose_buckets(g, neff, 64, {"kind": "predict"})[0] == 0  # 64 / 8 < k_min
    # lognormal reference: log g = (0, 0, 2, 2) -> mean 1, sd 2/sqrt(3); 1 - 1/1024 quantile
    gl = np.exp(np.array([0.0, 0.0, 2.0, 2.0]))
    want = np.exp(1.0 + 2.0 / np.sqrt(3.0) * 3.0973)  # Phi^-1(1 - 1/1024) = 3.0973
    assert np.isclose(reference_score(gl, 1024, "lognormal"), want, rtol=1e-4)
    assert reference_score(gl, 1024, "pilot_max") == gl.max()
    # flat pilot: lognormal gives the pilot max (sd 0) -> still skip
    k3, _ = choose_buckets(np.full(4, 0.5), neff, 1024, {"kind": "predict", "ref": "lognormal"})
    assert k3 == 0


def test_screened_argmax_with_pilot_init() -> None:
    rng = np.random.default_rng(5)
    g = rng.uniform(0, 1, 100)
    ub = g + 0.01
    pil = np.argsort(-g)[:3]  # pilot already holds the top 3 exactly
    ub[pil] = -np.inf
    i, best, n_eval = screened_argmax(ub, lambda j: g[j], 4, init=(int(pil[0]), float(g[pil[0]])))
    assert i == int(np.argmax(g)) and best == g.max() and n_eval == 0


def test_auto_vs_oracle_by_hand() -> None:
    from src.analysis.bucket_screen_summary import auto_vs_oracle

    c = {"gp.tau": 0.1, "targets.kind": "all", "pool": 8}
    fixed = [
        {**c, "k": 2, "seed": 1, "ratio_rhs": 0.5}, {**c, "k": 2, "seed": 2, "ratio_rhs": 1.5},
        {**c, "k": 4, "seed": 1, "ratio_rhs": 0.75}, {**c, "k": 4, "seed": 2, "ratio_rhs": 0.75},
    ]  # fmt: skip
    auto = [
        {**c, "k": "auto:p", "seed": s, "k_chosen": 4, "ratio_rhs": 0.6, "ratio_solve": 0.6,
         "violations": 0, "same_pick": True}
        for s in (1, 2)
    ]  # fmt: skip
    r = auto_vs_oracle(auto, fixed)[(0.1, "all", 8, "auto:p")]
    assert r["oracle_k"] == 4 and r["oracle"] == [0.75, 0.75]  # means 1.0 vs 0.75
    assert np.allclose(r["vs_oracle"], [0.8, 0.8])
