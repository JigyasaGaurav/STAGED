"""074: one-swap audit (removal terms, swap deltas, bracketed vs exhaustive audit)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.solvers.selinv import removal_delta


def test_swap_known_answer_2x2() -> None:
    # Codex 12-07e: A0 = [[2,-1],[-1,3]], sigma2 = 1, start from S = {2} (index 1).
    # Removing 2 loses 1/7, adding 1 to the prior gains 1/4, so the swap gains 3/28.
    A = np.array([[2.0, -1.0], [-1.0, 4.0]])
    C = np.linalg.inv(A)  # [[4,1],[1,2]] / 7
    v = C[:, 1]
    dd, dq, loss = removal_delta(v, C @ v, C[1, 1], float(v @ v), 1.0)
    assert np.isclose(loss, 1 / 7)
    d0, q0 = np.diag(C) + dd, np.diag(C @ C) + dq  # prior: C0 = [[3,1],[1,2]] / 5
    np.testing.assert_allclose(d0, [3 / 5, 2 / 5], atol=1e-15)
    np.testing.assert_allclose(q0, [10 / 25, 5 / 25], atol=1e-15)
    delta = q0[0] / (1.0 + d0[0]) - loss
    assert np.isclose(delta, 3 / 28)
    assert np.isclose(q0[1] / (1.0 + d0[1]) - loss, 0.0)  # Delta_{j->j} = 0


def test_swap_deltas_match_brute_force() -> None:
    from src.experiments.swap_audit import swap_deltas

    rng = np.random.default_rng(5)
    n, s2 = 30, 0.5
    W = sp.random(n, n, density=0.2, random_state=rng)
    W = sp.triu(W, 1)
    W = (W + W.T).toarray()
    A0 = np.diag(W.sum(1)) - W + 0.05 * np.eye(n)
    cand = np.arange(0, n, 2)  # pool (m,) = even nodes
    S = [1, 4, 6]  # pool indices observed
    A = A0.copy()
    for b in S:
        A[cand[b], cand[b]] += 1.0 / s2
    C = np.linalg.inv(A)
    terms = []
    for b in S:
        v = C[:, cand[b]]
        terms.append(removal_delta(v[cand], (C @ v)[cand], C[cand[b], cand[b]], v @ v, s2))
    D, self_swap = swap_deltas(np.diag(C @ C)[cand], np.diag(C)[cand], terms, S, s2)
    np.testing.assert_allclose(self_swap, 0.0, atol=1e-12)
    trS = np.trace(C)
    for r, b in enumerate(S):
        for i in range(cand.size):
            if i in S:
                assert D[r, i] == -np.inf
                continue
            B = A.copy()
            B[cand[b], cand[b]] -= 1.0 / s2
            B[cand[i], cand[i]] += 1.0 / s2
            assert np.isclose(D[r, i], trS - np.trace(np.linalg.inv(B)), rtol=1e-9, atol=1e-13)


def test_selinv_audit_matches_direct_audit() -> None:
    from src.experiments.swap_audit import direct_audit, selinv_audit

    rng = np.random.default_rng(7)
    n, s2 = 50, 0.5
    W = sp.random(n, n, density=0.12, random_state=rng)
    W = sp.triu(W, 1)
    W = W + W.T
    A0 = sp.diags(np.asarray(W.sum(1)).ravel()) - W + 0.05 * sp.identity(n)
    cand = np.arange(n)
    S = [3, 11, 20, 37]
    A = sp.csc_matrix(A0 + sp.diags(np.isin(cand, S) / s2))
    C = np.linalg.inv(A.toarray())
    q, d = np.diag(C @ C), np.diag(C)
    da = direct_audit(A, cand, S, s2, batch=16)
    sa = selinv_audit(A, cand, S, 0.7 * q, 1.4 * q, d, s2, batch=16, eps_abs=0.0)
    assert np.isclose(sa["max_delta"], da["max_delta"], rtol=1e-10)
    assert sa["best"] == da["best"]
    assert 1 <= sa["contenders"] <= n


def test_online_bound_brackets_brute_force_optimum() -> None:
    # 031 bound from 073's carried greedy: greedy F <= OPT (all 3-subsets) <= min_t F_t + topk_t
    from itertools import combinations

    from src.experiments.selinv_greedy import carried_selinv_greedy

    side, s2, k = 6, 0.5, 3
    P1 = sp.diags([-np.ones(side - 1), 2 * np.ones(side), -np.ones(side - 1)], [-1, 0, 1])
    I1 = sp.identity(side)
    A0 = sp.csc_matrix(sp.kron(P1, I1) + sp.kron(I1, P1) + 0.05 * sp.identity(side**2))
    cand = np.array([0, 3, 7, 10, 14, 17, 20, 22, 27, 29, 33, 35])
    lam0 = float(np.linalg.eigvalsh(A0.toarray())[0]) * (1 - 1e-9)
    g = carried_selinv_greedy(A0, cand, s2, k, lam0, {"h_frac": 0.1}, carry_last=True)
    tr0 = np.trace(np.linalg.inv(A0.toarray()))

    def F(S: tuple[int, ...]) -> float:
        A = A0.toarray().copy()
        A[cand[list(S)], cand[list(S)]] += 1.0 / s2
        return tr0 - np.trace(np.linalg.inv(A))

    opt = max(F(S) for S in combinations(range(cand.size), k))
    Fg = F(tuple(g["picks"]))
    assert np.isclose(Fg, sum(g["gains"]), rtol=1e-10)
    Ft = np.concatenate([[0.0], np.cumsum(g["gains"])])[:k]
    ub = float(np.min(Ft + np.array(g["topk_upper"])))
    assert Fg <= opt * (1 + 1e-12) and opt <= ub * (1 + 1e-12)


def test_selinv_polish_matches_direct_local_search() -> None:
    # Start from a poor set so several swaps are needed; brackets 0.6-1.5x exact q (loose, valid).
    from src.experiments.selinv_greedy import _observe
    from src.experiments.swap_audit import direct_audit, selinv_polish

    rng = np.random.default_rng(11)
    n, s2 = 60, 0.5
    W = sp.random(n, n, density=0.1, random_state=rng)
    W = sp.triu(W, 1)
    W = W + W.T
    A0 = sp.csc_matrix(sp.diags(np.asarray(W.sum(1)).ravel()) - W + 0.02 * sp.identity(n))
    cand = np.arange(0, n, 2)
    S = [0, 1, 2]  # three neighbouring pool sites
    A = A0
    for b in S:
        A = _observe(A, int(cand[b]), s2)
    C = np.linalg.inv(A.toarray())
    q, d = np.diag(C @ C)[cand], np.diag(C)[cand]
    F = float(np.trace(np.linalg.inv(A0.toarray())) - np.trace(C))
    po = selinv_polish(A, cand, S, 0.6 * q, 1.5 * q, d, s2, 8, F, max_swaps=6)
    cur, Ad, swaps = list(S), A, []  # reference: direct local search
    for _ in range(6):
        au = direct_audit(Ad, cand, cur, s2, 8)
        if au["max_delta"] <= 1e-12 * F:
            break
        jb, ib = au["best"]
        Ad = _observe(_observe(Ad, int(cand[jb]), -s2), int(cand[ib]), s2)
        cur = [ib if x == jb else x for x in cur]
        swaps.append((jb, ib))
    assert len(swaps) >= 1
    assert [(x["out"], x["in"]) for x in po["swaps"]] == swaps
    Cf = np.linalg.inv(Ad.toarray())
    assert np.isclose(po["F"], np.trace(np.linalg.inv(A0.toarray())) - np.trace(Cf), rtol=1e-10)
    np.testing.assert_allclose(po["d"], np.diag(Cf)[cand], rtol=1e-10)
    qf = np.diag(Cf @ Cf)[cand]
    assert np.all(po["lo"] <= qf * (1 + 1e-10)) and np.all(qf <= po["hi"] * (1 + 1e-10))


def test_exact_topk_gains_match_dense_and_sit_below_brackets() -> None:
    # 080: exact top-k gains per prefix = dense brute force; the bracket term is never smaller,
    # and the exact bound still contains the brute-force optimum
    from itertools import combinations

    from src.experiments.selinv_greedy import carried_selinv_greedy
    from src.experiments.swap_audit import exact_topk_gains

    side, s2, k = 6, 0.5, 3
    P1 = sp.diags([-np.ones(side - 1), 2 * np.ones(side), -np.ones(side - 1)], [-1, 0, 1])
    I1 = sp.identity(side)
    A0 = sp.csc_matrix(sp.kron(P1, I1) + sp.kron(I1, P1) + 0.05 * sp.identity(side**2))
    cand = np.array([0, 3, 7, 10, 14, 17, 20, 22, 27, 29, 33, 35])
    lam0 = float(np.linalg.eigvalsh(A0.toarray())[0]) * (1 - 1e-9)
    g = carried_selinv_greedy(A0, cand, s2, k, lam0, {"h_frac": 0.1}, carry_last=True)
    tk = exact_topk_gains(A0, cand, g["picks"], s2, k, 4)
    Ad = A0.toarray()
    for t in range(k):
        A = Ad.copy()
        A[cand[g["picks"][:t]], cand[g["picks"][:t]]] += 1.0 / s2
        C = np.linalg.inv(A)
        rest = [i for i in range(cand.size) if i not in g["picks"][:t]]
        gd = [np.sum(C[:, cand[i]] ** 2) / (s2 + C[cand[i], cand[i]]) for i in rest]
        assert np.isclose(tk[t], np.sum(np.sort(gd)[-k:]), rtol=1e-10)
    assert np.all(np.array(g["topk_upper"]) >= tk * (1 - 1e-12))
    tr0 = np.trace(np.linalg.inv(Ad))

    def F(S: tuple[int, ...]) -> float:
        A = Ad.copy()
        A[cand[list(S)], cand[list(S)]] += 1.0 / s2
        return tr0 - np.trace(np.linalg.inv(A))

    opt = max(F(S) for S in combinations(range(cand.size), k))
    Ft = np.concatenate([[0.0], np.cumsum(g["gains"])])[:k]
    assert opt <= float(np.min(Ft + tk)) * (1 + 1e-12)
