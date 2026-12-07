"""Coupled (breakdown-free) block PCG vs independent PCG columns (idea 057)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.solvers.block_cg import coupled_block_pcg, independent_pcg, orth
from src.solvers.pcg import WorkCounter
from src.solvers.preconditioners import Identity, Jacobi


def _spd(n: int, seed: int, tau: float = 0.05) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    W = sp.random(
        n, n, density=4.0 / n, random_state=seed, data_rvs=lambda k: rng.uniform(0.5, 1.5, k)
    )
    W = sp.triu(W, k=1)
    W = W + W.T
    L = sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W
    return (L + sp.diags(tau + rng.uniform(0, 0.1, n))).tocsr()


def test_known_answer_one_block_step() -> None:
    # A leaves span{e1, e2} invariant: block CG is exact after one block step
    # (Codex 12-06d known answer, checked by hand)
    A = sp.csr_matrix(np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 4.0]]))
    B = np.eye(3)[:, :2]
    X, info = coupled_block_pcg(A, B, Identity(), WorkCounter(), 1e-12, 10)
    assert info["iterations"] == 1 and info["conv_iter"].tolist() == [1, 1]
    assert np.allclose(X, np.array([[2.0, -1.0], [-1.0, 2.0], [0.0, 0.0]]) / 3.0, atol=1e-14)
    _, ind = independent_pcg(A, B, Identity(), WorkCounter(), 1e-12, 10)
    assert ind["conv_iter"].tolist() == [2, 2]  # scalar CG needs K_2 per column


def test_width_one_equals_independent_pcg() -> None:
    A = _spd(200, 1)
    B = np.random.default_rng(2).normal(size=(200, 1))
    w1, w2 = WorkCounter(), WorkCounter()
    X1, i1 = coupled_block_pcg(A, B, Jacobi(A), w1, 1e-10, 500)
    X2, i2 = independent_pcg(A, B, Jacobi(A), w2, 1e-10, 500)
    assert i1["iterations"] == i2["iterations"]
    assert np.allclose(X1, X2, rtol=1e-7, atol=1e-10)
    assert w1.matvecs == w2.matvecs


def test_duplicate_and_zero_columns_rank_drop() -> None:
    A = _spd(150, 3)
    rng = np.random.default_rng(4)
    b = rng.normal(size=150)
    B = np.column_stack([b, b, rng.normal(size=150), np.zeros(150)])  # dependent pair + zero column
    X, info = coupled_block_pcg(A, B, Jacobi(A), WorkCounter(), 1e-10, 500)
    assert max(info["ranks"]) <= 2  # duplicate direction dropped, zero column never active
    assert np.all(info["true_rel"][:3] < 1e-8) and np.all(X[:, 3] == 0.0)
    assert np.allclose(X[:, 0], X[:, 1])


def test_block_fewer_iterations_and_accurate() -> None:
    A = _spd(400, 5, tau=0.002)  # small tau: a few small eigenvalues dominate (048)
    B = np.eye(400)[:, np.random.default_rng(6).choice(400, 8, replace=False)]
    wc, wi = WorkCounter(), WorkCounter()
    Xc, ic = coupled_block_pcg(A, B, Jacobi(A), wc, 1e-9, 2000)
    Xi, ii = independent_pcg(A, B, Jacobi(A), wi, 1e-9, 2000)
    assert np.all(ic["conv_iter"] > 0) and np.all(ii["conv_iter"] > 0)
    assert ic["iterations"] < ii["iterations"]
    assert np.all(ic["true_rel"] < 1e-7)
    assert np.allclose(Xc, Xi, atol=1e-6 * np.abs(Xi).max())


def test_orth_drops_dependent_directions() -> None:
    Y = np.random.default_rng(7).normal(size=(50, 3))
    Q = orth(np.column_stack([Y, Y[:, 0] + Y[:, 1]]), 1e-10)
    assert Q.shape == (50, 3) and np.allclose(Q.T @ Q, np.eye(3))


def test_summary_paired_ratios() -> None:
    from src.analysis.block_cg_summary import summarize

    def rec(seed, method, mv, wall):
        return {"seed": seed, "problem": "p", "precond": "jacobi", "method": method,
                "matvecs": mv, "wall_seconds": wall, "iters_max": 1, "true_rel_max": 1e-9,
                "not_converged": 0}  # fmt: skip

    recs = [rec(1, "independent", 100, 2.0), rec(2, "independent", 200, 4.0),
            rec(1, "coupled_b8", 50, 1.0), rec(2, "coupled_b8", 180, 4.4)]  # fmt: skip
    rows = {r["method"]: r for r in summarize(recs, 0.75, 0.85)}
    b8 = rows["coupled_b8"]
    assert np.isclose(b8["matvec_ratio"]["mean"], (0.5 + 0.9) / 2) and b8["matvec_wins"] == 1
    assert np.isclose(b8["wall_ratio"]["max"], 1.1) and b8["wall_wins"] == 1
    assert rows["independent"]["matvec_ratio"]["mean"] == 1.0
