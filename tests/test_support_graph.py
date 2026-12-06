"""Support-graph preconditioner (idea 053): known answer, mode ordering, certified picks."""

import numpy as np
import scipy.sparse as sp

from src.acquisition.selectors import select_adaptive, select_direct
from src.analysis.flops import step_flops
from src.gp.model import build_problem
from src.solvers.preconditioners import SupportGraph, split_long_edges


def _triangle():
    """Path 0-1-2 plus the long edge 0-2 (unit weights), A = L + I = 4I - 11^T."""
    A = sp.csr_matrix(4.0 * np.eye(3) - np.ones((3, 3)))
    coords = np.array([[0.0], [1.0], [2.0]])
    return A, coords


def test_known_answer_drop_mode():
    """P = [[2,-1,0],[-1,3,-1],[0,-1,2]], u = (1,0,-1): A = P + u u^T, eig(P^-1 A) = {1,1,2}."""
    A, coords = _triangle()
    A_loc, u, v, w = split_long_edges(A, coords, 1.5)
    assert (u.tolist(), v.tolist(), w.tolist()) == ([0], [2], [1.0])
    assert A_loc[0, 2] == 0.0 and A_loc[0, 0] == 3.0
    M = SupportGraph(A, coords, 1.5, "drop", "MMD_AT_PLUS_A")
    P = np.array([[2.0, -1, 0], [-1, 3, -1], [0, -1, 2]])
    Z = M.apply(np.eye(3))  # (3, 3) = P^{-1}
    assert np.allclose(Z, np.linalg.inv(P))
    ev = np.sort(np.linalg.eigvals(Z @ A.toarray()).real)
    assert np.allclose(ev, [1.0, 1.0, 2.0])
    assert M.n_long == 1


def test_lump_mode_bounds_and_metis_perm():
    """lump: P >= A, so eig(P^-1 A) in (0, 1]; drop: >= 1. Checked on a small grid_long A."""
    cfg = {
        "graph": {"kind": "grid_long", "side": 10, "dim": 2, "weight_low": 0.5,
                  "weight_high": 1.5, "long_frac": 0.05},
        "gp": {"tau": 0.1, "sigma2": 0.5, "n_observed": 5},
        "pool": {"kind": "random", "size": 8},
        "targets": {"kind": "all"},
    }  # fmt: skip
    prob = build_problem(cfg, np.random.default_rng(3))
    A = prob.A.toarray()
    for mode, lo, hi in (("drop", 1.0, np.inf), ("lump", 0.0, 1.0)):
        M = SupportGraph(prob.A, prob.coords, 1.5, mode, "ND_METIS")
        assert M.n_long == 5
        ev = np.linalg.eigvals(M.apply(np.eye(prob.n)) @ A).real
        assert ev.min() > lo - 1e-9 and ev.max() < hi + 1e-9


def test_certified_pick_and_cost_accounting():
    cfg = {
        "graph": {"kind": "grid_long", "side": 16, "dim": 2, "weight_low": 0.5,
                  "weight_high": 1.5, "long_frac": 0.05},
        "gp": {"tau": 0.1, "sigma2": 0.5, "n_observed": 10},
        "pool": {"kind": "random", "size": 16},
        "targets": {"kind": "all"},
    }  # fmt: skip
    prob = build_problem(cfg, np.random.default_rng(7))
    _, g = select_direct(prob, {"name": "d", "ordering": "MMD_AT_PLUS_A", "batch": 16})
    mcfg = {"name": "sup", "chunk": 1, "max_iters": 500, "eps_abs": 0.0, "eps_rel": 0.0,
            "precond": {"kind": "support", "radius": 1.5}}  # fmt: skip
    sel = select_adaptive(prob, mcfg)
    rec = sel.as_record()
    assert sel.status == "certified"
    assert sel.chosen == prob.candidates[np.argmax(g)]
    assert rec["precond_n_long"] == round(0.05 * 256)
    eq = rec["precond_matvec_equiv"]
    assert eq > 0.0
    assert np.isclose(rec["work_equiv"], rec["matvecs"] + eq * rec["precond_applies"])
    base = step_flops({**rec, "n": prob.n, "nnz": prob.A.nnz, "precond_setup_flops": 0.0}, 11.0)
    full = step_flops({**rec, "n": prob.n, "nnz": prob.A.nnz}, 11.0)
    assert np.isclose(full - base, rec["precond_setup_flops"])


def test_no_long_edges_is_exact_preconditioner():
    """Without long edges P = A, so every PCG column converges in one iteration."""
    cfg = {
        "graph": {"kind": "grid_long", "side": 12, "dim": 2, "weight_low": 0.5,
                  "weight_high": 1.5, "long_frac": 0.0},
        "gp": {"tau": 0.1, "sigma2": 0.5, "n_observed": 5},
        "pool": {"kind": "random", "size": 8},
        "targets": {"kind": "all"},
    }  # fmt: skip
    prob = build_problem(cfg, np.random.default_rng(1))
    mcfg = {"name": "sup", "chunk": 1, "max_iters": 50, "eps_abs": 0.0, "eps_rel": 0.0,
            "precond": {"kind": "support"}}  # fmt: skip
    sel = select_adaptive(prob, mcfg)
    rec = sel.as_record()
    assert rec["precond_n_long"] == 0
    assert rec["iters_max"] <= 2


def test_method_ratio_summary_pairs_seeds():
    from src.analysis.method_ratio_summary import cell_rows

    def rec(seed, method, wall, status="certified"):
        return {"step": 0, "graph.long_frac": 0.05, "gp.tau": 0.1, "seed": seed, "n": 9,
                "method": method, "wall_seconds": wall, "work_equiv": 1.0, "iters_max": 3,
                "status": status, "regret": 0.0}  # fmt: skip

    recs = [rec(1, "a", 1.0), rec(1, "ref", 4.0, "exact")]
    recs += [rec(2, "a", 3.0), rec(2, "ref", 2.0, "exact")]
    (row,) = cell_rows(recs, ["a"], ["ref"], {"ref": 0.6})
    assert np.isclose(row["a/ref.wall"]["mean"], (0.25 + 1.5) / 2)
    assert row["a/ref.wins"] == "1/2" and row["bad_picks"] == 0
