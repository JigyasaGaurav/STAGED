"""Task `swap_audit` (074, Codex 12-07e idea 1): one-swap quality audit of the greedy design.

Exact greedy is not optimal; this asks how far its set S is from 1-swap optimality. For an
observed j in S and an unobserved pool site i, swapping j -> i changes the all-target trace by
    Delta_{j->i} = q_i^{-j} / (sigma2 + d_i^{-j}) - loss_j,
where removing j gives d^{-j}, q^{-j} and loss_j = tr(C^{-j} - C) by `removal_delta` (two
solves on A_S per j). Delta_{j->j} = 0 is a built-in check. Per seed:
- greedy: 073 selinv_carried with carry_last (its exact gains sum to F(S) = tr C_0 - tr C_S).
- direct audit (exhaustive referee): factor A_S, exact q, d for every pool site, all (j, i).
- selinv audit: the greedy's carried intervals [lo, hi] on q(A_S) shift exactly by the removal
  terms; (j, i) whose upper Delta reaches the best lower Delta get exact q solves (once per i).
- local search (direct, optional): apply the best positive swap and re-audit, up to max_swaps.
- polish (172): the same local search on brackets only (`selinv_polish`), compared swap by swap.
- 080: `audit.exact_bound` recomputes the top-k term from exact gains at every prefix (referee).
- 031 online bound: OPT <= min_t F(S_t) + (sum of the k largest upper gains at step t); with the
  local search this brackets the optimality gap: F_local / F - 1 <= gap <= opt_upper / F - 1.
Every factor/solve is timed; containment of the exact q in [lo, hi] is an untimed diagnostic.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from src.experiments.selinv_greedy import (
    _factor,
    _observe,
    _two_solves,
    carried_selinv_greedy,
    nd_ordered,
)
from src.experiments.selinv_screen import _peak_rss_gb, exact_qd
from src.gp.model import build_problem
from src.solvers.selinv import carry_delta, removal_delta, warmup_selinv
from src.utils.io import append_jsonl, seed_everything, write_json


def swap_terms(
    lu: Any, cand: np.ndarray, S: list[int], d: np.ndarray, s2: float
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Removal terms (dd (m,), dq (m,), loss) for each pool index b in S on the factor of A_S."""
    n = lu.shape[0]
    out = []
    for b in S:
        v, u = _two_solves(lu, int(cand[b]), n)
        out.append(removal_delta(v[cand], u[cand], float(d[b]), float(v @ v), s2))
    return out


def swap_deltas(
    q: np.ndarray, d: np.ndarray, terms: list, S: list[int], s2: float
) -> tuple[np.ndarray, np.ndarray]:
    """Delta_{j->i} (|S|, m) from q, d at A_S (m,); i in S masked to -inf. Also Delta_{j->j}."""
    D = np.stack([(q + dq) / (s2 + d + dd) - loss for dd, dq, loss in terms])  # (|S|, m)
    self_swap = D[np.arange(len(S)), S].copy()
    D[:, S] = -np.inf
    return D, self_swap


def direct_audit(
    A_S: sp.csc_matrix, cand: np.ndarray, S: list[int], s2: float, batch: int
) -> dict[str, Any]:
    """Exhaustive audit: exact q, d for the whole pool on A_S, then all Delta_{j->i}."""
    t = time.perf_counter()
    lu = _factor(A_S)
    q, d = exact_qd(lu, cand, batch)
    terms = swap_terms(lu, cand, S, d, s2)
    D, self_swap = swap_deltas(q, d, terms, S, s2)
    jb, ib = np.unravel_index(int(np.argmax(D)), D.shape)
    return {"seconds": time.perf_counter() - t, "q": q, "d": d, "D": D, "self_swap": self_swap,
            "max_delta": float(D[jb, ib]), "best": (int(S[jb]), int(ib))}  # fmt: skip


def selinv_audit(
    A_S: sp.csc_matrix,
    cand: np.ndarray,
    S: list[int],
    lo: np.ndarray,
    hi: np.ndarray,
    d: np.ndarray,
    s2: float,
    batch: int,
    eps_abs: float,
) -> dict[str, Any]:
    """Bracketed audit from carried [lo, hi] on q(A_S) and exact d (m,).

    q_i^{-j} = q_i + dq_i exactly, so [lo + dq, hi + dq] brackets it and Delta's bracket follows.
    certified_eps: every upper Delta <= eps_abs before any exact solve. Contender sites i (upper
    Delta >= best lower Delta for some j) get exact q; the max over them is the exact max Delta.
    """
    t = time.perf_counter()
    lu = _factor(A_S)
    terms = swap_terms(lu, cand, S, d, s2)
    Dlo, _ = swap_deltas(lo, d, terms, S, s2)
    Dhi, _ = swap_deltas(hi, d, terms, S, s2)
    certified_eps = bool(Dhi.max() <= eps_abs)
    cont = np.flatnonzero(np.any(Dhi >= Dlo.max(), axis=0))  # (c,) pool indices
    qc, _ = exact_qd(lu, cand[cont], batch)
    q = lo.copy()
    q[cont] = qc
    Dc = swap_deltas(q, d, terms, S, s2)[0][:, cont]  # exact on contender columns
    jb, ib = np.unravel_index(int(np.argmax(Dc)), Dc.shape)
    return {"seconds": time.perf_counter() - t, "max_delta": float(Dc[jb, ib]),
            "best": (int(S[jb]), int(cont[ib])), "contenders": int(cont.size),
            "cont": cont, "qc": qc, "terms": terms,
            "certified_eps": certified_eps, "max_upper": float(Dhi.max())}  # fmt: skip


def selinv_polish(
    A_S: sp.csc_matrix,
    cand: np.ndarray,
    S: list[int],
    lo: np.ndarray,
    hi: np.ndarray,
    d: np.ndarray,
    s2: float,
    batch: int,
    F: float,
    max_swaps: int,
) -> dict[str, Any]:
    """1-swap local search on brackets only (queue 172): no direct scoring of the pool.

    Each round: `selinv_audit` (contenders collapse to exact q); if the best swap j -> i gains,
    remove j (its removal terms shift d, lo, hi exactly to A_{S-j}), refactor A_{S-j} for two
    solves v = C e_i, u = C v, and add i with `carry_delta`. Brackets stay valid throughout.
    """
    t = time.perf_counter()
    lo, hi, d, cur, A, F_cur, swaps = lo.copy(), hi.copy(), d.copy(), list(S), A_S, F, []
    n = A_S.shape[0]
    converged = False
    for _ in range(max_swaps + 1):
        au = selinv_audit(A, cand, cur, lo, hi, d, s2, batch, 0.0)
        lo[au["cont"]], hi[au["cont"]] = au["qc"], au["qc"]  # exact from here on
        if au["max_delta"] <= 1e-12 * F:
            converged = True
            break
        if len(swaps) == max_swaps:
            break
        jb, ib = au["best"]
        dd, dq, _ = au["terms"][cur.index(jb)]
        d, lo, hi = d + dd, lo + dq, hi + dq  # now at A_{S-j}
        A = _observe(A, int(cand[jb]), -s2)  # negative sigma2 removes j
        v, u = _two_solves(_factor(A), int(cand[ib]), n)
        dd, dq = carry_delta(v[cand], u[cand], float(d[ib]), float(v @ v), s2)
        d, lo, hi = d + dd, lo + dq, hi + dq  # now at A_{S-j+i}
        A = _observe(A, int(cand[ib]), s2)
        cur = [ib if x == jb else x for x in cur]
        F_cur += au["max_delta"]
        swaps.append({"out": jb, "in": ib, "delta": au["max_delta"], "F": F_cur})
    return {"seconds": time.perf_counter() - t, "swaps": swaps, "F": F_cur, "converged": converged,
            "lo": lo, "hi": hi, "d": d, "S": cur}  # fmt: skip


def exact_topk_gains(
    A0: sp.csc_matrix, cand: np.ndarray, picks: list[int], s2: float, k: int, batch: int
) -> np.ndarray:
    """Sum of the k largest EXACT gains at every greedy prefix S_t, t = 0..len(picks)-1 (080).

    Referee for the bracket-based term of 031's online bound (`topk_upper`): one factorization of
    A_t and exact q, d at the not-yet-picked pool sites per step. picks index cand. -> (steps,).
    """
    out, A, alive = [], A0, np.ones(cand.size, bool)
    for b in picks:
        q, d = exact_qd(_factor(A), cand[alive], batch)
        g = q / (s2 + d)  # (alive,)
        out.append(float(np.sum(np.partition(g, -min(k, g.size))[-k:])))
        alive[b] = False
        A = _observe(A, int(cand[b]), s2)
    return np.array(out)


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    shard = cfg.get("output", {}).get("shard")
    metrics = run_dir / (f"metrics_{shard}.jsonl" if shard else "metrics.jsonl")
    done = set()
    if metrics.exists():
        with metrics.open() as f:
            done = {r["seed"] for r in map(json.loads, f)}
    sc, ac = cfg["selinv"], cfg.get("audit", {})
    batch, steps = int(sc.get("batch", 256)), int(cfg["greedy"]["steps"])
    eps_rel, max_swaps = float(ac.get("eps_rel", 0.005)), int(ac.get("max_swaps", 0))
    t_warm = warmup_selinv(str(sc.get("backend", "dense")))
    for seed in [int(x) for x in cfg["seeds"]]:
        if seed in done:
            continue
        rng = seed_everything(seed)
        prob = build_problem(cfg["problem"], rng)
        if prob.targets.size != prob.n:
            raise ValueError("swap_audit needs all targets (q_i = (A^-2)_ii)")
        s2 = prob.sigma2
        A0, cand, t_order = nd_ordered(prob, cfg)
        g = carried_selinv_greedy(A0, cand, s2, steps, float(prob.lam_floor), sc, carry_last=True)
        S, F = g["picks"], float(np.sum(g["gains"]))
        A_S = g["A_final"]
        da = direct_audit(A_S, cand, S, s2, batch)
        sa = selinv_audit(A_S, cand, S, g["lo"], g["hi"], g["d"], s2, batch, eps_rel * F)
        q, alive = da["q"], g["alive"]
        viol = int(np.sum(alive & ((q < g["lo"] * (1 - 1e-9)) | (q > g["hi"] * (1 + 1e-9)))))
        d_drift = float(np.max(np.abs(g["d"] - da["d"]) / da["d"]))
        Dpos = da["D"][np.isfinite(da["D"])]
        # 031 online bound OPT <= F(S_t) + topk_t, t = 0..k (t = k from exact gains at A_S)
        Ft = np.concatenate([[0.0], np.cumsum(g["gains"])])  # (k+1,)
        g_fin = np.where(alive, da["q"] / (s2 + da["d"]), -np.inf)
        ub = np.array(g["topk_upper"] + [float(np.sum(np.sort(g_fin)[-steps:]))]) + Ft
        opt_ub = float(ub.min())
        ex = {}
        if bool(ac.get("exact_bound", False)):  # 080: same bound from exact gains (referee)
            t_ex = time.perf_counter()
            tk = exact_topk_gains(A0, cand, S, s2, steps, batch)  # (k,)
            ub_ex = np.concatenate([tk, [ub[-1] - Ft[-1]]]) + Ft  # t = k is exact already
            ex = {"opt_upper_exact": float(ub_ex.min()),
                  "opt_upper_exact_step": int(ub_ex.argmin()),
                  "greedy_over_opt_lb_exact": F / float(ub_ex.min()),
                  "topk_bracket_over_exact": (np.array(g["topk_upper"]) / tk).tolist(),
                  "exact_bound_seconds": time.perf_counter() - t_ex}  # fmt: skip
        # local search (direct): apply the best positive swap, re-audit, repeat
        t_ls = time.perf_counter()
        cur, A, F_cur, ls = list(S), A_S, F, []
        audit = da
        for _ in range(max_swaps):
            if audit["max_delta"] <= 1e-12 * F:
                break
            jb, ib = audit["best"]
            A = _observe(A, int(cand[jb]), -s2)  # negative sigma2 removes j: A - e_j e_j'/sigma2
            A = _observe(A, int(cand[ib]), s2)
            cur = [ib if x == jb else x for x in cur]
            F_cur += audit["max_delta"]
            ls.append({"out": jb, "in": ib, "delta": audit["max_delta"], "F": F_cur})
            audit = direct_audit(A, cand, cur, s2, batch)
        t_ls = time.perf_counter() - t_ls + da["seconds"]  # incl. the first exhaustive audit
        po = selinv_polish(A_S, cand, S, g["lo"], g["hi"], g["d"], s2, batch, F, max_swaps)
        pairs = [(x["out"], x["in"]) for x in po["swaps"]]
        row = {
            "seed": seed, "n": prob.n, "pool": int(cand.size), "steps": steps,
            "t_order": t_order, "t_jit_warmup": t_warm,
            "greedy_seconds": float(np.sum(g["step_seconds"])),
            "greedy_contenders": g["contenders"],
            "picks": S, "F": F,
            "direct_seconds": da["seconds"], "selinv_seconds": sa["seconds"],
            "max_delta": da["max_delta"], "max_delta_rel": da["max_delta"] / F,
            "best_swap": list(da["best"]), "n_positive_swaps": int(np.sum(Dpos > 0)),
            "n_pairs": int(Dpos.size), "self_swap_max_abs": float(np.max(np.abs(da["self_swap"]))),
            "selinv_max_delta": sa["max_delta"], "selinv_best_swap": list(sa["best"]),
            "selinv_agree": bool(np.isclose(sa["max_delta"], da["max_delta"], rtol=1e-9,
                                            atol=1e-12 * F)),
            "selinv_contenders": sa["contenders"], "certified_eps": sa["certified_eps"],
            "eps_rel": eps_rel, "max_upper_rel": sa["max_upper"] / F,
            "bound_violations": viol, "d_max_rel_drift": d_drift,
            "opt_upper": opt_ub, "opt_upper_step": int(ub.argmin()),
            "greedy_over_opt_lb": F / opt_ub, "best_found_over_opt_lb": F_cur / opt_ub,
            "local_search": ls, "F_local": F_cur, "local_gain_rel": (F_cur - F) / F,
            "local_search_converged": audit["max_delta"] <= 1e-12 * F,
            "audit_over_greedy": sa["seconds"] / float(np.sum(g["step_seconds"])),
            "local_search_seconds": t_ls, "polish_seconds": po["seconds"],
            "polish_swaps": po["swaps"], "F_polish": po["F"], "polish_converged": po["converged"],
            "polish_same_swaps": pairs == [(x["out"], x["in"]) for x in ls],
            "polish_F_rel_diff": abs(po["F"] - F_cur) / F,
            "polish_over_local_search": po["seconds"] / t_ls,
            "polish_over_greedy": po["seconds"] / float(np.sum(g["step_seconds"])),
            "peak_rss_gb": _peak_rss_gb(), **ex,
        }  # fmt: skip
        append_jsonl(metrics, row)
        print(json.dumps({k: v for k, v in row.items() if k != "local_search"}), flush=True)
    write_json(run_dir / (f"done_{shard}.json" if shard else "done.json"), {"ok": True})
