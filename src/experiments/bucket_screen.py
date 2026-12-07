"""Task `bucket_screen`: pilot of positive-bucket screening on the cold greedy step.

Per (sweep point, seed): build the problem with the largest pool, factor A once (METIS +
SuperLU, timed), and solve every pool column directly (the unscreened baseline, timed per
column). For each bucket count k: solve the k bucket systems with the same factor (timed),
form score upper bounds, check ub >= g on every candidate, and record how many candidates
fall below the best exact score (oracle pruning). For each pool size P (a nested random
sub-pool), run the screened exact selector for real: k bucket solves plus direct solves of
the candidates visited in decreasing-ub order until no remaining ub can beat the best. The
unscreened baseline runs the same exact-solve path on every candidate (same block size).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from src.acquisition.bounds import exact_scores
from src.acquisition.screening import (
    bucket_rhs,
    bucket_upper_bounds,
    choose_buckets,
    is_m_matrix,
    screened_argmax,
)
from src.experiments.acquire import sweep_points
from src.gp.model import build_problem
from src.solvers.direct import factorize
from src.utils.io import append_jsonl, seed_everything, write_json


def _column_stats(fac, prob, cols: np.ndarray, batch: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact scores and N_eff = ||R s||_1^2 / ||R s||^2 for columns `cols`, plus solve wall."""
    m = cols.size
    g, neff = np.empty(m), np.empty(m)
    t0 = time.perf_counter()
    for s in range(0, m, batch):
        c = cols[s : s + batch]
        S = fac.solve_columns(prob.n, c, batch)  # (n, b)
        g[s : s + c.size] = exact_scores(S, c, prob.targets, prob.sigma2)
        St = S[prob.targets, :]
        neff[s : s + c.size] = np.sum(St, axis=0) ** 2 / np.sum(St**2, axis=0)
    return g, neff, time.perf_counter() - t0


def _solve_buckets(fac, H: np.ndarray, eval_batch: int) -> tuple[np.ndarray, float]:
    """Bucket solves Z = A^-1 H in eval_batch blocks, (n, k) -> (n, k), plus wall."""
    t0 = time.perf_counter()
    Z = np.empty_like(H)
    for s in range(0, H.shape[1], eval_batch):
        Z[:, s : s + eval_batch] = fac.solve(H[:, s : s + eval_batch])
    return Z, time.perf_counter() - t0


def _auto_screen(
    rule: dict[str, Any],
    P: int,
    idx: np.ndarray,
    prob,
    fac,
    g_all: np.ndarray,
    A_diag: np.ndarray,
    make_exact,
    pilot_rng: np.random.Generator,
    bucket_rng: np.random.Generator,
    batch: int,
    eval_batch: int,
    tol: float,
) -> dict[str, Any]:
    """Pilot (m0 exact columns, reused as evaluated) -> choose k -> screen the rest (queue 145).

    All solves count: pilot + k bucket solves + evaluated; k == 0 evaluates the rest plainly.
    idx: (P,) pool positions of the sub-pool.
    """
    m0 = int(rule.get("pilot", 8))
    cand = prob.candidates[idx]
    t0 = time.perf_counter()
    pil = np.sort(pilot_rng.choice(P, size=m0, replace=False))
    g_p, neff_p, _ = _column_stats(fac, prob, cand[pil], batch)
    k, info = choose_buckets(g_p, neff_p, P, rule)
    t_choose = time.perf_counter() - t0
    ib = int(np.argmax(g_p))
    init = (int(pil[ib]), float(g_p[ib]))
    viol, t_bucket = 0, 0.0
    if k > 0:
        H = bucket_rhs(prob.n, prob.targets, k, bucket_rng)
        Z, t_bucket = _solve_buckets(fac, H, eval_batch)
        ub = bucket_upper_bounds(Z, cand, A_diag, prob.sigma2)
        viol = int(np.sum(ub < g_all[idx] * (1.0 - tol)))
    else:
        ub = np.full(P, np.inf)
    ub[pil] = -np.inf  # already exact
    t1 = time.perf_counter()
    bi, bg, n_eval = screened_argmax(ub, make_exact(cand), eval_batch, init=init)
    t_eval = time.perf_counter() - t1
    g = g_all[idx]
    return {
        "k": f"auto:{rule['name']}", "k_chosen": k, "pool": P, "pilot": m0,
        "pilot_seconds": t_choose, "bucket_seconds": t_bucket, "eval_seconds": t_eval,
        "screened_seconds": t_choose + t_bucket + t_eval, "violations": viol,
        "n_eval": n_eval, "ratio_rhs": (m0 + k + n_eval) / P,
        "same_pick": bool(cand[bi] == cand[int(np.argmax(g))]),
        "pick_gap": float(g.max() - bg), "pilot_neff_median": float(np.median(neff_p)),
        **{f"rule_{a}": v for a, v in info.items() if not isinstance(v, str)},
    }  # fmt: skip


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    shard = cfg["output"].get("shard")
    metrics = run_dir / (f"metrics_{shard}.jsonl" if shard else "metrics.jsonl")
    seeds = [int(s) for s in cfg["seeds"]]
    sc = cfg["screen"]
    pool_sizes = sorted(int(p) for p in sc["pool_sizes"])
    ks = [int(k) for k in sc["buckets"]]
    batch, eval_batch = int(cfg["direct"]["batch"]), int(sc["eval_batch"])
    tol = float(sc["check_rel_tol"])
    t_start = time.perf_counter()
    for pi, point in enumerate(sweep_points(cfg)):
        for seed in seeds:
            rng = seed_everything(seed)
            pcfg = {**point["problem"], "pool": {"kind": "random", "size": pool_sizes[-1]}}
            prob = build_problem(pcfg, rng)
            if not is_m_matrix(prob.A):
                raise ValueError("A is not an M-matrix: bucket bounds would be invalid")
            d = cfg["direct"]
            fac = factorize(prob.A, d["ordering"], prob.coords, nd_metis=d.get("nd_metis"))
            g_all, neff_all, t_cols = _column_stats(fac, prob, prob.candidates, batch)
            per_col = t_cols / prob.candidates.size
            A_diag = prob.A.diagonal()
            sub_rng = np.random.default_rng([seed, int(sc["subpool_seed"])])
            order = sub_rng.permutation(prob.candidates.size)  # nested sub-pools: first P
            base = {
                "point": pi, **point["params"], "seed": seed, "n": prob.n,
                "n_targets": int(prob.targets.size), "factor_seconds": fac.setup_seconds,
                "factor_nnz": fac.factor_nnz, "referee_seconds_per_rhs": per_col,
            }  # fmt: skip

            def make_exact(cand: np.ndarray, prob=prob, fac=fac):
                def exact(j: np.ndarray) -> np.ndarray:
                    S = fac.solve_columns(prob.n, cand[j], batch)  # (n, |j|)
                    return exact_scores(S, cand[j], prob.targets, prob.sigma2)

                return exact

            subpools = {P: np.sort(order[:P]) for P in pool_sizes}
            t_plain = {}  # unscreened: same exact() path on every candidate, eval_batch blocks
            for P, idx in subpools.items():
                t1 = time.perf_counter()
                screened_argmax(np.full(P, np.inf), make_exact(prob.candidates[idx]), eval_batch)
                t_plain[P] = time.perf_counter() - t1
            for k in ks:
                H = bucket_rhs(prob.n, prob.targets, k, np.random.default_rng([seed, k]))
                Z, t_bucket = _solve_buckets(fac, H, eval_batch)  # (n, k)
                res = np.linalg.norm(H - prob.A @ Z, axis=0) / np.linalg.norm(H, axis=0)
                for P in pool_sizes:
                    idx = subpools[P]
                    cand, g, neff = prob.candidates[idx], g_all[idx], neff_all[idx]
                    ub = bucket_upper_bounds(Z, cand, A_diag, prob.sigma2)
                    viol = int(np.sum(ub < g * (1.0 - tol)))
                    gstar = float(g.max())
                    t1 = time.perf_counter()
                    bi, bg, n_eval = screened_argmax(ub, make_exact(cand), eval_batch)
                    t_eval = time.perf_counter() - t1
                    infl = ub / g
                    rec = {
                        **base, "k": int(H.shape[1]), "pool": P,
                        "bucket_seconds": t_bucket, "bucket_max_rel_res": float(res.max()),
                        "violations": viol, "pruned_oracle": float(np.mean(ub < gstar)),
                        "n_eval": n_eval, "eval_seconds": t_eval,
                        "screened_seconds": t_bucket + t_eval,
                        "unscreened_seconds": t_plain[P],
                        "ratio_rhs": (int(H.shape[1]) + n_eval) / P,
                        "ratio_solve": (t_bucket + t_eval) / t_plain[P],
                        "ratio_total": (fac.setup_seconds + t_bucket + t_eval)
                        / (fac.setup_seconds + t_plain[P]),
                        "same_pick": bool(cand[bi] == cand[int(np.argmax(g))]),
                        "pick_gap": float(gstar - bg),
                        "infl_median": float(np.median(infl)),
                        "infl_top": float(infl[int(np.argmax(g))]),
                        "neff_median": float(np.median(neff)),
                        "neff_min": float(neff.min()),
                        "g_max": gstar, "g_median": float(np.median(g)),
                    }  # fmt: skip
                    append_jsonl(metrics, rec)
                    print(
                        f"[{time.perf_counter() - t_start:7.1f}s] {point['params']} seed {seed} "
                        f"k {rec['k']} P {P}: pruned {rec['pruned_oracle']:.3f} "
                        f"eval {n_eval} ratio {rec['ratio_solve']:.3f} viol {viol}",
                        flush=True,
                    )
            for rule in sc.get("auto", []):
                for P in pool_sizes:
                    rec = _auto_screen(
                        rule, P, subpools[P], prob, fac, g_all, A_diag, make_exact,
                        np.random.default_rng([seed, int(sc["subpool_seed"]), P, 1]),
                        np.random.default_rng([seed, 2]), batch, eval_batch, tol,
                    )  # fmt: skip
                    rec = {**base, **rec, "unscreened_seconds": t_plain[P]}
                    rec["ratio_solve"] = rec["screened_seconds"] / t_plain[P]
                    append_jsonl(metrics, rec)
                    print(
                        f"[{time.perf_counter() - t_start:7.1f}s] {point['params']} seed {seed} "
                        f"auto {rule['name']} P {P}: k {rec['k_chosen']} "
                        f"rhs {rec['ratio_rhs']:.3f} "
                        f"wall {rec['ratio_solve']:.3f} viol {rec['violations']}",
                        flush=True,
                    )
    done_name = f"done_{shard}.json" if shard else "done.json"
    write_json(run_dir / done_name, {"seconds": time.perf_counter() - t_start})
