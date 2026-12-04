"""Task `sensitivity`: how stable is the exact greedy pick when the graph weights are uncertain?

The certificate makes each pick exact for the model as given. If the edge weights are only known
to a few percent, the "exact" winner of a slightly different, equally plausible model may differ.
For every sweep point and seed:

1. Clean path: exact (direct) greedy picks for `greedy_steps` steps on the model as built.
2. For each jitter level j and draw d: W' = W * U(1 - j, 1 + j) per undirected edge, applied as
   A' = A + L(W' - W) (the prior's tau I and the observation diagonal are unchanged).
   - same-state: at every clean-path state, the exact pick of the perturbed model, its rank and
     relative regret under the clean model (what acting on the wrong model costs), and the clean
     pick's regret under the perturbed model;
   - own path: the perturbed model's own greedy path; agreement with the clean path.

Rows go to metrics[_<shard>].jsonl, one block per (point, seed) so resume never sees half a point.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from src.acquisition.selectors import select_direct
from src.experiments.acquire import sweep_points
from src.gp.model import GraphGPProblem, build_problem, laplacian
from src.graphs.build import jitter_weights
from src.utils.io import append_jsonl, seed_everything, write_json


def weights_from_precision(A: sp.csr_matrix) -> sp.csr_matrix:
    """Edge weights W = -offdiag(A): A = L(W) + diagonal terms, L(W) = D - W."""
    off = (A - sp.diags(A.diagonal())).tocsr()  # (n, n), = -W
    off.eliminate_zeros()
    return (-off).tocsr()


def perturbation(A: sp.csr_matrix, jitter: float, rng: np.random.Generator) -> sp.csr_matrix:
    """L(W' - W) for W' = jittered W: the term to add to every posterior precision on the path."""
    W = weights_from_precision(A)
    return laplacian(jitter_weights(W, jitter, rng) - W)  # (n, n)


def _with_A(prob: GraphGPProblem, A: sp.csr_matrix) -> GraphGPProblem:
    # lam_floor stays tau: L(W') is PSD for W' >= 0, so lambda_min(A') >= tau still holds.
    return GraphGPProblem(
        A.tocsr(),
        prob.candidates,
        prob.targets,
        prob.sigma2,
        prob.lam_floor,
        prob.observed,
        prob.coords,
    )


def _rel_regret(g: np.ndarray, cand: np.ndarray, node: int) -> tuple[float, int]:
    """Relative regret and rank (0 = best) of `node` under exact scores g over cand."""
    gc = g[np.flatnonzero(cand == node)[0]]
    return float((g.max() - gc) / g.max()), int(np.sum(g > gc))


def clean_path(prob: GraphGPProblem, dcfg: dict[str, Any], steps: int) -> list[dict[str, Any]]:
    """Exact greedy states: problem, scores, pick, relative top-two gap per step."""
    out = []
    for _ in range(steps):
        sel, g = select_direct(prob, dcfg)
        top = np.sort(g)[::-1]
        gap = float((top[0] - top[1]) / top[0]) if g.size > 1 else float("inf")
        out.append({"prob": prob, "g": g, "pick": sel.chosen, "rel_gap": gap})
        prob = prob.observe(sel.chosen)
    return out


def _completed(metrics: Path) -> set[tuple[int, int]]:
    if not metrics.exists():
        return set()
    with metrics.open() as f:
        return {(r["point"], r["seed"]) for r in map(json.loads, f) if r.get("kind") == "clean"}


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    shard = cfg["output"].get("shard")
    metrics = run_dir / (f"metrics_{shard}.jsonl" if shard else "metrics.jsonl")
    done = _completed(metrics)
    steps = int(cfg.get("greedy_steps", 5))
    noise = cfg["noise"]
    jitters = [float(j) for j in noise["jitter"]]
    draws = int(noise["draws"])
    dcfg = cfg["direct"]
    t_start = time.perf_counter()
    for pi, point in enumerate(sweep_points(cfg)):
        for seed in (int(s) for s in cfg["seeds"]):
            if (pi, seed) in done:
                print(f"skip point {pi} seed {seed}", flush=True)
                continue
            prob0 = build_problem(point["problem"], seed_everything(seed))
            base = {"point": pi, **point["params"], "seed": seed, "n": prob0.n}
            path = clean_path(prob0, dcfg, steps)
            block = [
                {**base, "kind": "clean", "step": k, "pick": s["pick"], "rel_gap": s["rel_gap"]}
                for k, s in enumerate(path)
            ]
            for ji, j in enumerate(jitters):
                for d in range(draws):
                    # Noise stream independent of the problem's: (seed, level, draw).
                    dA = perturbation(prob0.A, j, np.random.default_rng([seed, ji, d]))
                    row = {**base, "jitter": j, "draw": d}
                    for k, s in enumerate(path):  # same state, perturbed model
                        pert = _with_A(s["prob"], s["prob"].A + dA)
                        sel, gp = select_direct(pert, dcfg)
                        loss, rank = _rel_regret(s["g"], s["prob"].candidates, sel.chosen)
                        clean_loss, _ = _rel_regret(gp, s["prob"].candidates, s["pick"])
                        block.append(
                            {
                                **row,
                                "kind": "same_state",
                                "step": k,
                                "pick": sel.chosen,
                                "flip": sel.chosen != s["pick"],
                                "rel_regret_clean": loss,
                                "rank_clean": rank,
                                "clean_pick_rel_regret": clean_loss,
                                "rel_gap_clean": s["rel_gap"],
                            }
                        )
                    own = clean_path(_with_A(prob0, prob0.A + dA), dcfg, steps)
                    same = [o["pick"] == s["pick"] for o, s in zip(own, path, strict=True)]
                    first = same.index(False) if False in same else steps
                    block.append(
                        {
                            **row,
                            "kind": "own_path",
                            "n_same": int(sum(same)),
                            "first_divergence": first,
                            "identical": first == steps,
                            "same_set": {o["pick"] for o in own} == {s["pick"] for s in path},
                        }
                    )
            for r in block:
                append_jsonl(metrics, r)
            print(
                f"[{time.perf_counter() - t_start:7.1f}s] point {pi} {point['params']} "
                f"seed {seed} done",
                flush=True,
            )
    write_json(
        run_dir / (f"done_{shard}.json" if shard else "done.json"),
        {"seconds": time.perf_counter() - t_start},
    )
