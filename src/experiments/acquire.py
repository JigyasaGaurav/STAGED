"""Task `acquire`: compare selection methods on greedy steps over a sweep of problems.

For every sweep point and seed, the direct LU solve gives exact scores. Every method
then picks on the same posterior. After each step the reference winner is added to the
observed set, so all methods face identical states at every step. This isolates
per-step decision error from compounding path differences.

With `greedy_mode: own_path` each method additionally runs its own greedy path (it observes
its own picks). The exact value of every pick on that path is recorded in
`paths[_<shard>].jsonl`, so compounding of per-step errors can be measured against the
exact greedy path. Path records are written before the metrics block; the metrics block
stays the completion marker, and analysis keeps the last path record per key.
"""

from __future__ import annotations

import copy
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.acquisition.selectors import SELECTORS, select_direct
from src.gp.model import GraphGPProblem, build_problem
from src.solvers.spectrum import condition_numbers
from src.utils.io import append_jsonl, seed_everything, write_json


def _completed(metrics: Path) -> set[tuple[int, int]]:
    """(point, seed) pairs already written. Points are written in one block at the end,
    so a crash mid-point leaves nothing behind for it and the point simply reruns."""
    if not metrics.exists():
        return set()
    with metrics.open() as f:
        return {(r["point"], r["seed"]) for r in map(json.loads, f) if r.get("step") == 0}


def _set(d: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d[k]
    d[keys[-1]] = value


def sweep_points(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Cartesian product over `sweep: {dotted.key: [values]}` applied to `problem`."""
    sweep = cfg.get("sweep") or {}
    keys = list(sweep)
    points = []
    for values in itertools.product(*(sweep[k] for k in keys)):
        p = copy.deepcopy(cfg["problem"])
        for k, v in zip(keys, values, strict=True):
            _set(p, k, v)
        points.append({"params": dict(zip(keys, values, strict=True)), "problem": p})
    return points


def _score_stats(g: np.ndarray, cand: np.ndarray, chosen: int) -> dict[str, float]:
    order = np.sort(g)[::-1]
    gc = g[np.flatnonzero(cand == chosen)[0]]
    return {
        "regret": float(order[0] - gc),
        "rel_regret": float((order[0] - gc) / order[0]),
        "chosen_rank": int(np.sum(g > gc)),
        "is_best": bool(gc >= order[0]),
        "true_gap": float(order[0] - order[1]) if g.size > 1 else float("inf"),
        "true_rel_gap": float((order[0] - order[1]) / order[0]) if g.size > 1 else float("inf"),
    }


def own_paths(
    prob0: GraphGPProblem,
    cfg: dict[str, Any],
    n_steps: int,
    base: dict[str, Any],
    ref_values: list[float],
) -> list[dict[str, Any]]:
    """Each method follows its own picks for n_steps; exact value of every pick.

    Per step it also records the selector status and the best exact score in the method's
    own state (one multi-column LU solve), so a wrong pick at step t (own-state regret > 0)
    can be told apart from value lost to an earlier divergence.
    """
    ref_cum = np.cumsum(ref_values)
    out = []
    for mcfg in cfg["methods"]:
        prob, values, own_best, status, picks, work = prob0, [], [], [], [], 0.0
        for _ in range(n_steps):
            sel = SELECTORS[mcfg["type"]](prob, mcfg)
            _, g = select_direct(prob, cfg["direct"])  # exact scores in the method's own state
            values.append(float(g[np.flatnonzero(prob.candidates == sel.chosen)[0]]))
            own_best.append(float(g.max()))
            status.append(sel.status)
            picks.append(int(sel.chosen))
            work += float(sel.work.get("work_equiv", 0.0))
            prob = prob.observe(sel.chosen)
        cum = np.cumsum(values)
        out.append({
            **base, "method": mcfg["name"], "picks": picks, "status": status,
            "values": values, "own_best": own_best,
            "own_rel_regret": [(b - v) / b for b, v in zip(own_best, values, strict=True)],
            "cum_values": cum.tolist(), "ref_cum_values": ref_cum.tolist(),
            "shortfall": (ref_cum - cum).tolist(),  # absolute: no dilution by growing V_ref
            "rel_path_regret": ((ref_cum - cum) / ref_cum).tolist(),
            "path_work_equiv": work,
        })  # fmt: skip
    return out


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    shard = cfg["output"].get("shard")
    metrics = run_dir / (f"metrics_{shard}.jsonl" if shard else "metrics.jsonl")
    paths = run_dir / (f"paths_{shard}.jsonl" if shard else "paths.jsonl")
    mode = cfg.get("greedy_mode", "shared")
    if mode not in ("shared", "own_path"):
        raise ValueError(f"unknown greedy_mode: {mode}")
    done = _completed(metrics)
    seeds = [int(s) for s in cfg["seeds"]]
    n_steps = int(cfg.get("greedy_steps", 1))
    points = sweep_points(cfg)
    t_start = time.perf_counter()
    for pi, point in enumerate(points):
        for seed in seeds:
            if (pi, seed) in done:
                print(f"skip point {pi} seed {seed} (already in {metrics.name})", flush=True)
                continue
            rng = seed_everything(seed)
            block: list[dict[str, Any]] = []
            prob = build_problem(point["problem"], rng)
            base = {
                "point": pi, **point["params"], "seed": seed, "n": prob.n,
                "n_candidates": int(prob.candidates.size), "n_targets": int(prob.targets.size),
                "nnz": int(prob.A.nnz),
            }  # fmt: skip
            if cfg.get("record_spectrum", False):
                base.update(condition_numbers(prob.A))
            prob0, ref_values = prob, []
            for step in range(n_steps):
                ref, g = select_direct(prob, cfg["direct"])
                ref_values.append(float(g.max()))
                rec = {**base, "step": step, "n_candidates": int(prob.candidates.size)}
                block.append(
                    {**rec, **ref.as_record(), **_score_stats(g, prob.candidates, ref.chosen)}
                )
                for mcfg in cfg["methods"]:
                    sel = SELECTORS[mcfg["type"]](prob, mcfg)
                    out = sel.as_record()
                    if not cfg.get("save_traces", False):
                        out.pop("trace", None)
                    block.append({**rec, **out, **_score_stats(g, prob.candidates, sel.chosen)})
                prob = prob.observe(ref.chosen)
            if mode == "own_path":
                for r in own_paths(prob0, cfg, n_steps, base, ref_values):
                    append_jsonl(paths, r)
            for r in block:  # one block per (point, seed): resume never sees half a point
                append_jsonl(metrics, r)
            print(
                f"[{time.perf_counter() - t_start:7.1f}s] point {pi + 1}/{len(points)} "
                f"{point['params']} seed {seed} done",
                flush=True,
            )
    done_name = f"done_{shard}.json" if shard else "done.json"
    write_json(run_dir / done_name, {"seconds": time.perf_counter() - t_start})
