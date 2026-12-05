"""Task `acquire`: compare selection methods on greedy steps over a sweep of problems.

For every sweep point and seed, the direct LU solve gives exact scores. Every method
then picks on the same posterior. After each step the reference winner is added to the
observed set, so all methods face identical states at every step. This isolates
per-step decision error from compounding path differences.

At large n the per-step direct referee dominates the run time; `direct.steps` restricts
it to chosen steps and takes exact scores from an exact Woodbury method in between
(see `_referee_plan`).
"""

from __future__ import annotations

import copy
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.acquisition.registry import make_selector
from src.acquisition.selectors import select_direct
from src.gp.model import build_problem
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


def _referee_plan(cfg: dict[str, Any]) -> tuple[set[int] | None, int | None]:
    """Which greedy steps get a fresh direct referee, and which exact method stands in otherwise.

    `direct.steps: null` (default) runs the fresh factor-and-solve referee at every step.
    A list runs it only on those steps; the other steps take their exact scores from
    `direct.fallback`, an exact stateful method in `methods` (e.g. woodbury_direct), whose
    scores are checked against the fresh referee on every listed step (`ref_check_max_rel`).
    """
    d = cfg["direct"]
    fb_name = d.get("fallback")
    names = [m["name"] for m in cfg["methods"]]
    fallback = None
    if fb_name is not None:
        kind = cfg["methods"][names.index(fb_name)]["type"] if fb_name in names else None
        if kind not in ("woodbury_direct", "woodbury_compressed"):
            raise ValueError(f"direct.fallback={fb_name!r} must name a woodbury method")
        fallback = names.index(fb_name)
    steps = d.get("steps")
    if steps is None:
        return None, fallback
    if fallback is None:
        raise ValueError("direct.steps needs direct.fallback for the steps it skips")
    return {int(s) for s in steps}, fallback


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    shard = cfg["output"].get("shard")
    metrics = run_dir / (f"metrics_{shard}.jsonl" if shard else "metrics.jsonl")
    done = _completed(metrics)
    seeds = [int(s) for s in cfg["seeds"]]
    n_steps = int(cfg.get("greedy_steps", 1))
    points = sweep_points(cfg)
    ref_steps, fallback = _referee_plan(cfg)
    t_start = time.perf_counter()
    for pi, point in enumerate(points):
        for seed in seeds:
            if (pi, seed) in done:
                print(f"skip point {pi} seed {seed} (already in {metrics.name})", flush=True)
                continue
            rng = seed_everything(seed)
            block: list[dict[str, Any]] = []
            prob = build_problem(point["problem"], rng)
            selectors = [make_selector(m) for m in cfg["methods"]]  # fresh state per run
            base = {
                "point": pi, **point["params"], "seed": seed, "n": prob.n,
                "n_candidates": int(prob.candidates.size), "n_targets": int(prob.targets.size),
                "nnz": int(prob.A.nnz),
            }  # fmt: skip
            for step in range(n_steps):
                rec = {**base, "step": step, "n_candidates": int(prob.candidates.size)}
                fresh = ref_steps is None or step in ref_steps
                ref, g = select_direct(prob, cfg["direct"]) if fresh else (None, None)
                outs = []
                for mcfg, select in zip(cfg["methods"], selectors, strict=True):
                    out = select(prob, mcfg).as_record()
                    if not cfg.get("save_traces", False):
                        out.pop("trace", None)
                    outs.append(out)
                g_fb = None if fallback is None else selectors[fallback].last_scores
                if fresh:
                    row = {**rec, **ref.as_record(), "ref_source": "direct"}
                    if g_fb is not None:  # drift of rank-1-updated exact scores vs a fresh solve
                        drift = np.max(np.abs(g_fb - g)) / np.max(np.abs(g))
                        row["ref_check_max_rel"] = float(drift)
                else:
                    g = g_fb
                ref_chosen = int(prob.candidates[np.argmax(g)])
                if fresh:
                    block.append({**row, **_score_stats(g, prob.candidates, ref_chosen)})
                src = "direct" if fresh else cfg["methods"][fallback]["name"]
                for out in outs:
                    block.append(
                        {**rec, **out, "ref_source": src,
                         **_score_stats(g, prob.candidates, out["chosen"])}
                    )  # fmt: skip
                prob = prob.observe(ref_chosen)
            for r in block:  # one block per (point, seed): resume never sees half a point
                append_jsonl(metrics, r)
            print(
                f"[{time.perf_counter() - t_start:7.1f}s] point {pi + 1}/{len(points)} "
                f"{point['params']} seed {seed} done",
                flush=True,
            )
    done_name = f"done_{shard}.json" if shard else "done.json"
    write_json(run_dir / done_name, {"seconds": time.perf_counter() - t_start})
