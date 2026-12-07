"""Task `block_cg`: coupled block PCG vs batched independent PCG on cold-step columns (idea 057).

For each seed and each problem in `problems` (graph + gp overrides of `problem`), builds the
cold greedy step's A and solves A X = E_C (one unit column per candidate, the solves every score
needs) to `rtol` per column, with each preconditioner in `preconds`:
- `independent`: the project's BlockPCG over all candidates at once (columns retire on convergence);
- `coupled_b<s>`: coupled breakdown-free block PCG on consecutive groups of s candidates.
Records sparse matvecs (column equivalents), preconditioner applies, wall, iterations and the
true relative residuals. Scope: this measures the solve work behind the scores, not the full
certified elimination (which stops most columns early); the comparison is like for like.
Writes metrics_<shard>.jsonl in the run dir.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.gp.model import build_problem
from src.solvers.block_cg import coupled_block_pcg, independent_pcg
from src.solvers.pcg import WorkCounter
from src.solvers.preconditioners import build_preconditioner
from src.utils.io import append_jsonl, seed_everything, write_json


def _record(name: str, width: int, work: WorkCounter, wall: float, info: dict[str, Any]) -> dict:
    ci = np.asarray(info["conv_iter"])
    return {
        "method": name,
        "width": width,
        "matvecs": work.matvecs - work.check_matvecs,  # solve work, excluding the final check
        "precond_applies": work.precond_applies,
        "wall_seconds": wall,
        "iters_max": int(ci.max()),
        "iters_mean": float(ci.mean()),
        "not_converged": int((ci < 0).sum()),
        "true_rel_max": float(np.max(info["true_rel"])),
    }


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    shard = cfg["output"].get("shard")
    metrics = run_dir / (f"metrics_{shard}.jsonl" if shard else "metrics.jsonl")
    rtol, max_iters = float(cfg["rtol"]), int(cfg["max_iters"])
    for seed in cfg["seeds"]:
        for prob in cfg["problems"]:
            pcfg = copy.deepcopy(dict(cfg["problem"]))
            for key in ("graph", "gp"):
                pcfg[key] = {**pcfg[key], **dict(prob.get(key, {}))}
            rng = seed_everything(int(seed))
            problem = build_problem(pcfg, rng)
            A, cand = problem.A, problem.candidates
            n = A.shape[0]
            B = np.zeros((n, cand.size))  # (n, p) unit columns e_c
            B[cand, np.arange(cand.size)] = 1.0
            base = {"seed": int(seed), "problem": prob["name"], "n": n, "n_candidates": cand.size,
                    "tau": float(pcfg["gp"]["tau"])}  # fmt: skip
            for pc in cfg["preconds"]:
                t0 = time.perf_counter()
                M = build_preconditioner(dict(pc), A)
                setup = time.perf_counter() - t0
                runs = [("independent", 0)] + [(f"coupled_b{s}", int(s)) for s in cfg["widths"]]
                for name, width in runs:
                    work = WorkCounter()
                    t0 = time.perf_counter()
                    if width == 0:
                        _, info = independent_pcg(A, B, M, work, rtol, max_iters)
                    else:
                        parts = []
                        for g in range(0, cand.size, width):
                            _, inf = coupled_block_pcg(
                                A, B[:, g : g + width], M, work, rtol, max_iters,
                                float(cfg.get("drop_tol", 1e-10)),
                            )  # fmt: skip
                            parts.append(inf)
                        info = {
                            "conv_iter": np.concatenate([p["conv_iter"] for p in parts]),
                            "true_rel": np.concatenate([p["true_rel"] for p in parts]),
                        }
                    wall = time.perf_counter() - t0
                    label = pc.get("label", pc["kind"])  # label: two configs of one kind
                    rec = {**base, "precond": label, "precond_setup_seconds": setup,
                           **_record(name, width, work, wall, info)}  # fmt: skip
                    append_jsonl(metrics, rec)
                    print(f"seed {seed} {prob['name']} {rec['precond']} {name}: "
                          f"matvecs {rec['matvecs']} wall {wall:.2f}s iters_max {rec['iters_max']} "
                          f"true_rel_max {rec['true_rel_max']:.1e}", flush=True)  # fmt: skip
    write_json(run_dir / (f"done_{shard}.json" if shard else "done.json"), {"ok": True})
