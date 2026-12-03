"""kappa(M^{-1} A) for every distinct preconditioner of a run, on the run's own instances.

Rebuilds the problem of each (sweep point, seed) exactly as `acquire` does (same seed ->
same graph and observations), then records lambda_min, lambda_max, kappa and the CG
iterations-per-decade bound ln(10) / -ln(rho) per preconditioner. Writes
precond_spectrum.json and precond_spectrum.md into the run dir (analysis beside results).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.experiments.acquire import sweep_points
from src.gp.model import build_problem
from src.solvers.preconditioners import build_preconditioner
from src.solvers.spectrum import cg_rate, preconditioned_extremes
from src.utils.io import seed_everything, write_json


def precond_key(p: dict[str, Any]) -> str:
    """Readable, unique label for a preconditioner config, e.g. ssor_w1.5_rcm."""
    if p["kind"] != "ssor":
        return str(p["kind"])
    key = f"ssor_w{float(p.get('omega', 1.0)):g}_{p.get('ordering', 'natural')}"
    if p.get("ordering") == "random":
        key += f"_s{int(p.get('order_seed', 0))}"
    return key


def distinct_preconds(run_cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for m in run_cfg["methods"]:
        if "precond" in m:
            out.setdefault(precond_key(m["precond"]), m["precond"])
    return out


def analyze(run_cfg: dict[str, Any], seeds: list[int]) -> list[dict[str, Any]]:
    rows = []
    preconds = distinct_preconds(run_cfg)
    for pi, point in enumerate(sweep_points(run_cfg)):
        for seed in seeds:
            prob = build_problem(point["problem"], seed_everything(seed))
            for key, pcfg in preconds.items():
                M = build_preconditioner(pcfg, prob.A)
                lo, hi = preconditioned_extremes(prob.A, M.apply)
                kappa = hi / lo
                rows.append({
                    "point": pi, **point["params"], "seed": seed, "n": prob.n,
                    "precond": key, "lam_min": lo, "lam_max": hi, "kappa": kappa,
                    "bound_iters_per_decade": math.log(10.0) / -math.log(cg_rate(kappa)),
                })  # fmt: skip
                print(f"point {pi} seed {seed} {key}: kappa {kappa:.3g}", flush=True)
    return rows


def to_markdown(rows: list[dict[str, Any]], name: str) -> str:
    groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["point"], r["precond"])].append(r)
    lines = [
        f"# Preconditioned spectrum: {name}",
        "",
        "| point | params | precond | kappa mean | kappa min-max | bound iters/decade |",
        "|---|---|---|---|---|---|",
    ]
    for (pi, key), rs in sorted(groups.items()):
        params = {k: v for k, v in rs[0].items() if k.startswith(("gp.", "graph.", "problem."))}
        k = np.array([r["kappa"] for r in rs])
        it = np.mean([r["bound_iters_per_decade"] for r in rs])
        lines.append(
            f"| {pi} | {params} | {key} | {k.mean():.3g} | {k.min():.3g}-{k.max():.3g} | {it:.1f} |"
        )
    return "\n".join(lines) + "\n"


def run(cfg: dict[str, Any], run_dir: Path | None) -> None:
    del run_dir  # analysis task: writes into the analysed run dir
    target = Path(cfg["run_dir"])
    run_cfg = json.loads((target / "cfg.json").read_text())
    seeds = [int(s) for s in (cfg.get("seeds") or run_cfg["seeds"])]
    rows = analyze(run_cfg, seeds)
    write_json(target / "precond_spectrum.json", rows)
    (target / "precond_spectrum.md").write_text(to_markdown(rows, target.name))
    print(f"wrote {target / 'precond_spectrum.md'}", flush=True)
