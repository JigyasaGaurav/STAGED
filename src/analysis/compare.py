"""Task `compare`: paired method-vs-method work ratios on identical instances.

For each (sweep point, seed, step) both methods solved the same posterior, so their work
ratio is a paired observation. Reports the geometric mean ratio per group with a bootstrap
95% interval over instances, plus certification and correctness rates. Writes
compare_<a>_vs_<b>.md/.json into the run dir (next to the metrics).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.flops import add_flops
from src.analysis.summarize import load_records
from src.utils.io import write_json


def sum_over_steps(records: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    """One record per (point, seed, method) for a whole greedy batch: metric summed over
    steps; status "certified" only if every step certified; is_best only if every step was.
    Other fields (sweep keys) come from the step-0 record. step is set to -1."""
    by: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by[(r["point"], r["seed"], r["method"])].append(r)
    out = []
    for rs in by.values():
        rs = sorted(rs, key=lambda r: r["step"])
        agg = dict(rs[0])
        agg.update(
            step=-1,
            **{metric: float(sum(r[metric] for r in rs))},
            status="certified" if all(r["status"] == "certified" for r in rs) else rs[-1]["status"],
            is_best=all(r["is_best"] for r in rs),
            n_steps=len(rs),
        )
        out.append(agg)
    return out


def paired_ratios(
    records: list[dict[str, Any]], a: str, b: str, metric: str, group_keys: list[str]
) -> dict[tuple, list[tuple[float, dict[str, Any], dict[str, Any]]]]:
    """Group -> list of (metric_a / metric_b, rec_a, rec_b) over shared instances."""
    by_inst: dict[tuple, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        if r["method"] in (a, b):
            by_inst[(r["point"], r["seed"], r["step"])][r["method"]] = r
    groups: dict[tuple, list] = defaultdict(list)
    for pair in by_inst.values():
        if a in pair and b in pair and pair[b][metric] > 0:
            ra, rb = pair[a], pair[b]
            groups[tuple(ra.get(k) for k in group_keys)].append((ra[metric] / rb[metric], ra, rb))
    return groups


def geo_mean_ci(
    ratios: np.ndarray, n_boot: int, rng: np.random.Generator
) -> tuple[float, float, float]:
    logs = np.log(ratios)
    boot = rng.choice(logs, size=(n_boot, logs.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(np.exp(logs.mean())), float(np.exp(lo)), float(np.exp(hi))


def run(cfg: dict[str, Any], run_dir: Path | None) -> None:
    run_dirs = [Path(d) for d in cfg["run_dirs"]]
    a, b, metric = cfg["method_a"], cfg["method_b"], cfg.get("metric", "work_equiv")
    rng = np.random.default_rng(int(cfg.get("seed", 3407)))
    n_boot = int(cfg.get("n_boot", 2000))
    steps = None if cfg.get("steps") is None else {int(s) for s in cfg["steps"]}
    for rd in run_dirs:
        run_cfg = json.loads((rd / "cfg.json").read_text())
        group_keys = list((run_cfg.get("sweep") or {}).keys())
        records = load_records(rd)
        if steps is not None:  # e.g. [0]: the cold first step only
            records = [r for r in records if r["step"] in steps]
        if metric == "flops":  # derived per-step estimate (src/analysis/flops.py)
            records = add_flops(records, float(cfg.get("vec_flops", 11.0)))
        if cfg.get("sum_steps", False):  # compare whole greedy batches, not single steps
            records = sum_over_steps(records, metric)
        groups = paired_ratios(records, a, b, metric, group_keys)
        rows, all_ratios = [], []
        for key in sorted(groups, key=str):
            items = groups[key]
            ratios = np.array([x[0] for x in items])
            all_ratios.extend(ratios.tolist())
            gm, lo, hi = geo_mean_ci(ratios, n_boot, rng)
            rows.append({
                **dict(zip(group_keys, key, strict=True)), "n": len(items),
                "geo_mean_ratio": gm, "ci95": [lo, hi], "median_ratio": float(np.median(ratios)),
                "a_certified": float(np.mean([x[1]["status"] == "certified" for x in items])),
                "a_best": float(np.mean([x[1]["is_best"] for x in items])),
                "b_best": float(np.mean([x[2]["is_best"] for x in items])),
            })  # fmt: skip
        gm, lo, hi = geo_mean_ci(np.array(all_ratios), n_boot, rng)
        overall = {"n": len(all_ratios), "geo_mean_ratio": gm, "ci95": [lo, hi]}
        suffix = "" if metric == "work_equiv" else f"_{metric}"  # default name kept for old runs
        suffix += "_batch" if cfg.get("sum_steps", False) else ""
        suffix += "" if steps is None else "_step" + "-".join(map(str, sorted(steps)))
        name = f"compare_{a}_vs_{b}{suffix}"
        write_json(rd / f"{name}.json", {"a": a, "b": b, "metric": metric, "overall": overall,
                                         "groups": rows})  # fmt: skip
        head = [
            *group_keys,
            "n",
            f"{metric} ratio {a}/{b} (geo-mean)",
            "95% CI",
            "median",
            "a cert",
            "a best",
        ]
        lines = [f"# {a} vs {b} ({rd.name})", "", "| " + " | ".join(head) + " |",
                 "|" + "---|" * len(head)]  # fmt: skip
        for r in rows:
            lines.append(
                "| "
                + " | ".join(str(r[k]) for k in group_keys)
                + f" | {r['n']} | {r['geo_mean_ratio']:.3f}"
                + f" | [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] | {r['median_ratio']:.3f}"
                + f" | {r['a_certified']:.2f} | {r['a_best']:.2f} |"
            )
        lines.append(f"\nOverall: n={overall['n']}, geo-mean ratio {gm:.3f} [{lo:.3f}, {hi:.3f}]")
        (rd / f"{name}.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
