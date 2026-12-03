"""Task `frontier`: work vs worst-case regret frontier across selection methods.

Per run dir and sweep group, for every method:
  - paired geo-mean work ratio against a reference method (same instances),
  - wrong-pick rate, mean and max relative regret on the shared (reference-path) states,
  - for certified eps methods: the guarantee check. The stop rule max_i h_i - l_b <=
    eps_abs + eps_rel l_b gives g* - g_b <= eps_abs + eps_rel g_b, i.e. in relative terms
    rel_regret <= (eps_rel + eps_abs / g_b) / (1 + eps_rel) <= eps_rel + eps_abs / g_b.
    Any violation beyond `check_slack` is a bug (or rounding) and is counted,
  - own-path final relative shortfall (V_ref - V_method) / V_ref after the last step, and the
    same guarantee check on every own-path step (own_rel_regret vs the step's status), if
    paths*.jsonl exist (greedy_mode: own_path),
  - the number of picks that hit the iteration cap (no guarantee; inflates eps savings).
Writes frontier.{md,json,pdf} into each run dir.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.analysis.compare import geo_mean_ci, paired_ratios  # noqa: E402
from src.analysis.paths import dedupe  # noqa: E402
from src.analysis.summarize import load_records  # noqa: E402
from src.utils.io import write_json  # noqa: E402


def eps_bound(rec: dict[str, Any], mcfg: dict[str, Any]) -> float:
    """Guaranteed relative-regret bound of an eps-certified pick (inf for other methods)."""
    return status_bound(rec["status"], rec["regret"], rec["rel_regret"], mcfg)


def status_bound(status: str, regret: float, rel_regret: float, mcfg: dict[str, Any]) -> float:
    """Relative-regret bound implied by a selector status (inf when there is none)."""
    if mcfg.get("type") != "adaptive":
        return float("inf")
    if status == "certified":
        return 0.0
    if status != "eps_certified":
        return float("inf")  # cap: no guarantee
    eps_rel, eps_abs = float(mcfg["eps_rel"]), float(mcfg["eps_abs"])
    if eps_abs == 0.0:
        return eps_rel
    g_star = regret / rel_regret if rel_regret > 0 else np.inf
    g_b = g_star - regret
    return eps_rel + eps_abs / g_b if g_b > 0 else float("inf")


def path_violations(p: dict[str, Any], mcfg: dict[str, Any], slack: float) -> int:
    """Own-path steps whose own-state rel regret exceeds the bound of that step's status.
    Uses eps_abs = 0 configs only (the absolute part needs g_b, not stored per step)."""
    if mcfg.get("type") != "adaptive" or "own_rel_regret" not in p:
        return 0
    if float(mcfg["eps_abs"]) != 0.0:
        raise ValueError("own-path guarantee check supports eps_abs = 0 only")
    return sum(
        int(rr > status_bound(st, 0.0, rr, mcfg) + slack)
        for st, rr in zip(p["status"], p["own_rel_regret"], strict=True)
    )


def _nan_to_none(x: float) -> float | None:
    return None if x != x else x  # valid JSON: no bare NaN


def method_rows(
    records: list[dict[str, Any]],
    paths: list[dict[str, Any]],
    methods: list[dict[str, Any]],
    group_keys: list[str],
    ref: str,
    slack: float,
    n_boot: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """One row per (group, method); group key None pools every sweep point (listed first)."""
    by_group: dict[tuple | None, list[dict[str, Any]]] = defaultdict(list)
    path_group: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_group[None].append(r)
        if group_keys:
            by_group[tuple(r.get(k) for k in group_keys)].append(r)
    for p in paths:
        path_group[(None, p["method"])].append(p)
        if group_keys:
            path_group[(tuple(p.get(k) for k in group_keys), p["method"])].append(p)
    rows = []
    for gkey in [None, *sorted((k for k in by_group if k is not None), key=str)]:
        recs = by_group[gkey]
        for mcfg in methods:
            name = mcfg["name"]
            mine = [r for r in recs if r["method"] == name]
            if not mine:
                continue
            ratios = [x[0] for v in paired_ratios(recs, name, ref, "work_equiv", []).values()
                      for x in v]  # fmt: skip
            gm, lo, hi = geo_mean_ci(np.array(ratios), n_boot, rng) if ratios else (np.nan,) * 3
            rel = np.array([r["rel_regret"] for r in mine])
            bounds = np.array([eps_bound(r, mcfg) for r in mine])
            pg = path_group.get((gkey, name), [])
            shortfall = np.array([p["shortfall"][-1] / p["ref_cum_values"][-1] for p in pg])
            rows.append({
                "group": "all" if gkey is None else dict(zip(group_keys, gkey, strict=True)),
                "method": name, "type": mcfg["type"], "n": len(mine),
                "work_ratio": gm, "work_ci95": [lo, hi],
                "wrong_rate": float(np.mean(rel > slack)),
                "rel_regret_mean": float(rel.mean()), "rel_regret_max": float(rel.max()),
                "status_counts": {s: sum(r["status"] == s for r in mine)
                                  for s in sorted({r["status"] for r in mine})},
                "n_capped": sum(r["status"].startswith("cap") for r in mine),
                "bound_violations": int(np.sum(rel > bounds + slack)),
                "path_n": int(shortfall.size),
                "path_bound_violations": sum(path_violations(p, mcfg, slack) for p in pg),
                "path_shortfall_mean": float(shortfall.mean()) if shortfall.size else np.nan,
                "path_shortfall_max": float(shortfall.max()) if shortfall.size else np.nan,
            })  # fmt: skip
    return rows


def plot_frontier(rows: list[dict[str, Any]], ref: str, floor: float, out: Path) -> None:
    """Work ratio vs max relative regret (pooled over the run), one marker per method."""
    pooled = [r for r in rows if r["group"] == "all"]
    style = {"adaptive": ("o", "#1f5fa8"), "uniform_pcg": ("s", "#c8642a"),
             "fixed_budget": ("^", "#5a8f3c")}  # fmt: skip
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for kind, (marker, color) in style.items():
        pts = [r for r in pooled if r["type"] == kind]
        if not pts:
            continue
        x = [r["work_ratio"] for r in pts]
        y = [max(r["rel_regret_max"], floor) for r in pts]
        ax.plot(x, y, marker=marker, color=color, ls="-", lw=0.8, label=kind)
        for r, xi, yi in zip(pts, x, y, strict=True):
            ax.annotate(r["method"], (xi, yi), fontsize=6, xytext=(3, 2),
                        textcoords="offset points")  # fmt: skip
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"work / {ref} (paired geo-mean)")
    ax.set_ylabel(f"max relative regret (floor {floor:g})")
    ax.grid(True, which="major", lw=0.3, alpha=0.5)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _fmt_group(g: Any) -> str:
    return "all" if g == "all" else ", ".join(f"{k}={v}" for k, v in g.items())


def run(cfg: dict[str, Any], run_dir: Path | None) -> None:
    ref = cfg["reference"]
    slack, floor = float(cfg.get("check_slack", 1e-12)), float(cfg.get("plot_floor", 1e-16))
    rng = np.random.default_rng(int(cfg.get("seed", 3407)))
    n_boot = int(cfg.get("n_boot", 2000))
    for rd in map(Path, cfg["run_dirs"]):
        run_cfg = json.loads((rd / "cfg.json").read_text())
        group_keys = list((run_cfg.get("sweep") or {}).keys())
        records = load_records(rd)
        paths = dedupe(load_records(rd, "paths*.jsonl"))
        rows = method_rows(records, paths, run_cfg["methods"], group_keys, ref, slack, n_boot,
                           rng)  # fmt: skip
        clean = [{k: (_nan_to_none(v) if isinstance(v, float) else v) for k, v in r.items()}
                 for r in rows]  # fmt: skip
        write_json(rd / "frontier.json", {"reference": ref, "check_slack": slack, "rows": clean})
        head = ["group", "method", "n", f"work/{ref}", "95% CI", "wrong", "mean rel regret",
                "max rel regret", "capped", "bound viol. (shared/path)", "path shortfall mean",
                "max"]  # fmt: skip
        lines = [f"# Work vs regret frontier ({rd.name})", "",
                 "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]  # fmt: skip
        for r in rows:
            viol = ("-" if r["type"] != "adaptive"
                    else f"{r['bound_violations']}/{r['path_bound_violations']}")  # fmt: skip
            lines.append(
                f"| {_fmt_group(r['group'])} | {r['method']} | {r['n']} | {r['work_ratio']:.3f}"
                f" | [{r['work_ci95'][0]:.3f}, {r['work_ci95'][1]:.3f}] | {r['wrong_rate']:.3f}"
                f" | {r['rel_regret_mean']:.2e} | {r['rel_regret_max']:.2e}"
                f" | {r['n_capped']} | {viol}"
                f" | {r['path_shortfall_mean']:.2e} | {r['path_shortfall_max']:.2e} |"
            )
        (rd / "frontier.md").write_text("\n".join(lines) + "\n")
        plot_frontier(rows, ref, floor, rd / "frontier.pdf")
        print("\n".join(lines))
