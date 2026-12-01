"""Task `gap_analysis`: how decision quality and certified work depend on the top-2 gap.

For every run in a near-tie sweep it bins instances by the true relative gap
(g_1 - g_2) / g_1 (one bin per decade, plus a `tie` bin below `tie_below`) and reports per
method the exact-winner rate, certification rate and median work. For each adaptive
method it fits, per group of the remaining sweep keys,

    iters_max ~ a + b * log10(1 / gap)          (certified instances, lo <= gap <= fit_range[1])

with lo = max(fit_range[0], eps_floor_factor * eps_rel) per method, so instances that stopped
on the eps rule (not on a separated pair) cannot bias the slope. Slope CIs come from a
cluster bootstrap over seeds: every jitter level reuses a seed's uniform draws, so rows that
share a seed are correlated. b is compared with the CG bound's iterations per decade,
ln(10) / -ln(rho(kappa)), when the run recorded kappa (`record_spectrum: true`); that is a
worst-case upper bound on the slope, not a prediction. Outputs <out_name>.{md,json,pdf}
(default gap_analysis). `steps` picks which greedy steps are pooled (default [0]).
"""

from __future__ import annotations

import json
import math
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.analysis.summarize import load_records  # noqa: E402
from src.solvers.spectrum import cg_rate  # noqa: E402
from src.utils.io import write_json  # noqa: E402


def gap_bin(gap: float, tie_below: float) -> str:
    """Half-open decade [1e-k, 1e-k+1) of the relative gap; `tie` below tie_below.
    Non-finite gaps (single candidate: inf; failed scores: nan) go to `nonfinite`."""
    if not math.isfinite(gap):
        return "nonfinite"
    if gap < tie_below:
        return "tie"
    return f"1e{math.floor(math.log10(gap))}"


def _bin_order(label: str) -> float:
    if label == "tie":
        return -math.inf
    if label == "nonfinite":
        return math.inf
    return float(label[2:])


def linear_fit(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Least-squares y = a + b x with R^2. x, y: (k,)."""
    X = np.stack([np.ones_like(x), x], axis=1)  # (k, 2)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((resid**2).sum()) / ss_tot if ss_tot > 0 else float("nan")
    return {"intercept": float(coef[0]), "slope": float(coef[1]), "r2": r2, "n": int(x.size)}


def bootstrap_slope(
    x: np.ndarray, y: np.ndarray, clusters: np.ndarray, n_boot: int, rng: np.random.Generator
) -> tuple[float, float]:
    """95% percentile CI of the slope, resampling whole clusters (seeds). x, y, clusters: (k,)."""
    ids = np.unique(clusters)
    members = [np.flatnonzero(clusters == c) for c in ids]
    slopes = []
    for pick in rng.integers(0, ids.size, size=(n_boot, ids.size)):  # (B, n_clusters)
        i = np.concatenate([members[c] for c in pick])
        if np.ptp(x[i]) > 0:
            slopes.append(linear_fit(x[i], y[i])["slope"])
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    return float(lo), float(hi)


def _fit_rng(seed: int, *key: Any) -> np.random.Generator:
    """Independent stream per (method, group, metric): CIs do not depend on method order."""
    return np.random.default_rng([seed, zlib.crc32(repr(key).encode())])


def bound_iters_per_decade(kappa: float) -> float:
    rho = cg_rate(kappa)
    return 0.0 if rho == 0.0 else math.log(10.0) / -math.log(rho)  # kappa = 1: one step


def analyze(
    records: list[dict[str, Any]], run_cfg: dict[str, Any], cfg: dict[str, Any]
) -> dict[str, Any]:
    gap_key = cfg["gap_key"]
    group_keys = [k for k in (run_cfg.get("sweep") or {}) if k != gap_key]
    tie_below = float(cfg.get("tie_below", 1e-12))
    lo_fit, hi_fit = (float(v) for v in cfg.get("fit_range", [1e-9, 1e-1]))
    seed = int(cfg.get("seed", 3407))
    eps_floor = float(cfg.get("eps_floor_factor", 10.0))
    n_boot = int(cfg.get("n_boot", 1000))
    types = {m["name"]: m for m in run_cfg["methods"]}

    cells: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["method"] in types:
            grp = tuple(r.get(k) for k in group_keys)
            cells[(grp, r["method"], gap_bin(r["true_rel_gap"], tie_below))].append(r)

    def cell_order(kv: tuple) -> tuple:
        (grp, method, b), _ = kv
        return (str(grp), method, _bin_order(b))

    table = []
    for (grp, method, b), rs in sorted(cells.items(), key=cell_order):
        table.append({
            **dict(zip(group_keys, grp, strict=True)), "method": method, "gap_bin": b,
            "n": len(rs), "best_rate": float(np.mean([r["is_best"] for r in rs])),
            # `is_best` compares score values, so ties broken by rounding noise count as
            # wrong; the decision is optimal iff its regret is within the tie threshold.
            "opt_rate": float(np.mean([r["rel_regret"] <= tie_below for r in rs])),
            "certified_rate": float(np.mean([r["status"] == "certified" for r in rs])),
            "work_median": float(np.median([r["work_equiv"] for r in rs])),
            "iters_max_median": float(np.median([r.get("iters_max", np.nan) for r in rs])),
            "rel_regret_max": float(np.max([r["rel_regret"] for r in rs])),
        })  # fmt: skip

    fits = []
    for method, mcfg in types.items():
        if mcfg["type"] != "adaptive":
            continue
        lo_m = max(lo_fit, eps_floor * float(mcfg.get("eps_rel", 0.0)))
        by_grp: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        n_dropped: dict[tuple, int] = defaultdict(int)
        for r in records:
            if r["method"] != method or not lo_m <= r["true_rel_gap"] <= hi_fit:
                continue
            grp = tuple(r.get(k) for k in group_keys)
            if r["status"] == "certified":
                by_grp[grp].append(r)
            else:
                n_dropped[grp] += 1
        for grp, rs in sorted(by_grp.items(), key=lambda kv: str(kv[0])):
            if len(rs) < 3:
                continue
            x = np.log10(1.0 / np.array([r["true_rel_gap"] for r in rs]))
            clusters = np.array([r["seed"] for r in rs])
            row = {**dict(zip(group_keys, grp, strict=True)), "method": method,
                   "fit_lo": lo_m, "n_not_certified": n_dropped[grp]}  # fmt: skip
            for metric in ("iters_max", "work_equiv"):
                y = np.array([r[metric] for r in rs], dtype=float)
                f = linear_fit(x, y)
                rng = _fit_rng(seed, method, grp, metric)
                f["slope_ci95"] = list(bootstrap_slope(x, y, clusters, n_boot, rng))
                row[metric] = f
            kname = f"kappa_{mcfg['precond']['kind']}"
            kap = [r[kname] for r in rs if kname in r]
            if kap:
                row["kappa_median"] = float(np.median(kap))
                row["bound_iters_per_decade"] = bound_iters_per_decade(row["kappa_median"])
            fits.append(row)
    return {"group_keys": group_keys, "table": table, "fits": fits,
            "fit_range": [lo_fit, hi_fit], "tie_below": tie_below, "n_boot": n_boot,
            "seed": seed, "eps_floor_factor": eps_floor,
            "bootstrap": "cluster over seeds"}  # fmt: skip


def _md_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def to_markdown(res: dict[str, Any], name: str) -> str:
    gk = res["group_keys"]
    head = [*gk, "method", "gap bin", "n", "best", "optimal", "certified", "work (median)",
            "iters_max (med)", "max rel regret"]  # fmt: skip
    lines = [f"# Gap analysis ({name})", "", _md_row(head), "|" + "---|" * len(head)]
    for r in res["table"]:
        lines.append(_md_row([
            *(str(r[k]) for k in gk), r["method"], r["gap_bin"], str(r["n"]),
            f"{r['best_rate']:.2f}", f"{r['opt_rate']:.2f}", f"{r['certified_rate']:.2f}",
            f"{r['work_median']:.0f}",
            f"{r['iters_max_median']:.0f}", f"{r['rel_regret_max']:.1e}",
        ]))  # fmt: skip
    lo, hi = res["fit_range"]
    fit_head = [*gk, "method", "fit lo", "n", "n not cert.", "iters/decade [95% CI]", "R^2",
                "work/decade [95% CI]", "R^2 (work)", "kappa",
                "bound iters/decade (upper)"]  # fmt: skip
    lines += [
        "",
        f"## Fits on certified instances with max({lo:g}, {res['eps_floor_factor']:g}*eps_rel)"
        f" <= rel gap <= {hi:g}",
        "",
        "x = log10(1/rel gap). CIs: cluster bootstrap over seeds "
        f"({res['n_boot']} resamples). Bound = ln(10)/-ln(rho(kappa)) iterations per decade, "
        "a worst-case upper bound on the slope (CG can converge superlinearly).",
        "",
        _md_row(fit_head),
        "|" + "---|" * len(fit_head),
    ]
    for f in res["fits"]:
        it, wk = f["iters_max"], f["work_equiv"]
        lines.append(_md_row([
            *(str(f[k]) for k in gk), f["method"], f"{f['fit_lo']:g}", str(it["n"]),
            str(f["n_not_certified"]),
            f"{it['slope']:.1f} [{it['slope_ci95'][0]:.1f}, {it['slope_ci95'][1]:.1f}]",
            f"{it['r2']:.2f}",
            f"{wk['slope']:.0f} [{wk['slope_ci95'][0]:.0f}, {wk['slope_ci95'][1]:.0f}]",
            f"{wk['r2']:.2f}", f"{f.get('kappa_median', float('nan')):.1f}",
            f"{f.get('bound_iters_per_decade', float('nan')):.1f}",
        ]))  # fmt: skip
    return "\n".join(lines) + "\n"


def plot(records: list[dict[str, Any]], res: dict[str, Any], run_cfg: dict[str, Any],
         out: Path, tie_floor: float, out_name: str = "gap_analysis") -> None:  # fmt: skip
    gk = res["group_keys"]
    groups = sorted({tuple(r.get(k) for k in gk) for r in records}, key=str)
    fig, axes = plt.subplots(2, len(groups), figsize=(4.6 * len(groups), 7), squeeze=False)
    names = [m["name"] for m in run_cfg["methods"]]
    cmap = plt.get_cmap("tab10")
    for j, grp in enumerate(groups):
        lab = ", ".join(f"{k.split('.')[-1]}={v}" for k, v in zip(gk, grp, strict=True))
        rows = [t for t in res["table"] if tuple(t.get(k) for k in gk) == grp]
        ax = axes[0, j]
        for c, m in enumerate(names):
            rs = sorted(
                (t for t in rows if t["method"] == m), key=lambda t: _bin_order(t["gap_bin"])
            )
            # Decade bins drawn at their geometric centre 10^(k + 1/2).
            x = [tie_floor if t["gap_bin"] == "tie" else 10 ** (_bin_order(t["gap_bin"]) + 0.5)
                 for t in rs if t["gap_bin"] != "nonfinite"]  # fmt: skip
            rs = [t for t in rs if t["gap_bin"] != "nonfinite"]
            ax.plot(x, [t["opt_rate"] for t in rs], marker="o", ms=3, color=cmap(c % 10), label=m)
        ax.set_xscale("log")
        ax.set_xlabel(f"true relative top-2 gap (decade bin centre; ties at {tie_floor:g})")
        ax.set_ylabel("optimal-decision rate (regret <= tie_below)")
        ax.set_title(lab, fontsize=9)
        ax = axes[1, j]
        for c, m in enumerate(names):
            pts = [(r["true_rel_gap"], r["iters_max"]) for r in records
                   if r["method"] == m and tuple(r.get(k) for k in gk) == grp
                   and r["status"] == "certified"]  # fmt: skip
            if not pts:
                continue
            g, it = map(np.array, zip(*pts, strict=True))
            ax.scatter(g, it, s=6, color=cmap(c % 10), alpha=0.6, label=m)
            f = next((f for f in res["fits"] if f["method"] == m
                      and tuple(f.get(k) for k in gk) == grp), None)  # fmt: skip
            if f:
                xs = np.logspace(math.log10(res["fit_range"][0]), math.log10(res["fit_range"][1]))
                fi = f["iters_max"]
                ax.plot(xs, fi["intercept"] + fi["slope"] * np.log10(1 / xs), color=cmap(c % 10),
                        lw=1, label=f"fit {fi['slope']:.1f}/decade")  # fmt: skip
        ax.set_xscale("log")
        ax.set_xlabel("true relative top-2 gap")
        ax.set_ylabel("certified: max CG iterations")
        ax.legend(fontsize=6)
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / f"{out_name}.pdf")
    plt.close(fig)


def run(cfg: dict[str, Any], run_dir: Path | None) -> None:
    for rd in (Path(d) for d in cfg["run_dirs"]):
        run_cfg = json.loads((rd / "cfg.json").read_text())
        steps = {int(s) for s in cfg.get("steps", [0])}
        out_name = str(cfg.get("out_name", "gap_analysis"))
        records = [r for r in load_records(rd) if r["step"] in steps]
        res = analyze(records, run_cfg, cfg)
        res["steps"] = sorted(steps)
        write_json(rd / f"{out_name}.json", res)
        md = to_markdown(res, f"{rd.name}, steps {sorted(steps)}")
        (rd / f"{out_name}.md").write_text(md)
        if cfg.get("plots", True):
            plot(records, res, run_cfg, rd, float(cfg.get("tie_floor", 1e-13)), out_name)
        print(md)
