"""Task `polish_horizon`: does the online polish rule match the better fixed policy per horizon?

One 32-step run holds the never-polish method (`plain`), the always-polish one (`fixed`) and
one adaptive method per horizon K (`adaptive_prefix` + K, built with adaptive_polish.horizon
K). For each K, metrics are summed over steps 0..K-1 per (point, seed), which is the batch the
K-horizon method was planned for. Reports paired geometric-mean ratios with bootstrap 95% CIs:
adaptive / plain, adaptive / fixed, adaptive / oracle (the better of plain and fixed by mean
batch metric in that cell), the decisions taken, and the rule's cost estimate vs the realized
polish time. Writes polish_horizon.{json,md,pdf} into each run dir.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.analysis.compare import geo_mean_ci  # noqa: E402
from src.analysis.summarize import load_records  # noqa: E402
from src.utils.io import write_json  # noqa: E402


def prefix_sums(
    records: list[dict[str, Any]], method: str, K: int, metric: str
) -> dict[tuple[int, int], float]:
    """{(point, seed): sum of metric over steps < K} for one method."""
    out: dict[tuple[int, int], float] = defaultdict(float)
    for r in records:
        if r["method"] == method and r["step"] < K:
            out[(r["point"], r["seed"])] += float(r[metric])
    return dict(out)


def _ratio(a: dict, b: dict, n_boot: int, rng: np.random.Generator) -> dict[str, Any]:
    keys = sorted(set(a) & set(b))
    gm, lo, hi = geo_mean_ci(np.array([a[k] / b[k] for k in keys]), n_boot, rng)
    return {"n": len(keys), "geo_mean": gm, "ci95": [lo, hi]}


def add_cold_equalized_wall(
    records: list[dict[str, Any]], plain: str, fixed: str, prefix: str
) -> list[dict[str, Any]]:
    """Add `wall_eq_seconds`: wall with the step-0 (cold) wall equalized across methods.

    Never-polish and adaptive methods run the identical cold step (the adaptive decision comes
    at step 1), but shards run in lock-step, so each method's cold step meets different node
    contention (044: 45-61 s for the same computation). Their step-0 wall is replaced by the
    per-(point, seed) median over these identical cold steps; the always-polish method gets
    that median plus a polish wall (below). Warm steps keep their measured wall.
    """
    same = [m for m in {r["method"] for r in records} if m == plain or m.startswith(prefix)]
    med: dict[tuple[int, int], float] = {}
    for key in {(r["point"], r["seed"]) for r in records}:
        w = [r["wall_seconds"] for r in records if (r["point"], r["seed"]) == key
             and r["step"] == 0 and r["method"] in same]  # fmt: skip
        med[key] = float(np.median(w))
    # The fixed polish also runs in the contended cold phase (044 side 64: 27.8 s at step 0 vs
    # 17.1 s for the same ~310 matvecs at step 1), so when an adaptive method polished the
    # same (point, seed), the fixed method's polish wall is taken as their median instead.
    apol: dict[tuple[int, int], list[float]] = {}
    for r in records:
        if r["method"].startswith(prefix) and "polish_seconds" in r:
            apol.setdefault((r["point"], r["seed"]), []).append(float(r["polish_seconds"]))
    out = []
    for r in records:
        r = {**r, "wall_eq_seconds": r["wall_seconds"]}
        key = (r["point"], r["seed"])
        if r["step"] == 0 and (r["method"] in same or r["method"] == fixed):
            pol = 0.0
            if r["method"] == fixed:
                own = float(r.get("polish_seconds", 0.0))
                pol = float(np.median(apol[key])) if key in apol else own
            r["wall_eq_seconds"] = med[key] + pol
        out.append(r)
    return out


def summarize_dir(rd: Path, cfg: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    plain, fixed, pre = cfg["plain"], cfg["fixed"], cfg["adaptive_prefix"]
    recs = add_cold_equalized_wall(load_records(rd), plain, fixed, pre)
    n_boot = int(cfg.get("n_boot", 2000))
    rows = []
    for K in [int(k) for k in cfg["horizons"]]:
        ad = f"{pre}{K}"
        row: dict[str, Any] = {"horizon": K}
        for metric in cfg["metrics"]:
            sa, sp, sf = (prefix_sums(recs, m, K, metric) for m in (ad, plain, fixed))
            better_plain = np.mean(list(sp.values())) <= np.mean(list(sf.values()))
            oracle_name = plain if better_plain else fixed
            so = sp if oracle_name == plain else sf
            row[metric] = {
                "mean": {m: float(np.mean(list(s.values()))) for m, s in
                         ((ad, sa), (plain, sp), (fixed, sf))},
                "adaptive_vs_plain": _ratio(sa, sp, n_boot, rng),
                "adaptive_vs_fixed": _ratio(sa, sf, n_boot, rng),
                "fixed_vs_plain": _ratio(sf, sp, n_boot, rng),
                "oracle": oracle_name,
                "adaptive_vs_oracle": _ratio(sa, so, n_boot, rng),
            }  # fmt: skip
        dec = [r for r in recs if r["method"] == ad and "ap_polish" in r]
        pol = [r for r in dec if r["ap_polish"]]
        row["decisions"] = {
            "n": len(dec), "n_polish": len(pol),
            "saving_est_mean": float(np.mean([r["ap_saving_est"] for r in dec])) if dec else None,
            "cost_est_mean": float(np.mean([r["ap_cost_est"] for r in dec])) if dec else None,
            "polish_seconds_mean": (float(np.mean([r["polish_seconds"] for r in pol]))
                                    if pol else None),
            "cost_est_over_actual": float(np.mean([r["ap_cost_est"] / r["polish_seconds"]
                                                   for r in pol])) if pol else None,
        }  # fmt: skip
        rows.append(row)
    rest = [r for r in recs if r["method"] != "direct_nd" and "is_best" in r]
    return {"run_dir": str(rd), "rows": rows,
            "all_best": bool(all(r["is_best"] for r in rest)),
            "all_certified": bool(all(r["status"] in ("certified", "exact")
                                      for r in rest))}  # fmt: skip


def _write_md(rd: Path, res: dict[str, Any], cfg: dict[str, Any]) -> None:
    lines = [
        f"# polish_horizon ({rd.name})",
        "",
        f"all picks exact: {res['all_best']}; all certified/exact: {res['all_certified']}",
        "",
    ]
    for metric in cfg["metrics"]:
        lines += [f"## {metric} (batch = steps 0..K-1; paired geo-mean, 95% CI)", "",
                  "| K | polish n/N | ad/plain | ad/fixed | fixed/plain | oracle | ad/oracle |",
                  "|---|---|---|---|---|---|---|"]  # fmt: skip
        for row in res["rows"]:
            m, d = row[metric], row["decisions"]

            def f(x: dict[str, Any]) -> str:
                return f"{x['geo_mean']:.3f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]"

            lines.append(
                f"| {row['horizon']} | {d['n_polish']}/{d['n']} | {f(m['adaptive_vs_plain'])} | "
                f"{f(m['adaptive_vs_fixed'])} | {f(m['fixed_vs_plain'])} | {m['oracle']} | "
                f"{f(m['adaptive_vs_oracle'])} |"
            )
        lines.append("")
    lines += ["## decisions", "",
              "| K | saving est (s/step) | cost est (s) | polish actual (s) | est/actual |",
              "|---|---|---|---|---|"]  # fmt: skip
    for row in res["rows"]:
        d = row["decisions"]

        def g(x: float | None) -> str:
            return "-" if x is None else f"{x:.3g}"

        lines.append(f"| {row['horizon']} | {g(d['saving_est_mean'])} | "
                     f"{g(d['cost_est_mean'])} | {g(d['polish_seconds_mean'])} | "
                     f"{g(d['cost_est_over_actual'])} |")  # fmt: skip
    (rd / "polish_horizon.md").write_text("\n".join(lines) + "\n")


def _plot(rd: Path, res: dict[str, Any], cfg: dict[str, Any]) -> None:
    metrics = cfg["metrics"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.2), squeeze=False)
    Ks = [row["horizon"] for row in res["rows"]]
    for ax, metric in zip(axes[0], metrics, strict=True):
        for key, label, mk in (("adaptive_vs_plain", "adaptive / never", "o"),
                               ("fixed_vs_plain", "always / never", "s")):  # fmt: skip
            gm = [row[metric][key]["geo_mean"] for row in res["rows"]]
            lo = [row[metric][key]["ci95"][0] for row in res["rows"]]
            hi = [row[metric][key]["ci95"][1] for row in res["rows"]]
            ax.errorbar(Ks, gm, yerr=[np.subtract(gm, lo), np.subtract(hi, gm)], marker=mk,
                        capsize=3, label=label)  # fmt: skip
        ax.axhline(1.0, color="0.5", lw=0.8, ls="--")
        ax.set_xlabel("greedy steps in batch (horizon K)")
        ax.set_ylabel(f"batch {metric} ratio")
        ax.set_title(rd.name, fontsize=8)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(rd / "polish_horizon.pdf")
    plt.close(fig)


def run(cfg: dict[str, Any], run_dir: Path | None) -> None:
    rng = np.random.default_rng(int(cfg.get("seed", 3407)))
    for d in cfg["run_dirs"]:
        rd = Path(d)
        res = summarize_dir(rd, cfg, rng)
        write_json(rd / "polish_horizon.json", res)
        _write_md(rd, res, cfg)
        _plot(rd, res, cfg)
        print((rd / "polish_horizon.md").read_text())
