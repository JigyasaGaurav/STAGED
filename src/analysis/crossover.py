"""Task `crossover`: linear per-candidate cost model of iterative vs direct batch wall.

Batch wall of a greedy batch (all steps summed) is modelled per grid size n and prior tau as
    T_it(p)  = a + c_it * p          (iterative: one PCG column per candidate)
    T_dir(p) = F + c_dir * p   (Woodbury: fixed factorization F + per-candidate solves)
with p the candidate pool size. F is the MEASURED factorization time (median over seeds of the
summed `factor_seconds` of method_b), c_dir is fitted through it; a, c_it are fitted freely.
The break-even pool size is p* = (F - a) / (c_it - c_dir) (inf when c_it <= c_dir).

Fits minimise relative squared error (every pool size weighs the same). Two checks:
- leave-largest-out: fit each (n, tau) without its largest p and predict that point's wall ratio;
- held-out size: fit power laws k * n^e of a, c_it, c_dir, F over the training sizes per tau and
  predict the held-out sizes, either fully (`model`) or with their measured F (`F_measured`).

Writes crossover.json/.md and crossover.pdf into `out_dir` (default: the first run dir).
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

from src.analysis.summarize import load_records  # noqa: E402
from src.utils.io import write_json  # noqa: E402


def batch_points(records: list[dict[str, Any]], tau: float, a: str, b: str) -> list[dict[str, Any]]:
    """One row per (n, p, seed) with both methods present: summed batch wall of a and b and
    the summed factorization seconds of b. p = n_candidates of the step-0 record."""
    by: dict[tuple, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["method"] in (a, b):
            by[(r["point"], r["seed"], r["n"])][r["method"]].append(r)
    rows = []
    for (_, seed, n), m in by.items():
        if not (m[a] and m[b]) or len(m[a]) != len(m[b]):
            continue
        p = min(m[a], key=lambda r: r["step"])["n_candidates"]
        rows.append(
            {
                "n": int(n),
                "tau": float(tau),
                "p": int(p),
                "seed": int(seed),
                "T_a": float(sum(r["wall_seconds"] for r in m[a])),
                "T_b": float(sum(r["wall_seconds"] for r in m[b])),
                "F_b": float(sum(r.get("factor_seconds", 0.0) for r in m[b])),
                "n_steps": len(m[a]),
            }
        )
    return rows


def medians(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Median over seeds per (n, tau, p); also the median of the per-seed ratio T_a / T_b."""
    g: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        g[(r["n"], r["tau"], r["p"])].append(r)
    out = []
    for (n, tau, p), rs in sorted(g.items()):
        med = {k: float(np.median([r[k] for r in rs])) for k in ("T_a", "T_b", "F_b")}
        ratio = float(np.median([r["T_a"] / r["T_b"] for r in rs]))
        out.append({"n": n, "tau": tau, "p": p, "n_seeds": len(rs), **med, "ratio": ratio})
    return out


def fit_affine(p: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """(intercept, slope) minimising sum((t - x0 - x1 p) / t)^2."""
    A = np.stack([np.ones_like(p), p], axis=1) / t[:, None]  # (k, 2)
    x, *_ = np.linalg.lstsq(A, np.ones_like(t), rcond=None)
    return float(x[0]), float(x[1])


def fit_slope_through(p: np.ndarray, t: np.ndarray, f: float) -> float:
    """slope c minimising sum((t - f - c p) / t)^2 (intercept fixed at the measured f)."""
    u, y = p / t, (t - f) / t  # (k,)
    return float(u @ y / (u @ u))


def break_even(a: float, c_it: float, f: float, c_dir: float) -> float:
    return float((f - a) / (c_it - c_dir)) if c_it > c_dir else float("inf")


def fit_group(pts: list[dict[str, Any]]) -> dict[str, float]:
    """Model coefficients for one (n, tau) from its per-p medians."""
    p = np.array([x["p"] for x in pts], dtype=float)
    a, c_it = fit_affine(p, np.array([x["T_a"] for x in pts]))
    f = float(np.median([x["F_b"] for x in pts]))
    c_dir = fit_slope_through(p, np.array([x["T_b"] for x in pts]), f)
    return {"a": a, "c_it": c_it, "F": f, "c_dir": c_dir, "p_star": break_even(a, c_it, f, c_dir)}


def predict(m: dict[str, float], p: float) -> dict[str, float]:
    ta, tb = m["a"] + m["c_it"] * p, m["F"] + m["c_dir"] * p
    return {"T_a": ta, "T_b": tb, "ratio": ta / tb}


def power_law(ns: np.ndarray, vals: np.ndarray) -> tuple[float, float] | None:
    """(k, e) with vals ~ k n^e by log-log least squares; None if any value <= 0."""
    if np.any(vals <= 0) or len(ns) < 2:
        return None
    e, logk = np.polyfit(np.log(ns), np.log(vals), 1)
    return float(np.exp(logk)), float(e)


def run(cfg: dict[str, Any], run_dir: Path | None) -> None:
    a, b = cfg["method_a"], cfg["method_b"]
    rows: list[dict[str, Any]] = []
    run_dirs = [Path(d) for d in cfg["run_dirs"]]
    for rd in run_dirs:
        tau = float(json.loads((rd / "cfg.json").read_text())["problem"]["gp"]["tau"])
        rows += batch_points(load_records(rd), tau, a, b)
    med = medians(rows)
    holdout = {int(n) for n in cfg.get("holdout_n") or []}
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for x in med:
        groups[(x["n"], x["tau"])].append(x)

    fits, loo = {}, []
    for key, pts in sorted(groups.items()):
        if len(pts) >= 2:
            fits[key] = fit_group(pts)
        if len(pts) >= int(cfg.get("loo_min_points", 3)):  # leave the largest pool out
            m = fit_group(pts[:-1])
            pr = predict(m, pts[-1]["p"])
            loo.append(
                {
                    "n": key[0],
                    "tau": key[1],
                    "p": pts[-1]["p"],
                    "ratio_obs": pts[-1]["ratio"],
                    "ratio_pred": pr["ratio"],
                    "T_a_rel_err": pr["T_a"] / pts[-1]["T_a"] - 1,
                    "T_b_rel_err": pr["T_b"] / pts[-1]["T_b"] - 1,
                }
            )
    residuals = []
    for key, m in fits.items():
        for x in groups[key]:
            pr = predict(m, x["p"])
            residuals.append(
                {
                    "n": key[0],
                    "tau": key[1],
                    "p": x["p"],
                    "T_a_rel": pr["T_a"] / x["T_a"] - 1,
                    "T_b_rel": pr["T_b"] / x["T_b"] - 1,
                }
            )

    scaling, heldout = {}, []
    for tau in sorted({k[1] for k in groups}):
        train = sorted(k for k in fits if k[1] == tau and k[0] not in holdout)
        ns = np.array([k[0] for k in train], dtype=float)
        laws = {
            c: power_law(ns, np.array([fits[k][c] for k in train]))
            for c in ("a", "c_it", "F", "c_dir")
        }
        scaling[str(tau)] = {
            c: (None if v is None else {"k": v[0], "e": v[1]}) for c, v in laws.items()
        }
        if any(laws[c] is None for c in ("c_it", "F", "c_dir")):
            continue
        for key in sorted(k for k in groups if k[1] == tau and k[0] in holdout):
            n = float(key[0])
            m = {c: (0.0 if laws[c] is None else laws[c][0] * n ** laws[c][1]) for c in laws}
            for variant in ("model", "F_measured"):
                mv = dict(m)
                if variant == "F_measured":
                    mv["F"] = float(np.median([x["F_b"] for x in groups[key]]))
                p_star = break_even(mv["a"], mv["c_it"], mv["F"], mv["c_dir"])
                for x in groups[key]:
                    pr = predict(mv, x["p"])
                    heldout.append(
                        {
                            "n": key[0],
                            "tau": tau,
                            "p": x["p"],
                            "variant": variant,
                            "ratio_obs": x["ratio"],
                            "ratio_pred": pr["ratio"],
                            "T_a_rel_err": pr["T_a"] / x["T_a"] - 1,
                            "T_b_rel_err": pr["T_b"] / x["T_b"] - 1,
                            "F_used": mv["F"],
                            "p_star_pred": p_star,
                        }
                    )

    out_dir = Path(cfg.get("out_dir") or run_dirs[0])
    result = {
        "method_a": a,
        "method_b": b,
        "run_dirs": [str(d) for d in run_dirs],
        "holdout_n": sorted(holdout),
        "medians": med,
        "fits": [{"n": k[0], "tau": k[1], **v} for k, v in sorted(fits.items())],
        "residuals": residuals,
        "leave_largest_out": loo,
        "scaling": scaling,
        "heldout": heldout,
    }
    write_json(out_dir / "crossover.json", result)
    (out_dir / "crossover.md").write_text(_markdown(result))
    _plot(groups, fits, a, b, out_dir / "crossover.pdf")
    print(f"crossover: {len(rows)} batches, {len(fits)} fits -> {out_dir}", flush=True)


def _markdown(res: dict[str, Any]) -> str:
    a, b = res["method_a"], res["method_b"]
    L = [
        f"# Cost model: {a} vs {b} batch wall",
        "",
        "## Per (n, tau) fits: T_a = a + c_it p, T_b = F (measured) + c_dir p",
        "",
        "| n | tau | a [s] | c_it [ms/cand] | F [s] | c_dir [ms/cand] | p* | max abs rel resid |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for f in res["fits"]:
        rs = [
            max(abs(r["T_a_rel"]), abs(r["T_b_rel"]))
            for r in res["residuals"]
            if (r["n"], r["tau"]) == (f["n"], f["tau"])
        ]
        L.append(
            f"| {f['n']} | {f['tau']} | {f['a']:.3f} | {1e3 * f['c_it']:.2f} | {f['F']:.2f} | "
            f"{1e3 * f['c_dir']:.2f} | {f['p_star']:.0f} | {max(rs):.3f} |"
        )
    L += [
        "",
        "## Leave-largest-pool-out",
        "",
        "| n | tau | p | ratio obs | ratio pred | T_a err | T_b err |",
        "|---|---|---|---|---|---|---|",
    ]
    for x in res["leave_largest_out"]:
        L.append(
            f"| {x['n']} | {x['tau']} | {x['p']} | {x['ratio_obs']:.3f} | {x['ratio_pred']:.3f} | "
            f"{x['T_a_rel_err']:+.3f} | {x['T_b_rel_err']:+.3f} |"
        )
    L += ["", "## Scaling laws k n^e (training sizes)", ""]
    for tau, laws in res["scaling"].items():
        L.append(
            f"- tau {tau}: "
            + ", ".join(f"{c} e={v['e']:.2f}" if v else f"{c} n/a" for c, v in laws.items())
        )
    L += [
        "",
        f"## Held-out sizes {res['holdout_n']}",
        "",
        "| n | tau | p | variant | ratio obs | ratio pred | T_a err | T_b err | p* pred |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for x in res["heldout"]:
        L.append(
            f"| {x['n']} | {x['tau']} | {x['p']} | {x['variant']} | {x['ratio_obs']:.3f} | "
            f"{x['ratio_pred']:.3f} | {x['T_a_rel_err']:+.3f} | {x['T_b_rel_err']:+.3f} | "
            f"{x['p_star_pred']:.0f} |"
        )
    return "\n".join(L) + "\n"


def _plot(
    groups: dict[tuple, list[dict[str, Any]]], fits: dict, a: str, b: str, path: Path
) -> None:
    keys = sorted(groups)
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.0), squeeze=False)
    for ax, key in zip(axes[0], keys, strict=True):
        pts = groups[key]
        p = np.array([x["p"] for x in pts], dtype=float)
        ax.loglog(p, [x["T_a"] for x in pts], "o", color="#2CA02C", label=a)
        ax.loglog(p, [x["T_b"] for x in pts], "s", color="#4C72B0", label=b)
        if key in fits:
            grid = np.geomspace(min(p.min(), 16), max(p.max(), 1024) * 4, 100)
            m = fits[key]
            ax.loglog(grid, np.maximum(m["a"] + m["c_it"] * grid, 1e-3), "-", color="#2CA02C", lw=1)
            ax.loglog(grid, m["F"] + m["c_dir"] * grid, "-", color="#4C72B0", lw=1)
        ax.set_title(f"n={key[0]}, tau={key[1]}", fontsize=8)
        ax.set_xlabel("pool size p")
    axes[0][0].set_ylabel("batch wall [s]")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
