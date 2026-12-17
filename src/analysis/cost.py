"""Task `cost_table`: direct (sparse LU) vs certified/uniform PCG cost per greedy step.

For every sweep group (e.g. graph.dim x graph.side x gp.tau) and method it reports the median
over seeds of flops and wall seconds. Flop models:

    direct:  factor_flops + m * solve_flops_per_rhs      (exact counts from the LU factors)
    PCG:     2 nnz(A) * work_equiv + vec_flops * n * matvecs

The PCG vector term covers the per-iteration inner products, axpys and the Jacobi scale
(about 11 n flops per column iteration for Jacobi PCG; `vec_flops` in the config).

Break-even pool size: the direct cost is F + m S and a PCG method costs about m P (P = its
flops per candidate at the measured pool size; adaptive methods retire candidates, so P is
an upper estimate for larger pools). Direct is cheaper for pools above m* = F / (P - S),
and never cheaper if P <= S. Power-law exponents of factor flops, factor nnz and per-method
flops vs n come from least squares in log-log per (dim, tau) group.
Outputs <out_name>.{md,json,pdf} in the run dir (default cost_table).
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


def pcg_flops(r: dict[str, Any], vec_flops: float) -> float:
    """Flops of one PCG selection record: sparse products plus per-iteration vector work."""
    return 2.0 * r["nnz"] * r["work_equiv"] + vec_flops * r["n"] * r["matvecs"]


# Direct-solver flop models: record fields for (factor, solve over the pool, factor nnz).
# "lu" = SuperLU elimination counts; "cholesky" = the same pattern counted as a Cholesky
# factorization (about half the LU flops), the fair cost of a direct solver on SPD A.
FLOP_FIELDS = {
    "lu": ("factor_flops", "solve_flops", "factor_nnz"),
    "cholesky": ("chol_factor_flops", "chol_solve_flops", "chol_nnz"),
}


def direct_flops(r: dict[str, Any], model: str = "lu") -> float:
    f, s, _ = FLOP_FIELDS[model]
    if f not in r:
        raise KeyError(f"flop_model {model!r} needs field {f!r} (run predates it)")
    return r[f] + r[s]


def break_even_pool(factor: float, solve_per_rhs: float, pcg_per_cand: float) -> float:
    """Smallest pool size m with F + m S <= m P; inf when PCG per candidate is cheaper."""
    if pcg_per_cand <= solve_per_rhs:
        return float("inf")
    return factor / (pcg_per_cand - solve_per_rhs)


def loglog_slope(n: np.ndarray, y: np.ndarray) -> float:
    """Least-squares exponent b in y ~ a n^b (nan with fewer than 2 distinct n)."""
    if np.unique(n).size < 2:
        return float("nan")
    return float(np.polyfit(np.log(n), np.log(y), 1)[0])


def analyze(
    records: list[dict[str, Any]],
    group_keys: list[str],
    direct_name: str,
    vec_flops: float,
    flop_model: str = "lu",
) -> list[dict[str, Any]]:
    """One row per (group, method): medians over seeds of flops and wall.

    Every factor-based method (records carrying factor_flops) is costed as direct; ratios
    are against `direct_name`.
    """
    ff, sf, nf = FLOP_FIELDS[flop_model]
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r.get("step", 0) != 0:
            continue
        groups[(*(r.get(k) for k in group_keys), r["method"])].append(r)
    rows = []
    for key, rs in groups.items():
        is_direct = "factor_flops" in rs[0]
        flops = [direct_flops(r, flop_model) if is_direct else pcg_flops(r, vec_flops) for r in rs]
        row: dict[str, Any] = dict(zip([*group_keys, "method"], key, strict=True))
        row.update({
            "n": int(rs[0]["n"]), "nnz": int(np.median([r["nnz"] for r in rs])),
            "m": int(rs[0]["n_candidates"]), "n_seeds": len(rs),
            "flops": float(np.median(flops)),
            "wall_seconds": float(np.median([r["wall_seconds"] for r in rs])),
            "best_rate": float(np.mean([r["is_best"] for r in rs])),
        })  # fmt: skip
        if is_direct:
            row["factor_flops"] = float(np.median([r[ff] for r in rs]))
            row["solve_flops"] = float(np.median([r[sf] for r in rs]))
            row["factor_nnz"] = float(np.median([r[nf] for r in rs]))
            row["factor_seconds"] = float(np.median([r["factor_seconds"] for r in rs]))
            # both models side by side (wall is always SuperLU's LU, which ignores symmetry)
            for m in FLOP_FIELDS:
                if FLOP_FIELDS[m][0] in rs[0]:
                    row[f"{m}_flops"] = float(np.median([direct_flops(r, m) for r in rs]))
        else:
            row["work_equiv"] = float(np.median([r["work_equiv"] for r in rs]))
        rows.append(row)
    # Ratios and break-even pool sizes against the direct row of the same group.
    # Best direct = cheapest factor-based method of the group under flop_model.
    direct = {tuple(r[k] for k in group_keys): r for r in rows if r["method"] == direct_name}
    best: dict[tuple, float] = {}
    for r in rows:
        if "factor_flops" in r:
            g = tuple(r[k] for k in group_keys)
            best[g] = min(best.get(g, float("inf")), r["flops"])
    for r in rows:
        g = tuple(r[k] for k in group_keys)
        d = direct.get(g)
        if d is None or r["method"] == direct_name:
            continue
        r["flops_ratio_vs_direct"] = r["flops"] / d["flops"]
        r["wall_ratio_vs_direct"] = r["wall_seconds"] / d["wall_seconds"]
        if "factor_flops" in r:
            continue  # direct vs direct: no break-even pool
        r["flops_ratio_vs_best_direct"] = r["flops"] / best[g]
        r["break_even_pool"] = break_even_pool(
            d["factor_flops"], d["solve_flops"] / d["m"], r["flops"] / r["m"]
        )
    return rows


def fit_exponents(
    rows: list[dict[str, Any]], family_keys: list[str], direct_name: str
) -> list[dict[str, Any]]:
    """log-log exponents vs n per family (e.g. dim x tau) and method."""
    fam: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        fam[(*(r.get(k) for k in family_keys), r["method"])].append(r)
    out = []
    for key, rs in fam.items():
        n = np.array([r["n"] for r in rs], dtype=float)
        e: dict[str, Any] = dict(zip([*family_keys, "method"], key, strict=True))
        e["n_range"] = [int(n.min()), int(n.max())]
        e["flops_exp"] = loglog_slope(n, np.array([r["flops"] for r in rs]))
        e["wall_exp"] = loglog_slope(n, np.array([r["wall_seconds"] for r in rs]))
        if "factor_flops" in rs[0]:
            e["factor_flops_exp"] = loglog_slope(n, np.array([r["factor_flops"] for r in rs]))
            e["factor_nnz_exp"] = loglog_slope(n, np.array([r["factor_nnz"] for r in rs]))
        out.append(e)
    return out


def _fmt(x: float) -> str:
    return "inf" if x == float("inf") else f"{x:.3g}"


def to_markdown(
    rows: list[dict[str, Any]], exps: list[dict[str, Any]], group_keys: list[str], direct: str
) -> str:
    rows = sorted(rows, key=lambda r: (*(str(r[k]) for k in group_keys), r["method"] != direct))
    head = [*group_keys, "method", "n", "m", "seeds", "flops", "wall_s", "flops/ref", "wall/ref",
            "flops/best direct", "m* (ref wins above)", "best",
            "factor nnz / flops / s"]  # fmt: skip
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [str(r[k]) for k in group_keys] + [
            r["method"], str(r["n"]), str(r["m"]), str(r["n_seeds"]), _fmt(r["flops"]),
            _fmt(r["wall_seconds"]), _fmt(r.get("flops_ratio_vs_direct", float("nan"))),
            _fmt(r.get("wall_ratio_vs_direct", float("nan"))),
            _fmt(r.get("flops_ratio_vs_best_direct", float("nan"))),
            _fmt(r.get("break_even_pool", float("nan"))), f"{r['best_rate']:.2f}",
            (f"{_fmt(r['factor_nnz'])} / {_fmt(r['factor_flops'])} / {_fmt(r['factor_seconds'])}"
             if "factor_flops" in r else ""),
        ]  # fmt: skip
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Exponents b in y ~ n^b (log-log least squares over the sizes run):", ""]
    ekeys = ["flops_exp", "wall_exp", "factor_flops_exp", "factor_nnz_exp"]
    keys = [k for k in (exps[0] if exps else {}) if k not in ekeys and k != "n_range"]
    lines.append("| " + " | ".join([*keys, "n range", *ekeys]) + " |")
    lines.append("|" + "---|" * (len(keys) + 1 + len(ekeys)))
    for e in exps:
        cells = [str(e[k]) for k in keys] + [f"{e['n_range'][0]}-{e['n_range'][1]}"]
        cells += [_fmt(e[k]) if k in e else "" for k in ekeys]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot(rows: list[dict[str, Any]], family_keys: list[str], path: Path) -> None:
    fams = sorted({tuple(r.get(k) for k in family_keys) for r in rows}, key=str)
    fig, axes = plt.subplots(2, len(fams), figsize=(4 * len(fams), 6.5), squeeze=False)
    for j, fam in enumerate(fams):
        rs = [r for r in rows if tuple(r.get(k) for k in family_keys) == fam]
        for method in sorted({r["method"] for r in rs}):
            pts = sorted(
                (r["n"], r["flops"], r["wall_seconds"]) for r in rs if r["method"] == method
            )
            n, f, w = (np.array(c) for c in zip(*pts, strict=True))
            axes[0, j].loglog(n, f, "o-", label=method, ms=3)
            axes[1, j].loglog(n, w, "o-", label=method, ms=3)
        title = ", ".join(f"{k.split('.')[-1]}={v}" for k, v in zip(family_keys, fam, strict=True))
        axes[0, j].set_title(title, fontsize=9)
        axes[0, j].set_ylabel("flops per greedy step")
        axes[1, j].set_ylabel("wall seconds per step")
        axes[1, j].set_xlabel("n")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg: dict[str, Any], run_dir: Path | None) -> None:
    run_dir = Path(cfg["run_dir"]) if run_dir is None else run_dir
    run_cfg = json.loads((run_dir / "cfg.json").read_text())
    group_keys = list((run_cfg.get("sweep") or {}).keys())
    family_keys = [k for k in group_keys if k not in cfg.get("size_keys", ["graph.side"])]
    direct = cfg.get("direct_name") or run_cfg["direct"]["name"]
    model = cfg.get("flop_model", "lu")
    rows = analyze(
        load_records(run_dir), group_keys, direct, float(cfg.get("vec_flops", 11.0)), model
    )
    exps = fit_exponents(rows, family_keys, direct)
    name = cfg.get("out_name", "cost_table")
    write_json(
        run_dir / f"{name}.json",
        {"rows": rows, "exponents": exps, "direct_name": direct, "flop_model": model},
    )
    (run_dir / f"{name}.md").write_text(to_markdown(rows, exps, group_keys, direct))
    if cfg.get("plots", True):
        plot(rows, family_keys, run_dir / f"{name}.pdf")
    print((run_dir / f"{name}.md").read_text())
