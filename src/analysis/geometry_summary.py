"""Task `geometry_summary`: method costs vs. rewiring level (idea 027).

Reads run dirs that differ in one numeric sweep key (default graph.rewire_frac), averages
per (key value, method) over seeds, and reports geometry (ball sizes, hop distance),
spectrum (lam_min, lam_max, Gershgorin), factor fill, wall time, work, warm-start retirement
and pick correctness. Paired ratios (method wall / reference wall) are formed per seed
before averaging. Writes geometry_summary.{json,md} and geometry_summary.pdf into `out_dir`
(default: first run dir).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.analysis.summarize import load_records  # noqa: E402
from src.utils.io import write_json  # noqa: E402

GEOMETRY = [
    "ball_r2_mean",
    "ball_r4_mean",
    "hop_mean",
    "lam_min",
    "lam_max",
    "gershgorin_upper",
    "lap_lam2",
    "lap_count_below_0.5",
    "lap_count_below_1",
]  # lap_*: only if recorded
PER_METHOD = ["wall_seconds", "work_equiv", "factor_nnz", "warm_retired_frac", "patch_fill"]


def _mean_std(v: list[float]) -> tuple[float, float]:
    a = np.asarray(v, dtype=float)
    return float(a.mean()), float(a.std(ddof=0))


def collect(records: list[dict[str, Any]], key: str, ref: str) -> dict[float, dict[str, Any]]:
    """key value -> {geometry stats, per-method stats, paired wall ratios vs `ref`}."""
    by_seed: dict[tuple[float, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_seed[(float(r[key]), int(r["seed"]))][r["method"]] = r
    acc: dict[float, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (q, _), meths in by_seed.items():
        geo = meths.get("geometry")
        if geo is not None:
            for g in GEOMETRY:
                if g in geo:
                    acc[q][g].append(float(geo[g]))
        base = meths.get(ref)
        for m, r in meths.items():
            if m == "geometry":
                continue
            acc[q][f"{m}.best"].append(float(r["is_best"]))
            for f in PER_METHOD:
                if r.get(f) is not None:
                    acc[q][f"{m}.{f}"].append(float(r[f]))
            if base is not None:
                acc[q][f"{m}.wall_ratio"].append(r["wall_seconds"] / base["wall_seconds"])
    return {q: {k: _mean_std(v) for k, v in d.items()} | {"n_seeds": len(d.get("lam_min", []))}
            for q, d in sorted(acc.items())}  # fmt: skip


def to_markdown(stats: dict[float, dict[str, Any]], methods: list[str], ref: str) -> str:
    head = ("| q | seeds | ball r2 | ball r4 | hop mean | lam_min | lam_max | Gersh | lam2(L) | "
            "#eig(L)<0.5 | #eig(L)<1 |")  # fmt: skip
    lines = [head, "|---|---|---|---|---|---|---|---|---|---|---|"]
    for q, s in stats.items():
        cells = [f"{q:g}", str(s["n_seeds"])] + [
            f"{s[g][0]:.3g}" if g in s else "-" for g in GEOMETRY
        ]
        lines.append("| " + " | ".join(cells) + " |")
    head = (f"| q | method | wall s | wall / {ref} (paired) | work | factor nnz | "
            "warm retired | patch fill | best |")  # fmt: skip
    lines += ["", head, "|---|---|---|---|---|---|---|---|---|"]
    for q, s in stats.items():
        for m in methods:
            if f"{m}.wall_seconds" not in s:
                continue

            def f(name: str, fmt: str, m: str = m, s: dict = s) -> str:
                v = s.get(f"{m}.{name}")
                return "-" if v is None else f"{v[0]:{fmt}} ± {v[1]:{fmt}}"

            lines.append(
                f"| {q:g} | {m} | {f('wall_seconds', '.3f')} | {f('wall_ratio', '.2f')} | "
                f"{f('work_equiv', '.0f')} | {f('factor_nnz', '.3g')} | "
                f"{f('warm_retired_frac', '.2f')} | {f('patch_fill', '.3g')} | {f('best', '.2f')} |"
            )
    return "\n".join(lines) + "\n"


def plot(stats: dict[float, dict[str, Any]], methods: list[str], path: Path, title: str) -> None:
    qs = list(stats)
    x = [max(q, 3e-3) for q in qs]  # q = 0 drawn at 3e-3 on the log axis
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for m in methods:
        y = [stats[q].get(f"{m}.wall_seconds", (np.nan, 0))[0] for q in qs]
        axes[0].plot(x, y, "o-", label=m)
    axes[0].set(xscale="log", yscale="log", xlabel="rewire fraction q (q=0 at 3e-3)",
                ylabel="wall s (mean over seeds)", title=title)  # fmt: skip
    axes[0].legend(fontsize=7)
    for g, lab in [("ball_r4_mean", "ball r4 size"), ("lam_max", "lam_max(A)"),
                   ("lam_min", "lam_min(A)")]:  # fmt: skip
        y = [stats[q].get(g, (np.nan, 0))[0] for q in qs]
        axes[1].plot(x, y, "o-", label=lab)
    for m in methods:
        if f"{m}.factor_nnz" in stats[qs[0]]:
            y = [stats[q][f"{m}.factor_nnz"][0] / 1e4 for q in qs]
            axes[1].plot(x, y, "s--", label=f"{m} nnz / 1e4")
    axes[1].set(xscale="log", yscale="log", xlabel="rewire fraction q",
                title="geometry vs spectrum")  # fmt: skip
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg: dict[str, Any], run_dir: Path | None) -> None:
    dirs = [Path(d) for d in cfg["run_dirs"]]
    key, ref = cfg.get("key", "graph.rewire_frac"), cfg.get("reference", "adaptive_rr")
    out = Path(cfg.get("out_dir") or dirs[0])
    records = [r for d in dirs for r in load_records(d)]
    methods = list(dict.fromkeys(r["method"] for r in records if r["method"] != "geometry"))
    stats = collect(records, key, ref)
    write_json(out / "geometry_summary.json",
               {str(q): {k: v for k, v in s.items()} for q, s in stats.items()})  # fmt: skip
    md = to_markdown(stats, methods, ref)
    (out / "geometry_summary.md").write_text(md)
    plot(stats, methods, out / "geometry_summary.pdf", cfg.get("title", out.name))
    print(md)
