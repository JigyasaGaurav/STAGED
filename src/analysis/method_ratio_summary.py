"""Task `method_ratio_summary`: paired per-seed wall/work ratios of methods vs references (053).

For every run dir and every (long_frac, tau) cell, each method in `methods` is compared on the
same seed with each method in `references` (wall ratio) and its iteration and preconditioner
fields are averaged. A cell counts a "win" for (method, reference) when the method's wall is
<= `win_threshold[reference]` x the reference wall (default 1.0). Also counts records whose
status is not exact/certified, or whose pick differs from the referee (`regret > 0`).
Writes method_ratio_summary.{json,md,pdf} into each run dir.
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

GOOD_STATUS = ("exact", "certified")


def _ms(x: list[float]) -> dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "n": int(a.size)}  # fmt: skip


def cell_rows(
    recs: list[dict[str, Any]],
    methods: list[str],
    references: list[str],
    win_threshold: dict[str, float],
) -> list[dict[str, Any]]:
    """One row per (long_frac, tau) over the step-0 records of one run dir."""
    by: dict[tuple, dict[int, dict[str, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for r in recs:
        if r.get("step", 0) == 0:
            by[(r.get("graph.long_frac"), r.get("gp.tau"))][r["seed"]][r["method"]] = r
    rows = []
    for (frac, tau), seeds in sorted(by.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
        n = next(iter(next(iter(seeds.values())).values()))["n"]
        row: dict[str, Any] = {"n": n, "long_frac": frac, "tau": tau, "seeds": sorted(seeds)}
        bad = 0
        for per in seeds.values():
            bad += sum(
                r["status"] not in GOOD_STATUS or r.get("regret", 0.0) > 0.0 for r in per.values()
            )
        row["bad_picks"] = bad
        for m in methods:
            rs = [per[m] for per in seeds.values()]
            row[f"{m}.wall"] = _ms([r["wall_seconds"] for r in rs])
            row[f"{m}.work_equiv"] = _ms([r["work_equiv"] for r in rs])
            row[f"{m}.iters_max"] = _ms([r["iters_max"] for r in rs])
            for k in ("precond_matvec_equiv", "precond_factor_seconds", "precond_n_long"):
                if k in rs[0]:
                    row[f"{m}.{k}"] = _ms([r[k] for r in rs])
            for ref in references:
                ratio = [p[m]["wall_seconds"] / p[ref]["wall_seconds"] for p in seeds.values()]
                thr = float(win_threshold.get(ref, 1.0))
                row[f"{m}/{ref}.wall"] = _ms(ratio)
                row[f"{m}/{ref}.wins"] = f"{sum(x <= thr for x in ratio)}/{len(ratio)}"
        rows.append(row)
    return rows


def _fmt(d: dict[str, float]) -> str:
    return f"{d['mean']:.3g} ± {d['std']:.2g}"


def _md(rows: list[dict[str, Any]], methods: list[str], references: list[str]) -> str:
    head = ["n", "frac", "tau"] + [f"{m} iters" for m in methods]
    head += [f"{m}/{ref} wall (wins)" for m in methods for ref in references] + ["bad picks"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [str(r["n"]), str(r["long_frac"]), str(r["tau"])]
        cells += [_fmt(r[f"{m}.iters_max"]) for m in methods]
        cells += [f"{_fmt(r[f'{m}/{ref}.wall'])} ({r[f'{m}/{ref}.wins']})"
                  for m in methods for ref in references]  # fmt: skip
        cells.append(str(r["bad_picks"]))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def _plot(
    rows: list[dict[str, Any]], methods: list[str], references: list[str], path: Path
) -> None:
    taus = sorted({r["tau"] for r in rows}, reverse=True)
    size = (4.5 * len(taus), 3.2 * len(references))
    fig, axes = plt.subplots(len(references), len(taus), figsize=size, squeeze=False)
    for i, ref in enumerate(references):
        for j, tau in enumerate(taus):
            ax = axes[i, j]
            rr = [r for r in rows if r["tau"] == tau]
            x = [r["long_frac"] for r in rr]
            for m in methods:
                if m == ref:
                    continue
                y = [r[f"{m}/{ref}.wall"]["mean"] for r in rr]
                e = [r[f"{m}/{ref}.wall"]["std"] for r in rr]
                ax.errorbar(x, y, yerr=e, marker="o", capsize=3, label=m)
            ax.axhline(1.0, color="gray", lw=0.8, ls="--")
            ax.set_yscale("log")
            ax.set_xlabel("long-edge fraction")
            ax.set_ylabel(f"wall / {ref}")
            ax.set_title(f"n {rr[0]['n']}, tau {tau}")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg: dict[str, Any], run_dir: Path | None = None) -> None:
    methods, refs = list(cfg["methods"]), list(cfg["references"])
    thr = dict(cfg.get("win_threshold", {}))
    for d in map(Path, cfg["run_dirs"]):
        rows = cell_rows(load_records(d), methods, refs, thr)
        write_json(d / "method_ratio_summary.json", rows)
        (d / "method_ratio_summary.md").write_text(_md(rows, methods, refs))
        _plot(rows, methods, refs, d / "method_ratio_summary.pdf")
        print(f"wrote {d}/method_ratio_summary.{{json,md,pdf}}")
