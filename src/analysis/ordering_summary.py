"""Task `ordering_summary`: fill and flops of direct-solver orderings (idea 029).

Each run dir is one graph setting (dim, side, rewire fraction q) with several `direct`
methods that differ only in the fill-reducing ordering. Per seed, the ratios of Cholesky
nnz(L), Cholesky factor flops and factor wall time between every method and the reference
methods are formed first (paired: same matrix), then averaged over seeds. Also checks that
every ordering picked the exact best candidate. Writes ordering_summary.{json,md,pdf} into
`out_dir` (default: first run dir).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.analysis.summarize import load_records  # noqa: E402
from src.utils.io import write_json  # noqa: E402

FIELDS = ["chol_nnz", "chol_factor_flops", "factor_seconds", "direct_flops"]


def _value(r: dict[str, Any], f: str) -> float:
    """Record field; direct_flops is derived: Cholesky factor flops plus one forward and one
    back solve per candidate (4 nnz(L) - 2n each, as in cholesky_flop_counts), i.e. the direct
    cost of the report's cost table."""
    if f == "direct_flops":
        solve = 4.0 * float(r["chol_nnz"]) - 2.0 * float(r["n"])
        return float(r["chol_factor_flops"]) + float(r["solves"]) * solve
    return float(r[f])


def _mean_std(v: list[float]) -> list[float]:
    a = np.asarray(v, dtype=float)
    return [float(a.mean()), float(a.std(ddof=0))]


def setting(run_dir: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    """(dim, side, q) of a run dir: dim/side from its resolved config, q from the records
    (q is a sweep key, so cfg.json only holds the base value); graphs without rewiring
    (kind grid, no sweep) have q = 0."""
    g = json.loads((run_dir / "cfg.json").read_text())["problem"]["graph"]
    qs = {float(r.get("graph.rewire_frac", g.get("rewire_frac", 0.0))) for r in records}
    if len(qs) != 1:
        raise ValueError(f"{run_dir}: expected one rewire_frac, got {sorted(qs)}")
    return {"dim": int(g.get("dim", 2)), "side": int(g["side"]), "q": qs.pop()}


def collect_dir(records: list[dict[str, Any]], refs: list[str]) -> dict[str, Any]:
    """Per-method means and paired ratios (method / ref) over seeds for one run dir."""
    by_seed: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_seed[int(r["seed"])][r["method"]] = r
    acc: dict[str, list[float]] = defaultdict(list)
    for meths in by_seed.values():
        for m, r in meths.items():
            acc[f"{m}.best"].append(float(r["is_best"]))
            for f in FIELDS:
                acc[f"{m}.{f}"].append(_value(r, f))
            for ref in refs:
                if ref in meths and ref != m:
                    for f in FIELDS:
                        acc[f"{m}/{ref}.{f}"].append(_value(r, f) / _value(meths[ref], f))
    out: dict[str, Any] = {k: _mean_std(v) for k, v in acc.items()}
    out["n_seeds"] = len(by_seed)
    out["n"] = int(records[0]["n"])
    return out


def to_markdown(rows: list[dict[str, Any]], methods: list[str], refs: list[str]) -> str:
    # each unordered pair once: a method is compared only to references listed before it
    ratio_cols = [(m, ref) for ref in refs for m in methods
                  if m != ref and not (m in refs and refs.index(m) < refs.index(ref))]  # fmt: skip
    head = "| dim | side | n | q | seeds | " + " | ".join(f"nnz(L) {m}" for m in methods)
    head += " | " + " | ".join(f"nnz {m}/{ref}" for m, ref in ratio_cols)
    head += " | " + " | ".join(f"flops {m}/{ref}" for m, ref in ratio_cols)
    head += " | " + " | ".join(f"factor time {m}/{ref}" for m, ref in ratio_cols)
    head += (
        " | " + " | ".join(f"direct flops {m}/{ref}" for m, ref in ratio_cols) + " | all exact |"
    )
    ncol = head.count("|") - 1
    lines = [head, "|" + "---|" * ncol]
    for s in rows:
        cells = [str(s["dim"]), str(s["side"]), str(s["n"]), f"{s['q']:g}", str(s["n_seeds"])]
        cells += [f"{s[f'{m}.chol_nnz'][0]:.3g}" for m in methods]
        for f in FIELDS:
            cells += [
                f"{s[f'{m}/{ref}.{f}'][0]:.3f} ± {s[f'{m}/{ref}.{f}'][1]:.3f}"
                for m, ref in ratio_cols
            ]
        cells.append(str(all(s[f"{m}.best"][0] == 1.0 for m in methods)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot(
    rows: list[dict[str, Any]], methods: list[str], ref: str, path: Path, x_axis: str = "q"
) -> None:
    """Paired nnz(L) and flop ratios vs ref. x_axis "q": against q, one line per (dim, side)
    and method; x_axis "n": against n, one line per (dim, q) and method."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    if x_axis == "n":
        by_q: dict[tuple[int, float], list[dict[str, Any]]] = defaultdict(list)
        for s in rows:
            by_q[(s["dim"], s["q"])].append(s)
        for (dim, q), ss in sorted(by_q.items()):
            ss = sorted(ss, key=lambda s: s["n"])
            for ax, f in zip(axes, ("chol_nnz", "chol_factor_flops"), strict=True):
                for m in methods:
                    if m != ref:
                        y = [s[f"{m}/{ref}.{f}"][0] for s in ss]
                        ax.plot([s["n"] for s in ss], y, "o-", label=f"{m} {dim}D q {q:g}")
        for ax, lab in zip(axes, ("nnz(L)", "Cholesky flops"), strict=True):
            ax.axhline(1.0, color="k", lw=0.6)
            ax.set(xscale="log", xlabel="n (grid nodes)", ylabel=f"{lab} / {ref}")
        axes[0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return
    groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for s in rows:
        groups[(s["dim"], s["side"])].append(s)
    for (dim, side), ss in sorted(groups.items()):
        ss = sorted(ss, key=lambda s: s["q"])
        x = [max(s["q"], 3e-3) for s in ss]  # q = 0 drawn at 3e-3 on the log axis
        for ax, f in zip(axes, ("chol_nnz", "chol_factor_flops"), strict=True):
            for m in methods:
                if m == ref:
                    continue
                y = [s[f"{m}/{ref}.{f}"][0] for s in ss]
                ax.plot(x, y, "o-" if "torus" in m else "s--", label=f"{m} {dim}D side {side}")
    for ax, lab in zip(axes, ("nnz(L)", "Cholesky flops"), strict=True):
        ax.axhline(1.0, color="k", lw=0.6)
        ax.set(xscale="log", xlabel="rewire fraction q (q=0 at 3e-3)", ylabel=f"{lab} / {ref}")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg: dict[str, Any], run_dir: Path | None) -> None:
    dirs = [Path(d) for d in cfg["run_dirs"]]
    refs = list(cfg.get("references", ["direct_mmd", "direct_ndgrid"]))
    out = Path(cfg.get("out_dir") or dirs[0])
    rows = []
    for d in dirs:
        recs = load_records(d)
        rows.append(setting(d, recs) | collect_dir(recs, refs) | {"run_dir": str(d)})
    rows.sort(key=lambda s: (s["dim"], s["side"], s["q"]))
    methods = list(dict.fromkeys(r["method"] for r in load_records(dirs[0])))
    write_json(out / "ordering_summary.json", rows)
    md = to_markdown(rows, methods, refs)
    (out / "ordering_summary.md").write_text(md)
    plot(rows, methods, refs[0], out / "ordering_summary.pdf", str(cfg.get("x_axis", "q")))
    print(md)
