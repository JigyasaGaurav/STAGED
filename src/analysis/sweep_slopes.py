"""Task `sweep_slopes`: growth of a per-candidate metric along one numeric sweep key.

For each run dir and method, averages `metric` (a record field; `work_per_candidate` is
work_equiv / n_candidates) over seeds per value of `key`, fits the log-log slope of
metric vs (key + key_offset) by least squares, and plots metric vs key on log-log axes
(one panel per run dir). With key = graph.side and key_offset = -1 the x value is the
grid's 1/h, so a slope of 1 means "grows like h^-1".

Writes sweep_slopes_<metric>.{json,md} and sweep_<metric>.pdf into `out_dir` (default: first
run dir).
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

COLORS = ["#2CA02C", "#4C72B0", "#DD8452", "#9467BD", "#8C564B"]


def metric_value(r: dict[str, Any], metric: str) -> float | None:
    if metric == "work_per_candidate":
        return r["work_equiv"] / r["n_candidates"]
    v = r.get(metric)
    return None if v is None else float(v)


def mean_by_key(
    records: list[dict[str, Any]], key: str, metric: str, methods: list[str] | None
) -> dict[str, dict[float, float]]:
    """method -> {key value: mean metric over seeds}; records without the metric are skipped."""
    acc: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if methods and r["method"] not in methods:
            continue
        v = metric_value(r, metric)
        if v is not None:
            acc[r["method"]][float(r[key])].append(v)
    return {m: {k: float(np.mean(v)) for k, v in sorted(d.items())} for m, d in acc.items()}


def loglog_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of log y vs log x (needs >= 2 points, all positive)."""
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def run(cfg: dict[str, Any], run_dir: Path | None) -> None:
    key, metric = cfg["key"], cfg.get("metric", "work_per_candidate")
    offset = float(cfg.get("key_offset", 0.0))
    methods = list(cfg.get("methods") or [])
    run_dirs = [Path(d) for d in cfg["run_dirs"]]
    table: list[dict[str, Any]] = []
    curves: dict[str, dict[str, dict[float, float]]] = {}
    for rd in run_dirs:
        means = mean_by_key(load_records(rd), key, metric, methods)
        curves[rd.name] = means
        for m, d in means.items():
            x = np.array(list(d)) + offset
            y = np.array(list(d.values()))
            ok = (x > 0) & (y > 0)
            slope = loglog_slope(x[ok], y[ok]) if ok.sum() >= 2 else float("nan")
            first, last = y[0], y[-1]
            table.append(
                {
                    "run": rd.name,
                    "method": m,
                    "slope": slope,
                    "first": float(first),
                    "last": float(last),
                    "growth": float(last / first) if first else float("nan"),
                    "values": {str(k): v for k, v in d.items()},
                }
            )
    out_dir = Path(cfg.get("out_dir") or run_dirs[0])
    write_json(
        out_dir / f"sweep_slopes_{metric}.json",
        {
            "key": key,
            "key_offset": offset,
            "metric": metric,
            "run_dirs": [str(d) for d in run_dirs],
            "rows": table,
        },
    )
    lines = [
        f"# {metric} vs {key} (x = {key} + {offset:g}), log-log slopes",
        "",
        "| run | method | first | last | growth | slope |",
        "|---|---|---|---|---|---|",
    ]
    for t in table:
        lines.append(
            f"| {t['run']} | {t['method']} | {t['first']:.1f} | {t['last']:.1f} | "
            f"{t['growth']:.2f} | {t['slope']:.3f} |"
        )
    (out_dir / f"sweep_slopes_{metric}.md").write_text("\n".join(lines) + "\n")
    _plot(curves, key, offset, metric, out_dir / f"sweep_{metric}.pdf")
    print(f"sweep_slopes: {len(table)} curves -> {out_dir}", flush=True)


def _plot(curves: dict, key: str, offset: float, metric: str, path: Path) -> None:
    names = list(curves)
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.0), squeeze=False)
    methods = sorted({m for c in curves.values() for m in c})
    for ax, name in zip(axes[0], names, strict=True):
        for i, m in enumerate(methods):
            d = curves[name].get(m)
            if d:
                x = np.array(list(d)) + offset
                ax.loglog(x, list(d.values()), "o-", color=COLORS[i % len(COLORS)], label=m, ms=3)
        ax.set_title(name, fontsize=8)
        ax.set_xlabel(f"{key} + {offset:g}" if offset else key)
    axes[0][0].set_ylabel(metric)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
