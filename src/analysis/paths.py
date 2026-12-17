"""Task `path_analysis`: do per-step selection errors compound along a method's own path?

Reads paths*.jsonl (written by `acquire` with `greedy_mode: own_path`). Each record holds
one method's own greedy path on one instance: exact value of every pick, cumulative value,
and the exact greedy path's cumulative value. Relative path regret after step t is

    rho_t = (V_ref(t) - V_method(t)) / V_ref(t),    V(t) = sum_{s<=t} g_s(pick_s),

where V is the exact target-variance reduction of the picked set (the greedy scores
telescope). rho_t can be negative: greedy is not optimal, so another path can do better.
Per (sweep point, method) it reports the rate of instances whose path is exact (|rho_t| <=
tol at every t), the rate with rho_0 > tol (wrong first pick), the rate with rho_final > tol,
and mean/max rho at step 0 and at the last step. Outputs path_analysis.{md,json,pdf}.

Newer records also hold `own_rel_regret[t] = (max_i g_t(i) - g_t(pick_t)) / max_i g_t(i)` in the
method's own state: the only per-step quantity a certificate guarantees (<= eps_rel for an
eps-certified selector). It splits a deviating path into "made a wrong pick at some step"
(own regret > tol) and "inherited": every pick was best in its own state, the path still differs
(possible after a within-eps swap). These columns are NaN for records without the field.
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


def dedupe(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the last record per (point, seed, method): a resumed point rewrites its paths."""
    last: dict[tuple, dict[str, Any]] = {}
    for r in records:
        last[(r["point"], r["seed"], r["method"])] = r
    return list(last.values())


def own_state_stats(rs: list[dict[str, Any]], rho: np.ndarray, tol: float) -> dict[str, float]:
    """Per-step own-state regret: wrong-pick rate, max regret, inherited-deviation rate."""
    if not all("own_rel_regret" in r for r in rs):
        nan = float("nan")
        return {"wrong_pick_rate": nan, "own_regret_max": nan, "inherited_rate": nan}
    own = np.array([r["own_rel_regret"] for r in rs])  # (instances, steps)
    wrong = np.any(own > tol, axis=1)
    deviates = np.any(np.abs(rho) > tol, axis=1)
    return {
        "wrong_pick_rate": float(np.mean(wrong)),
        "own_regret_max": float(own.max()),
        "inherited_rate": float(np.mean(deviates & ~wrong)),
    }


def analyze(records: list[dict[str, Any]], sweep_keys: list[str], tol: float) -> list[dict]:
    cells: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        cells[(tuple(r.get(k) for k in sweep_keys), r["method"])].append(r)
    rows = []
    for (params, method), rs in sorted(cells.items(), key=lambda kv: str(kv[0])):
        rho = np.array([r["rel_path_regret"] for r in rs])  # (instances, steps)
        rows.append({
            **dict(zip(sweep_keys, params, strict=True)), "method": method, "n": len(rs),
            "steps": int(rho.shape[1]),
            "exact_path_rate": float(np.mean(np.all(np.abs(rho) <= tol, axis=1))),
            "wrong_first_rate": float(np.mean(rho[:, 0] > tol)),
            "worse_final_rate": float(np.mean(rho[:, -1] > tol)),
            "rho0_mean": float(rho[:, 0].mean()), "rho0_max": float(rho[:, 0].max()),
            "rho_final_mean": float(rho[:, -1].mean()), "rho_final_max": float(rho[:, -1].max()),
            "rho_final_min": float(rho[:, -1].min()),
            "path_work_median": float(np.median([r["path_work_equiv"] for r in rs])),
            **own_state_stats(rs, rho, tol),
        })  # fmt: skip
    return rows


def to_markdown(rows: list[dict[str, Any]], sweep_keys: list[str], name: str, tol: float) -> str:
    head = [*sweep_keys, "method", "n", "exact path", "wrong 1st", "worse final",
            "rho0 mean", "rho0 max", "rho_T mean", "rho_T max", "rho_T min",
            "wrong pick (any t)", "own regret max", "inherited dev.", "work (med)"]  # fmt: skip
    lines = [
        f"# Own-path analysis ({name})", "",
        f"rho_t = relative shortfall of the cumulative exact variance reduction vs the exact "
        f"greedy path; tol = {tol:g}. T = last step.", "",
        "| " + " | ".join(head) + " |", "|" + "---|" * len(head),
    ]  # fmt: skip
    for r in rows:
        cells = [*(str(r[k]) for k in sweep_keys), r["method"], str(r["n"]),
                 f"{r['exact_path_rate']:.2f}", f"{r['wrong_first_rate']:.2f}",
                 f"{r['worse_final_rate']:.2f}", f"{r['rho0_mean']:.1e}", f"{r['rho0_max']:.1e}",
                 f"{r['rho_final_mean']:.1e}", f"{r['rho_final_max']:.1e}",
                 f"{r['rho_final_min']:.1e}", f"{r['wrong_pick_rate']:.2f}",
                 f"{r['own_regret_max']:.1e}", f"{r['inherited_rate']:.2f}",
                 f"{r['path_work_median']:.0f}"]  # fmt: skip
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot(rows: list[dict[str, Any]], x_key: str, sweep_keys: list[str], out: Path,
         floor: float) -> None:  # fmt: skip
    """Final mean / max path regret vs the x sweep key, one panel per remaining sweep point."""
    other = [k for k in sweep_keys if k != x_key]
    panels = sorted({tuple(r[k] for k in other) for r in rows}, key=str)
    methods = sorted({r["method"] for r in rows})
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), squeeze=False)
    for ax, pv in zip(axes[0], panels, strict=True):
        for i, m in enumerate(methods):
            rs = sorted((r for r in rows if r["method"] == m
                         and tuple(r[k] for k in other) == pv), key=lambda r: r[x_key])  # fmt: skip
            x = [max(r[x_key], floor) for r in rs]
            ax.plot(x, [max(r["rho_final_max"], floor) for r in rs], marker="o",
                    color=f"C{i % 10}", label=m)  # fmt: skip
            ax.plot(x, [max(r["rho_final_mean"], floor) for r in rs], ls=":", color=f"C{i % 10}")
        ax.set(xscale="log", yscale="log", xlabel=f"{x_key} (0 drawn at {floor:g})",
               ylabel="final rel. path regret (max: solid, mean: dotted)",
               title=", ".join(f"{k}={v}" for k, v in zip(other, pv, strict=True)))  # fmt: skip
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "path_analysis.pdf")
    plt.close(fig)


def run(cfg: dict[str, Any], run_dir: Path | None) -> None:
    tol = float(cfg.get("regret_tol", 1e-8))
    for rd in (Path(d) for d in cfg["run_dirs"]):
        run_cfg = json.loads((rd / "cfg.json").read_text())
        keys = list(run_cfg.get("sweep") or {})
        rows = analyze(dedupe(load_records(rd, "paths*.jsonl")), keys, tol)
        write_json(rd / "path_analysis.json", {"regret_tol": tol, "rows": rows})
        md = to_markdown(rows, keys, rd.name, tol)
        (rd / "path_analysis.md").write_text(md)
        if cfg.get("plots", True) and cfg.get("x_key") in keys:
            plot(rows, cfg["x_key"], keys, rd, float(cfg.get("plot_floor", 1e-12)))
        print(md)
