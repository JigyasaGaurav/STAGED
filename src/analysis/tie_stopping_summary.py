"""Task `tie_stopping_summary` (072): aggregate `tie_stopping` and shared-path `acquire` runs.

Config: `run_dirs`, `reference` (method name, default strict). Per run dir writes
tie_stopping_summary.{json,md,pdf} beside the metrics: per method, paired with the reference on the
same seeds, total matvecs ratio (per seed, mean/min/max), share of steps stopped by each rule,
max own-state step regret, path F ratio (panel runs) and plug-in vs exact tie tolerance.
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

from src.utils.io import write_json  # noqa: E402


def _rows(run_dir: Path) -> tuple[list[dict[str, Any]], str]:
    """Normalized step rows: seed, method, step, matvecs, status, step_regret (+ tie fields)."""
    rows = [json.loads(x) for p in sorted(run_dir.glob("metrics*.jsonl")) for x in p.open()]
    if rows and rows[0].get("kind") in ("step", "path"):  # tie_stopping panel task
        return [r for r in rows if r["kind"] in ("step", "path")], "panel"
    out = [{**r, "kind": "step", "step_regret": r["rel_regret"]}  # acquire shared-path rows
           for r in rows if r["method"] != "direct_lu"]  # fmt: skip
    return out, "acquire"


def summarize(rows: list[dict[str, Any]], reference: str) -> dict[str, Any]:
    steps = [r for r in rows if r["kind"] == "step"]
    tot: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for r in steps:
        tot[r["method"]][r["seed"]] += int(r["matvecs"])
    F = {(r["method"], r["seed"]): r["F"] for r in rows if r["kind"] == "path"}
    ref = tot[reference]
    out = []
    for meth in tot:
        seeds = sorted(set(tot[meth]) & set(ref))
        ratio = np.array([tot[meth][s] / ref[s] for s in seeds])  # (n_seeds,)
        ms = [r for r in steps if r["method"] == meth]
        status = defaultdict(int)
        for r in ms:
            status[r["status"]] += 1
        reg = np.array([r["step_regret"] for r in ms if r.get("step_regret") is not None])
        tie = [(r["tie_tol"], r["tie_tol_exact"]) for r in ms if r.get("tie_tol_exact")]
        cell = {"method": meth, "n_seeds": len(seeds), "matvec_ratio_mean": float(ratio.mean()),
                "matvec_ratio_min": float(ratio.min()), "matvec_ratio_max": float(ratio.max()),
                "ratio_per_seed": dict(zip(seeds, ratio.tolist(), strict=True)),
                "tie_matvec_share": float(sum(r.get("tie_matvecs", 0) for r in ms)
                                          / max(sum(int(r["matvecs"]) for r in ms), 1)),
                "status": dict(status), "n_steps": len(ms),
                "step_regret_max": float(reg.max()) if reg.size else None,
                "steps_wrong": int(np.sum(reg > 0)) if reg.size else None}  # fmt: skip
        if F:
            fr = [F[(meth, s)] / F[(reference, s)] for s in seeds if (meth, s) in F]
            cell["F_ratio_min"] = float(min(fr)) if fr else None
        if tie:
            t = np.array(tie)  # (n, 2) plug-in, exact
            cell["tie_tol_rel_err_max"] = float(np.max(np.abs(t[:, 0] - t[:, 1]) / t[:, 1]))
        out.append(cell)
    return {"reference": reference, "methods": out}


def _markdown(s: dict[str, Any], name: str) -> str:
    head = ("| method | matvecs / ref mean [min, max] | tie share | statuses | wrong steps "
            "| max step regret | F ratio min |")  # fmt: skip
    lines = [f"# tie_stopping summary: {name}", "", f"Reference: {s['reference']} (paired seeds)",
             "", head, "|---|---|---|---|---|---|---|"]  # fmt: skip
    for c in s["methods"]:
        st = ", ".join(f"{k} {v}" for k, v in sorted(c["status"].items()))
        reg = "-" if c["step_regret_max"] is None else f"{c['step_regret_max']:.2e}"
        fr = c.get("F_ratio_min")
        lines.append(
            f"| {c['method']} | {c['matvec_ratio_mean']:.3f} [{c['matvec_ratio_min']:.3f}, "
            f"{c['matvec_ratio_max']:.3f}] | {c['tie_matvec_share']:.3f} | {st} | "
            f"{c['steps_wrong']}/{c['n_steps']} | {reg} | {'-' if fr is None else f'{fr:.5f}'} |"
        )
    return "\n".join(lines) + "\n"


def _plot(s: dict[str, Any], path: Path) -> None:
    cells = s["methods"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i, c in enumerate(cells):
        r = list(c["ratio_per_seed"].values())
        ax.scatter([i] * len(r), r, s=14, color="0.4")
        ax.scatter([i], [c["matvec_ratio_mean"]], marker="_", s=300, color="C0")
    ax.axhline(1.0, color="0.7", lw=0.8)
    ax.set_xticks(range(len(cells)), [c["method"] for c in cells], rotation=30, ha="right")
    ax.set_ylabel(f"total matvecs / {s['reference']}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg: dict[str, Any], run_dir: Path | None = None) -> None:
    for d in [Path(p) for p in cfg["run_dirs"]]:
        rows, _ = _rows(d)
        s = summarize(rows, cfg.get("reference", "strict"))
        write_json(d / "tie_stopping_summary.json", s)
        (d / "tie_stopping_summary.md").write_text(_markdown(s, d.name))
        _plot(s, d / "tie_stopping_summary.pdf")
        print((d / "tie_stopping_summary.md").read_text(), flush=True)
