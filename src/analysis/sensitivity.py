"""Task `sensitivity_summary`: aggregate a `sensitivity` run dir per (sweep point, jitter).

Outputs sensitivity_summary.{json,md} in the run dir:
- flip_rate: share of (seed, draw, step) states where the perturbed model's exact pick differs;
- regret of the perturbed pick under the clean model (mean over all states, mean over flipped
  states, 95th percentile, max), share of
  flipped picks that are the clean runner-up (rank 1);
- flip rate split by the clean relative top-two gap (below / above `gap_split`);
- own path: mean number of the clean picks reproduced, share of draws with the identical path.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.summarize import load_records
from src.utils.io import write_json


def summarize(records: list[dict[str, Any]], keys: list[str], gap_split: float) -> list[dict]:
    groups: dict[tuple, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["kind"] in ("same_state", "own_path"):
            groups[(*(r.get(k) for k in keys), r["jitter"])][r["kind"]].append(r)
    rows = []
    for key in sorted(groups, key=str):
        ss, own = groups[key]["same_state"], groups[key]["own_path"]
        flip = np.array([r["flip"] for r in ss])
        loss = np.array([r["rel_regret_clean"] for r in ss])
        tight = np.array([r["rel_gap_clean"] < gap_split for r in ss])
        flipped = [r for r in ss if r["flip"]]
        rows.append(
            {
                **dict(zip(keys, key[:-1], strict=True)),
                "jitter": key[-1],
                "n_states": len(ss),
                "flip_rate": float(flip.mean()),
                "flip_rate_tight": float(flip[tight].mean()) if tight.any() else None,
                "flip_rate_wide": float(flip[~tight].mean()) if (~tight).any() else None,
                "share_tight": float(tight.mean()),
                "regret_mean": float(loss.mean()),
                "regret_p95": float(np.percentile(loss, 95)),
                "regret_max": float(loss.max()),
                # mean over flipped picks only (regret_mean averages over every state, flips or not)
                "regret_mean_flipped": float(loss[flip].mean()) if flip.any() else None,
                "flips_to_runner_up": (
                    float(np.mean([r["rank_clean"] == 1 for r in flipped])) if flipped else None
                ),
                "n_paths": len(own),
                "own_path_n_same_mean": float(np.mean([r["n_same"] for r in own])),
                "own_path_identical": float(np.mean([r["identical"] for r in own])),
            }
        )
    return rows


def run(cfg: dict[str, Any], run_dir: Path | None) -> None:
    rd = Path(cfg["run_dir"])
    run_cfg = json.loads((rd / "cfg.json").read_text())
    keys = list((run_cfg.get("sweep") or {}).keys())
    rows = summarize(load_records(rd), keys, float(cfg.get("gap_split", 1e-3)))
    write_json(
        rd / "sensitivity_summary.json", {"gap_split": cfg.get("gap_split", 1e-3), "rows": rows}
    )
    cols = [
        *keys,
        "jitter",
        "n_states",
        "flip_rate",
        "flip_rate_tight",
        "flip_rate_wide",
        "share_tight",
        "regret_mean",
        "regret_mean_flipped",
        "regret_p95",
        "regret_max",
        "flips_to_runner_up",
        "own_path_n_same_mean",
        "own_path_identical",
    ]
    fmt = lambda v: "-" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows]
    (rd / "sensitivity_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
