"""Single entry point for every experiment.

    uv run python main.py --config configs/<task>/<file>.yaml [key.sub=value ...]

The config's `task` field picks what runs; outputs go to
results/<output.idea>/<YYYYMMDD>/<output.exp_name>/ with the resolved cfg.json.
"""

from __future__ import annotations

import argparse
import sys

from src.utils.config import load_config
from src.utils.io import make_run_dir


def _acquire(cfg, run_dir):
    from src.experiments.acquire import run

    run(cfg, run_dir)


def _summarize(cfg, run_dir):
    from src.analysis.summarize import run

    run(cfg, run_dir)


def _compare(cfg, run_dir):
    from src.analysis.compare import run

    run(cfg, run_dir)


def _gap_analysis(cfg, run_dir):
    from src.analysis.gap import run

    run(cfg, run_dir)


def _path_analysis(cfg, run_dir):
    from src.analysis.paths import run

    run(cfg, run_dir)


def _failure_audit(cfg, run_dir):
    from src.experiments.failure import run

    run(cfg, run_dir)


def _realized_benefit(cfg, run_dir):
    from src.experiments.realized import run

    run(cfg, run_dir)


def _realized_summary(cfg, run_dir):
    from src.analysis.realized_summary import run

    run(cfg, run_dir)


def _heldout_temps(cfg, run_dir):
    from src.experiments.heldout import run

    run(cfg, run_dir)


def _heldout_summary(cfg, run_dir):
    from src.analysis.heldout_summary import run

    run(cfg, run_dir)


def _heldout_compare(cfg, run_dir):
    from src.analysis.heldout_compare import run

    run(cfg, run_dir)


def _edge_sensitivity(cfg, run_dir):
    from src.experiments.edge_sensitivity import run

    run(cfg, run_dir)


def _edge_sensitivity_summary(cfg, run_dir):
    from src.analysis.edge_sensitivity_summary import run

    run(cfg, run_dir)


def _tie_stopping(cfg, run_dir):
    from src.experiments.tie_stopping import run

    run(cfg, run_dir)


def _tie_stopping_summary(cfg, run_dir):
    from src.analysis.tie_stopping_summary import run

    run(cfg, run_dir)


def _failure_summary(cfg, run_dir):
    from src.analysis.failure_summary import run

    run(cfg, run_dir)


TASKS = {
    "acquire": _acquire,
    "failure_audit": _failure_audit,
    "failure_summary": _failure_summary,
    "realized_benefit": _realized_benefit,
    "heldout_temps": _heldout_temps,
    "edge_sensitivity": _edge_sensitivity,
    "edge_sensitivity_summary": _edge_sensitivity_summary,
    "tie_stopping": _tie_stopping,
    "tie_stopping_summary": _tie_stopping_summary,
    "heldout_summary": _heldout_summary,
    "heldout_compare": _heldout_compare,
    "realized_summary": _realized_summary,
    "summarize": _summarize,
    "compare": _compare,
    "gap_analysis": _gap_analysis,
    "path_analysis": _path_analysis,
}
# Analysis tasks read existing run dirs; they never create one.
ANALYSIS_TASKS = {
    "summarize",
    "compare",
    "gap_analysis",
    "path_analysis",
    "failure_summary",
    "realized_summary",
    "edge_sensitivity_summary",
    "tie_stopping_summary",
    "heldout_summary",
    "heldout_compare",
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="dotlist overrides, e.g. seeds=[3407]")
    ap.add_argument(
        "--prepare-only",
        action="store_true",
        help="create the run dir with cfg.json, print its path, and exit (sharded launches)",
    )
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    task = cfg["task"]
    if task not in TASKS:
        sys.exit(f"unknown task {task!r}; choose from {sorted(TASKS)}")
    if task in ANALYSIS_TASKS:
        TASKS[task](cfg, None)
        return
    run_dir = make_run_dir(cfg)
    if args.prepare_only:
        print(run_dir)
        return
    print(f"run dir: {run_dir}", flush=True)
    TASKS[task](cfg, run_dir)


if __name__ == "__main__":
    main()
