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


def _crossover(cfg, run_dir):
    from src.analysis.crossover import run

    run(cfg, run_dir)


def _sweep_slopes(cfg, run_dir):
    from src.analysis.sweep_slopes import run

    run(cfg, run_dir)


def _polish_horizon(cfg, run_dir):
    from src.analysis.polish_horizon import run

    run(cfg, run_dir)


def _block_cg(cfg, run_dir):
    from src.experiments.block_cg_study import run

    run(cfg, run_dir)


def _block_cg_summary(cfg, run_dir):
    from src.analysis.block_cg_summary import run

    run(cfg, run_dir)


def _precond_compare(cfg, run_dir):
    from src.analysis.precond_compare import run

    run(cfg, run_dir)


TASKS = {
    "acquire": _acquire,
    "block_cg": _block_cg,
    "block_cg_summary": _block_cg_summary,
    "precond_compare": _precond_compare,
    "summarize": _summarize,
    "compare": _compare,
    "crossover": _crossover,
    "sweep_slopes": _sweep_slopes,
    "polish_horizon": _polish_horizon,
}
ANALYSIS_TASKS = {
    "block_cg_summary",
    "precond_compare",
    "summarize",
    "compare",
    "crossover",
    "sweep_slopes",
    "polish_horizon",
}  # read existing run dirs; never create one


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
