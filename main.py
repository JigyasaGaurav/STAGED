"""Single entry point for STAGED experiments.

    uv run python main.py --config configs/<task>/<file>.yaml [key.sub=value ...]

The config's `task` field picks what runs; outputs go to
results/<output.idea>/<YYYYMMDD>/<output.exp_name>/ with the resolved cfg.json.
"""

from __future__ import annotations

import argparse
import sys

from src.utils.config import load_config
from src.utils.io import make_run_dir


def _selinv_greedy(cfg, run_dir):
    from src.experiments.selinv_greedy import run

    run(cfg, run_dir)


def _swap_audit(cfg, run_dir):
    from src.experiments.swap_audit import run

    run(cfg, run_dir)


def _swap_audit_summary(cfg, run_dir):
    from src.analysis.swap_audit_summary import run

    run(cfg, run_dir)


def _selinv_screen(cfg, run_dir):
    from src.experiments.selinv_screen import run

    run(cfg, run_dir)


def _selinv_summary(cfg, run_dir):
    from src.analysis.selinv_summary import run

    run(cfg, run_dir)


def _acquire(cfg, run_dir):
    from src.experiments.acquire import run

    run(cfg, run_dir)


def _summarize(cfg, run_dir):
    from src.analysis.summarize import run

    run(cfg, run_dir)


def _compare(cfg, run_dir):
    from src.analysis.compare import run

    run(cfg, run_dir)


def _tracker(cfg, run_dir):
    from src.tracker.build import run

    run(cfg, run_dir)


def _crossover(cfg, run_dir):
    from src.analysis.crossover import run

    run(cfg, run_dir)


def _sweep_slopes(cfg, run_dir):
    from src.analysis.sweep_slopes import run

    run(cfg, run_dir)


def _geometry_summary(cfg, run_dir):
    from src.analysis.geometry_summary import run

    run(cfg, run_dir)


def _ordering_summary(cfg, run_dir):
    from src.analysis.ordering_summary import run

    run(cfg, run_dir)


def _global_bound(cfg, run_dir):
    from src.experiments.global_bound import run

    run(cfg, run_dir)


def _long_edge_summary(cfg, run_dir):
    from src.analysis.long_edge_summary import run

    run(cfg, run_dir)


def _global_summary(cfg, run_dir):
    from src.analysis.global_summary import run

    run(cfg, run_dir)


def _method_ratio_summary(cfg, run_dir):
    from src.analysis.method_ratio_summary import run

    run(cfg, run_dir)


def _edge_profile(cfg, run_dir):
    from src.analysis.edge_profile import run

    run(cfg, run_dir)


def _bucket_screen(cfg, run_dir):
    from src.experiments.bucket_screen import run

    run(cfg, run_dir)


def _bucket_greedy(cfg, run_dir):
    from src.experiments.bucket_greedy import run

    run(cfg, run_dir)


def _bucket_screen_summary(cfg, run_dir):
    from src.analysis.bucket_screen_summary import run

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


def _block_bootstrap(cfg, run_dir):
    from src.analysis.block_bootstrap import run

    run(cfg, run_dir)


def _heldout_summary(cfg, run_dir):
    from src.analysis.heldout_summary import run

    run(cfg, run_dir)


def _heldout_compare(cfg, run_dir):
    from src.analysis.heldout_compare import run

    run(cfg, run_dir)


def _split_gap_summary(cfg, run_dir):
    from src.analysis.split_gap_summary import run

    run(cfg, run_dir)


def _failure_summary(cfg, run_dir):
    from src.analysis.failure_summary import run

    run(cfg, run_dir)


def _cost(cfg, run_dir):
    from src.analysis.cost import run

    run(cfg, run_dir)


TASKS = {
    "cost_table": _cost,
    "tracker": _tracker,
    "failure_audit": _failure_audit,
    "failure_summary": _failure_summary,
    "realized_benefit": _realized_benefit,
    "heldout_temps": _heldout_temps,
    "block_bootstrap": _block_bootstrap,
    "heldout_summary": _heldout_summary,
    "heldout_compare": _heldout_compare,
    "split_gap_summary": _split_gap_summary,
    "realized_summary": _realized_summary,
    "gap_analysis": _gap_analysis,
    "path_analysis": _path_analysis,
    "global_summary": _global_summary,
    "global_bound": _global_bound,
    "acquire": _acquire,
    "bucket_screen": _bucket_screen,
    "bucket_greedy": _bucket_greedy,
    "bucket_screen_summary": _bucket_screen_summary,
    "selinv_screen": _selinv_screen,
    "selinv_greedy": _selinv_greedy,
    "swap_audit": _swap_audit,
    "swap_audit_summary": _swap_audit_summary,
    "selinv_summary": _selinv_summary,
    "summarize": _summarize,
    "compare": _compare,
    "crossover": _crossover,
    "sweep_slopes": _sweep_slopes,
    "geometry_summary": _geometry_summary,
    "ordering_summary": _ordering_summary,
    "long_edge_summary": _long_edge_summary,
    "method_ratio_summary": _method_ratio_summary,
    "edge_profile": _edge_profile,
}
ANALYSIS_TASKS = {
    "cost_table",
    "tracker",
    "block_bootstrap",
    "gap_analysis",
    "path_analysis",
    "failure_summary",
    "realized_summary",
    "heldout_summary",
    "split_gap_summary",
    "heldout_compare",
    "global_summary",
    "bucket_screen_summary",
    "summarize",
    "selinv_summary",
    "swap_audit_summary",
    "compare",
    "crossover",
    "sweep_slopes",
    "geometry_summary",
    "ordering_summary",
    "long_edge_summary",
    "method_ratio_summary",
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
