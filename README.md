# STAGED

**Structure-Aware Gaussian Fields Experimental Design**

STAGED places sensors to reduce prediction variance on a graph Gaussian field. It
uses score bounds and sparse linear solves to recover the greedy choice with less
work. It also reuses calculations across sensor selections.

## Setup

```bash
uv sync --locked
uv run --locked pytest
```

## Running

Everything runs through one entry point and a config file:

```bash
uv run python main.py --config configs/ideas/certified-pcg/pilot_grid12.yaml
uv run python main.py --config configs/ideas/certified-pcg/pilot_grid12.yaml seeds=[3407] gp.tau=0.2
```

Outputs go to `results/<idea>/<YYYYMMDD>/<exp_name>/` with `cfg.json` and `metrics.jsonl`.

## Layout

- `src/graphs` graph families (weighted grid, k-NN)
- `src/gp` graph GP precision and prospective updates
- `src/solvers` block PCG, preconditioners, sparse direct baseline
- `src/acquisition` scores, certified intervals, selection methods
- `src/experiments` task runners
- `src/analysis` summaries and plots
- `configs/` one YAML per experiment
