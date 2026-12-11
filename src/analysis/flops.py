"""Per-step flop estimates for every selector on one scale (012 model, plus recycling).

- PCG (cold or recycled): 2 nnz(A) work_equiv + vec_flops n matvecs (vector updates and the
  Jacobi apply, about 11 n per column iteration), plus a preconditioner's one-time
  `precond_setup_flops` if recorded (support-graph factor). A warm recycled step also pays the
  Sherman-Morrison update of iterates X and residuals R: two (n, m) outer products, 4 n m.
- Woodbury direct: the recorded `chol_flops` (Cholesky factor + one dense-RHS solve per column
  on refactor steps, 2 n m rank-1 column update on warm steps).
Records without enough fields (e.g. the exact reference) get flops = nan.
"""

from __future__ import annotations

from typing import Any


def step_flops(r: dict[str, Any], vec_flops: float) -> float:
    """Flop estimate for one selector record (one greedy step)."""
    if "chol_flops" in r:
        return float(r["chol_flops"])
    if r.get("work_equiv", 0.0) <= 0.0:
        return float("nan")  # exact reference / direct without a flop model
    n = float(r["n"])
    f = 2.0 * float(r["nnz"]) * float(r["work_equiv"]) + vec_flops * n * float(r["matvecs"])
    f += float(r.get("precond_setup_flops", 0.0))  # e.g. support preconditioner factor
    if r.get("warm", False):  # X and R recycled: m = candidates of the previous step
        f += 4.0 * n * (float(r["n_candidates"]) + 1.0)
    return f


def add_flops(records: list[dict[str, Any]], vec_flops: float) -> list[dict[str, Any]]:
    """Copy of records with a `flops` field (see module docstring)."""
    return [{**r, "flops": step_flops(r, vec_flops)} for r in records]
