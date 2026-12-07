"""Task `heldout_temps` (043, queue 75): does the greedy design beat random designs on REAL
held-out temperatures, and does the GP predict the size of the gain?

Panel: Minnesota GHCN-Daily stations with a long TMAX record, kept if they cover >= min_coverage
of the days in both the training and the test period. Anomalies = TMAX minus each station's
training-period monthly mean (fit on train only). Graph: k-NN on the panel's coordinates
(same builder as the 011 station graph). Per tau: fit (s, sigma2) by ML on train anomalies, then
freeze everything and evaluate on the test period.
Per (tau, seed): random station split into targets T, existing observations O and pool P;
the exact greedy path on A0 = s(L + tau I) + sigma2^-1 diag(1_O) (failure.greedy_picks); for each
budget k the test MSE at T of greedy and of `n_random` random k-designs from P, plus the model's
predicted MSE (mean posterior variance at T + sigma2).
045: optional `model.common_mode` (arrowhead precision) and `model.fit_tau` (see src.gp.heldout).
110: optional `model.regions: {r, seed}`: r k-means clusters of station locations, each with its own
offset of variance v_r (ML-fit); joint precision bordered by one column per region.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from src.acquisition.failure import greedy_picks
from src.data.ghcn import parse_stations, project_km
from src.data.ghcn_daily import inventory_ids, tmax_panel
from src.gp.heldout import (
    bordered_precision,
    design_mse,
    fit_gp,
    monthly_climatology,
    prior_cov,
    region_indicator,
)
from src.gp.model import laplacian
from src.graphs.build import _finish, knn_weights
from src.utils.io import append_jsonl, seed_everything, write_json


def build_panel(pc: dict[str, Any]) -> dict[str, Any]:
    """Load, filter and center the station panel (config `panel`)."""
    ids = inventory_ids(pc["inventory"], "TMAX", int(pc["first_by"]), int(pc["last_from"]))
    with Path(pc["stations"]).open() as f:
        sids, latlon = parse_stations(f.readlines(), pc["state"])
    loc = dict(zip(sids, latlon, strict=True))
    ids = [i for i in ids if i in loc]
    dates, Y = tmax_panel(pc["daily_dir"], ids, pc["train"][0], pc["test"][1])
    dates = np.asarray(dates)
    tr = (dates >= pc["train"][0]) & (dates <= pc["train"][1])
    te = (dates >= pc["test"][0]) & (dates <= pc["test"][1])
    cov_ok = (np.mean(~np.isnan(Y[tr]), axis=0) >= pc["min_coverage"]) & (
        np.mean(~np.isnan(Y[te]), axis=0) >= pc["min_coverage"]
    )
    pts = project_km(np.array([loc[i] for i in ids]))  # (m, 2) km
    keep = []  # drop later stations within min_dist_km of a kept one (co-located sites)
    for j in np.flatnonzero(cov_ok):
        if all(np.linalg.norm(pts[j] - pts[q]) > pc["min_dist_km"] for q in keep):
            keep.append(j)
    keep = np.array(keep)
    Y, pts = Y[:, keep], pts[keep]
    months = np.array([int(d[5:7]) for d in dates])
    clim = monthly_climatology(Y[tr], months[tr])  # (12, m) from the training period only
    Yan = Y - clim[months - 1]
    return {"ids": [ids[j] for j in keep], "pts": pts, "Ytr": Yan[tr], "Yte": Yan[te],
            "n_inventory": len(ids), "n_coverage": int(cov_ok.sum())}  # fmt: skip


def _done(path: Path) -> set[tuple[float, int]]:
    if not path.exists():
        return set()
    import json

    with path.open() as f:
        return {(r["tau"], r["seed"]) for r in map(json.loads, f) if r.get("design") == "base"}


def _design_row(
    ctx: dict[str, Any], S: np.ndarray, design: str, k: int, rep: int = -1
) -> dict[str, Any]:
    """Test/train MSE at the targets and the model-predicted MSE for design S (+ existing obs)."""
    m, T, s2 = ctx["A0"].shape[0], ctx["T"], ctx["s2"]
    obs = np.sort(np.concatenate([ctx["obs0"], S])).astype(int)
    Ap = ctx["A0"] + np.diag(np.isin(np.arange(m), S) / s2)  # offset nodes never observed
    pv = np.diag(np.linalg.inv(Ap))[T]  # posterior variances at the targets
    return {"budget": k, "design": design, "rep": rep,
            "mse_test": design_mse(ctx["C"], s2, obs, T, ctx["panel"]["Yte"]),
            "mse_train": design_mse(ctx["C"], s2, obs, T, ctx["panel"]["Ytr"]),
            "pred_mse": float(pv.mean() + s2)}  # fmt: skip


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    metrics = run_dir / "metrics.jsonl"
    done = _done(metrics)
    t0 = time.perf_counter()
    panel = build_panel(cfg["panel"])
    m = len(panel["ids"])
    g = cfg["graph"]
    W = _finish(knn_weights(panel["pts"], int(g["k"]), g["lengthscale_factor"], g["bandwidth"]))
    L = laplacian(W).toarray()  # (m, m) dense: m ~ 100
    sp_cfg = cfg["split"]
    budgets = sorted(int(b) for b in cfg["budgets"])
    fits = {}
    print(f"[{time.perf_counter() - t0:6.1f}s] panel m={m}", flush=True)
    mc = cfg.get("model", {})
    common_mode, fit_tau = bool(mc.get("common_mode", False)), bool(mc.get("fit_tau", False))
    rc = mc.get("regions")  # None -> no regional modes (043/045 behaviour)
    B = None if not rc else region_indicator(panel["pts"], int(rc["r"]), int(rc.get("seed", 0)))
    if B is not None:
        sizes = B.sum(axis=0).astype(int).tolist()
        print(f"[{time.perf_counter() - t0:6.1f}s] regions sizes {sizes}", flush=True)
    for tau in [float(t) for t in cfg["taus"]]:  # fixed tau, or the initial value if fit_tau
        floor = float(cfg.get("sigma2_floor", 0.0))
        x0 = [float(v) for v in cfg.get("fit_x0", [1.0, 1.0])]
        x0 += [tau] if fit_tau else []
        x0 += [float(mc.get("v_c0", 1.0))] if common_mode else []
        x0 += [float(mc.get("v_r0", 1.0))] if B is not None else []
        fit = fit_gp(L, panel["Ytr"], tau, tuple(x0), floor, fit_tau, common_mode,
                     int(mc.get("maxiter", 400)), int(mc.get("restarts", 0)), B)  # fmt: skip
        s, s2, tau_f, v_c, v_r = fit["s"], fit["sigma2"], fit["tau"], fit["v_c"], fit["v_r"]
        fits[str(tau)] = {**fit, "nll_train": fit["nll"], "sigma2_floor": floor,
                          "common_mode": common_mode, "fit_tau": fit_tau,
                          "region_sizes": None if B is None else sizes}  # fmt: skip
        msg = f"tau {tau}: s {s:.4g} sigma2 {s2:.4g} tau_fit {tau_f:.4g} v_c {v_c:.4g}"
        msg += f" v_r {v_r:.4g} nll {fit['nll']:.1f}"
        print(f"[{time.perf_counter() - t0:6.1f}s] {msg} iters {fit['n_iter']}", flush=True)
        Q = s * (L + tau_f * np.eye(m))  # (m, m) sparse-pattern GMRF precision
        # ML can push v_c to ~0 when a tiny fitted tau already carries the common mode
        # (045 cm + tau ML); the arrowhead needs 1/v_c, so a negligible v_c means no offset node.
        # Same rule for v_r (110): a negligible regional variance means no region nodes.
        use_cm = common_mode and v_c > 1e-8
        use_reg = B is not None and v_r > 1e-8
        fits[str(tau)]["arrowhead_used"] = use_cm
        fits[str(tau)]["regions_used"] = use_reg
        cols = ([np.ones((m, 1))] if use_cm else []) + ([B] if use_reg else [])
        var = ([v_c] if use_cm else []) + ([v_r] * B.shape[1] if use_reg else [])
        # (m(+p), m(+p)); p = 1 global offset + one node per region
        Aprior = bordered_precision(Q, np.hstack(cols), np.array(var)) if cols else Q
        Cprior = prior_cov(L, tau_f, s, v_c, B, v_r)  # (m, m) f-marginal covariance
        for seed in [int(x) for x in cfg["seeds"]]:
            if (tau, seed) in done:
                continue
            rng = seed_everything(seed)
            perm = rng.permutation(m)
            nt, no = int(sp_cfg["n_targets"]), int(sp_cfg["n_existing"])
            T, obs0, P = np.sort(perm[:nt]), np.sort(perm[nt : nt + no]), np.sort(perm[nt + no :])
            # measurements touch only the first m (station) coordinates of the arrowhead
            A0 = Aprior + np.diag(np.isin(np.arange(Aprior.shape[0]), obs0) / s2)
            C0 = np.linalg.inv(A0)[:m, :m]  # (m, m) posterior covariance of f
            C0 = 0.5 * (C0 + C0.T)
            picks = greedy_picks(C0, P, T, s2, budgets[-1])

            ctx = {"A0": A0, "C": Cprior, "s2": s2, "obs0": obs0, "T": T, "panel": panel}
            key = {"tau": tau, "seed": seed}

            rows = [{**key, **_design_row(ctx, np.zeros(0, dtype=int), "base", 0)}]
            for k in budgets:
                rows.append({**key, **_design_row(ctx, np.array(picks[:k]), "greedy", k)})
                for r in range(int(cfg["n_random"])):
                    Sr = rng.choice(P, size=k, replace=False)
                    rows.append({**key, **_design_row(ctx, Sr, "random", k, r)})
            for rr in reversed(rows):  # base row last: its presence marks the point complete
                append_jsonl(metrics, rr)
            print(f"[{time.perf_counter() - t0:6.1f}s] tau {tau} seed {seed} done", flush=True)
    write_json(run_dir / "panel.json", {"m": m, "ids": panel["ids"], "fits": fits,
               "n_inventory": panel["n_inventory"], "n_coverage": panel["n_coverage"],
               "days_train": int(panel["Ytr"].shape[0]), "days_test": int(panel["Yte"].shape[0]),
               "missing_train": float(np.isnan(panel["Ytr"]).mean()),
               "missing_test": float(np.isnan(panel["Yte"]).mean())})  # fmt: skip
    write_json(run_dir / "done.json", {"seconds": time.perf_counter() - t0})
