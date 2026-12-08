"""Station splits for the held-out temperature experiments (043/075/079).

Modes (config `split.mode`):
- `random` (043 default): one permutation; first n_targets are targets T, next n_existing are the
  existing observations O, the rest is the candidate pool P.
- `region` (079, Codex 12-07f idea 2): a contiguous observation gap. The n_region stations nearest
  a random center station form the region; inside it, n_targets random targets and the rest as
  pool. Outside stations within buffer_km of any region station are hidden (neither observed nor
  targets); all other outside stations are existing observations.
- `scattered` (079 control): draws the region split first (same rng calls, so the counts match the
  region case of the same seed), then a fresh random T, P, O with exactly those counts.
"""

from __future__ import annotations

from typing import Any

import numpy as np

SPLIT_MODES = ("random", "region", "scattered")


def station_split(
    rng: np.random.Generator, pts: np.ndarray, sc: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """(T, O, P, info) as sorted index arrays into the m stations; pts (m, 2) in km."""
    m = pts.shape[0]
    mode = str(sc.get("mode", "random"))
    nt = int(sc["n_targets"])
    if mode == "random":
        perm = rng.permutation(m)
        no = int(sc["n_existing"])
        return np.sort(perm[:nt]), np.sort(perm[nt : nt + no]), np.sort(perm[nt + no :]), {}
    if mode not in SPLIT_MODES:
        raise ValueError(f"unknown split mode {mode!r}; choose from {SPLIT_MODES}")
    nr, buf = int(sc["n_region"]), float(sc.get("buffer_km", 0.0))
    if not nt < nr <= m:
        raise ValueError("need n_targets < n_region <= m")
    c = int(rng.integers(m))
    d = np.linalg.norm(pts - pts[c], axis=1)  # (m,) km to the center
    region = np.argsort(d, kind="stable")[:nr]
    rp = rng.permutation(region)
    T, P = rp[:nt], rp[nt:]
    outside = np.setdiff1d(np.arange(m), region)
    dmin = np.min(np.linalg.norm(pts[outside, None, :] - pts[None, region, :], axis=2), axis=1)
    obs, hidden = outside[dmin > buf], outside[dmin <= buf]
    info = {"center": c, "radius_km": float(d[region].max()), "n_hidden": int(hidden.size)}
    if mode == "scattered":
        perm = rng.permutation(m)
        T, P = perm[:nt], perm[nt : nt + P.size]
        obs = perm[nt + P.size : nt + P.size + obs.size]
    info.update({"n_obs0": int(obs.size), "n_pool": int(P.size)})
    return np.sort(T), np.sort(obs), np.sort(P), info
