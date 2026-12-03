"""NOAA GHCN-Daily station coordinates as a real spatial sensor layout.

Source: https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt (NOAA/NCEI, US public
domain). Fixed-width text; columns (1-based): ID 1-11, LATITUDE 13-20, LONGITUDE 22-30,
ELEVATION 32-37, STATE 39-40, NAME 42-71.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

EARTH_RADIUS_KM = 6371.0


def parse_stations(lines: list[str], state: str | None = None) -> tuple[list[str], np.ndarray]:
    """Station ids and (lat, lon) in degrees, optionally filtered by US state code."""
    ids, latlon = [], []
    for line in lines:
        if len(line) < 30:
            continue
        if state is not None and line[38:40] != state:
            continue
        ids.append(line[0:11])
        latlon.append((float(line[12:20]), float(line[21:30])))
    return ids, np.asarray(latlon, dtype=float).reshape(-1, 2)  # (m, 2)


def project_km(latlon: np.ndarray) -> np.ndarray:
    """Equirectangular projection about the mean latitude: (m, 2) degrees -> (m, 2) km.

    Distortion is below 1% over one US state (a few degrees of latitude), far smaller
    than the k-NN lengthscale, so graph structure is unaffected.
    """
    lat, lon = np.radians(latlon[:, 0]), np.radians(latlon[:, 1])
    x = EARTH_RADIUS_KM * (lon - lon.mean()) * np.cos(lat.mean())
    y = EARTH_RADIUS_KM * (lat - lat.mean())
    return np.column_stack([x, y])  # (m, 2)


def dedupe(pts: np.ndarray, min_dist: float) -> np.ndarray:
    """Indices of points kept after dropping later points within min_dist of a kept one.

    Co-located stations (same coordinates, different ids) would give zero-distance edges
    with weight exp(0) = 1 and duplicate nodes; keeping one per site keeps the graph a
    graph of sites. Greedy in file order, so the result is deterministic.
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(pts)
    keep = np.ones(len(pts), dtype=bool)
    for i in range(len(pts)):
        if keep[i]:
            for j in tree.query_ball_point(pts[i], r=min_dist):
                if j > i:
                    keep[j] = False
    return np.flatnonzero(keep)


def load_station_points(path: str | Path, state: str | None, min_dist_km: float) -> np.ndarray:
    """Projected, de-duplicated station coordinates in km: (n, 2)."""
    with Path(path).open() as f:
        _, latlon = parse_stations(f.readlines(), state)
    if latlon.shape[0] == 0:
        raise ValueError(f"no stations for state={state!r} in {path}")
    pts = project_km(latlon)
    return pts[dedupe(pts, min_dist_km)]
