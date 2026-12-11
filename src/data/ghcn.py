"""NOAA GHCN-Daily station coordinates as a real spatial sensor layout.

Source: https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt (NOAA/NCEI, US public
domain). Fixed-width text; columns (1-based): ID 1-11, LATITUDE 13-20, LONGITUDE 22-30,
ELEVATION 32-37, STATE 39-40, NAME 42-71.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

EARTH_RADIUS_KM = 6371.0


def parse_stations(
    lines: list[str],
    state: str | None = None,
    id_prefix: str | None = None,
    box: list[float] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Station ids and (lat, lon) in degrees.

    Filters (all optional, combined with AND): US state code, station-id prefix (first two
    characters are the FIPS country code, e.g. "US"), and a lat/lon box
    [lat_min, lat_max, lon_min, lon_max] in degrees (e.g. the contiguous US).
    """
    ids, latlon = [], []
    for line in lines:
        if len(line) < 30:
            continue
        if state is not None and line[38:40] != state:
            continue
        if id_prefix is not None and not line.startswith(id_prefix):
            continue
        lat, lon = float(line[12:20]), float(line[21:30])
        if box is not None and not (box[0] <= lat <= box[1] and box[2] <= lon <= box[3]):
            continue
        ids.append(line[0:11])
        latlon.append((lat, lon))
    return ids, np.asarray(latlon, dtype=float).reshape(-1, 2)  # (m, 2)


def project_km(latlon: np.ndarray, projection: str = "equirect") -> np.ndarray:
    """Station coordinates in km.

    equirect: equirectangular projection about the mean latitude, (m, 2) degrees -> (m, 2) km.
        Distortion is below 1% over one US state (a few degrees of latitude), far smaller than
        the k-NN lengthscale, so graph structure is unaffected.
    sphere: 3D points on the sphere of Earth's radius, (m, 2) -> (m, 3) km. Chord distance is
        within 0.01% of the great-circle distance for neighbours < 100 km apart, so k-NN
        lists and edge lengths have no projection error at continental scale (where the
        equirectangular x-scale would be off by up to ~30%).
    """
    lat, lon = np.radians(latlon[:, 0]), np.radians(latlon[:, 1])
    if projection == "sphere":
        return EARTH_RADIUS_KM * np.column_stack(
            [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
        )  # (m, 3)
    if projection != "equirect":
        raise ValueError(f"unknown projection: {projection}")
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

    close = cKDTree(pts).query_pairs(r=min_dist, output_type="ndarray")  # (p, 2), i < j
    keep = np.ones(len(pts), dtype=bool)
    if close.size:
        nbrs: dict[int, list[int]] = {}
        for i, j in close.tolist():
            nbrs.setdefault(i, []).append(j)
        for i in sorted(nbrs):  # same greedy file-order rule as a per-point ball query
            if keep[i]:
                keep[nbrs[i]] = False
    return np.flatnonzero(keep)


def load_station_points(
    path: str | Path,
    state: str | None,
    min_dist_km: float,
    id_prefix: str | None = None,
    box: list[float] | None = None,
    projection: str = "equirect",
    max_nodes: int | None = None,
    subsample_seed: int = 0,
) -> np.ndarray:
    """Projected, de-duplicated station coordinates in km: (n, 2) or (n, 3) for `sphere`.

    max_nodes: keep a uniform random subset of that size after de-duplication, drawn with its
    own generator (subsample_seed), so the graph stays independent of the run seed.
    """
    with Path(path).open() as f:
        _, latlon = parse_stations(f.readlines(), state, id_prefix, box)
    if latlon.shape[0] == 0:
        raise ValueError(f"no stations for state={state!r} prefix={id_prefix!r} box={box}: {path}")
    pts = project_km(latlon, projection)
    pts = pts[dedupe(pts, min_dist_km)]
    if max_nodes is not None and max_nodes < pts.shape[0]:
        sub = np.random.default_rng(subsample_seed).choice(pts.shape[0], max_nodes, replace=False)
        pts = pts[np.sort(sub)]  # keep file order
    return pts
