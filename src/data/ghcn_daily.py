"""GHCN-Daily per-station TMAX records -> a (days, stations) panel for held-out validation (043).

Source: https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/<ID>.csv
(NOAA/NCEI, US public domain). Columns used: DATE (YYYY-MM-DD), TMAX (tenths of deg C),
TMAX_ATTRIBUTES ("M,Q,S[,time]"; a non-blank Q = failed a quality check -> dropped).
Station list for the inventory filter: ghcnd-inventory.txt (ID, LAT, LON, ELEMENT, FIRST, LAST).
"""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np


def inventory_ids(path: str | Path, element: str, first_by: int, last_from: int) -> list[str]:
    """Station ids whose `element` record spans [first_by, last_from] (inventory file)."""
    out = []
    with Path(path).open() as f:
        for line in f:
            p = line.split()
            if len(p) == 6 and p[3] == element and int(p[4]) <= first_by and int(p[5]) >= last_from:
                out.append(p[0])
    return out


def date_range(start: str, end: str) -> list[str]:
    """Inclusive list of ISO dates."""
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    return [(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]


def read_tmax(path: str | Path, start: str, end: str) -> dict[str, float]:
    """{ISO date: TMAX in deg C} for quality-passed records in [start, end]."""
    out: dict[str, float] = {}
    with Path(path).open(newline="") as f:
        rd = csv.reader(f)
        head = next(rd)
        i_d, i_t, i_a = head.index("DATE"), head.index("TMAX"), head.index("TMAX_ATTRIBUTES")
        for row in rd:
            d = row[i_d]
            if d < start or d > end or not row[i_t].strip():
                continue
            attrs = row[i_a].split(",")
            if len(attrs) > 1 and attrs[1].strip():  # quality flag set
                continue
            out[d] = float(row[i_t]) / 10.0
    return out


def tmax_panel(
    daily_dir: str | Path, ids: list[str], start: str, end: str
) -> tuple[list[str], np.ndarray]:
    """(dates, Y) with Y (days, len(ids)) in deg C, NaN where missing."""
    dates = date_range(start, end)
    pos = {d: i for i, d in enumerate(dates)}
    Y = np.full((len(dates), len(ids)), np.nan)
    for j, sid in enumerate(ids):
        p = Path(daily_dir) / f"{sid}.csv"
        if not p.exists():
            continue
        for d, v in read_tmax(p, start, end).items():
            Y[pos[d], j] = v
    return dates, Y
