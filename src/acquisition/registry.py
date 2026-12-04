"""One place that maps a method config to a selection callable.

Stateless methods (SELECTORS) are plain functions. Stateful ones (STATEFUL) carry state
across greedy steps, so the caller must build a fresh instance per (sweep point, seed).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.acquisition.geometry import select_geometry_stats
from src.acquisition.patch import select_patch_adaptive, select_patch_oracle
from src.acquisition.recycling import STATEFUL
from src.acquisition.selectors import SELECTORS, Selection
from src.gp.model import GraphGPProblem

Selector = Callable[[GraphGPProblem, dict[str, Any]], Selection]

# Selectors that build on selectors.py live in their own modules (no import cycle).
EXTRA_SELECTORS: dict[str, Selector] = {
    "patch_adaptive": select_patch_adaptive,
    "patch_oracle": select_patch_oracle,  # diagnostic only (uses the exact solution)
    "geometry_stats": select_geometry_stats,  # diagnostic only (graph/spectrum, no pick)
}


def make_selector(mcfg: dict[str, Any]) -> Selector:
    kind = mcfg["type"]
    if kind in STATEFUL:
        return STATEFUL[kind]()
    if kind in SELECTORS:
        return SELECTORS[kind]
    if kind in EXTRA_SELECTORS:
        return EXTRA_SELECTORS[kind]
    known = sorted(SELECTORS) + sorted(EXTRA_SELECTORS) + sorted(STATEFUL)
    raise ValueError(f"unknown method type {kind!r}; known: {known}")
