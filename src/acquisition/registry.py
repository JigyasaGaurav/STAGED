"""One place that maps a method config to a selection callable.

Stateless methods (SELECTORS) are plain functions. Stateful ones (STATEFUL) carry state
across greedy steps, so the caller must build a fresh instance per (sweep point, seed).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.acquisition.recycling import STATEFUL
from src.acquisition.selectors import SELECTORS, Selection
from src.gp.model import GraphGPProblem

Selector = Callable[[GraphGPProblem, dict[str, Any]], Selection]


def make_selector(mcfg: dict[str, Any]) -> Selector:
    kind = mcfg["type"]
    if kind in STATEFUL:
        return STATEFUL[kind]()
    if kind in SELECTORS:
        return SELECTORS[kind]
    raise ValueError(f"unknown method type {kind!r}; known: {sorted(SELECTORS) + sorted(STATEFUL)}")
