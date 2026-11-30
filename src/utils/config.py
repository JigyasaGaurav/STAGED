"""Config loading: YAML with optional `base:` inheritance plus dotlist overrides.

A config may name `base: <path relative to itself>`. The base is loaded first (recursively)
and the child is merged on top. Lists are replaced, not concatenated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


def _load_with_bases(path: Path, seen: tuple[Path, ...] = ()) -> DictConfig:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"config base cycle: {' -> '.join(map(str, (*seen, path)))}")
    cfg = OmegaConf.load(str(path))
    base = cfg.pop("base", None)
    if base is None:
        return cfg
    return OmegaConf.merge(_load_with_bases(path.parent / base, (*seen, path)), cfg)


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load a config, apply dotlist overrides, and return a plain resolved dict."""
    cfg = _load_with_bases(Path(path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]
