"""OmegaConf config load + dot-path overrides.

One master YAML; a run is that file merged with `key=value` overrides, so
any field (loss.model, loss.lambda_phys, data.re_range, sample.nfe, seed)
is a sweep axis without special-casing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


def load_config(path: str | Path, overrides: list[str] | None = None) -> Any:
    cfg = OmegaConf.load(str(path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg


def to_container(cfg: Any) -> dict:
    return OmegaConf.to_container(cfg, resolve=True)
