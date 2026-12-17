"""Loader of eval/causes/thresholds.yaml, the one place for the failure-cause thresholds (figure and classification)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

PATH = Path(__file__).with_name("thresholds.yaml")


@lru_cache(maxsize=4)
def load(path: str | None = None) -> dict:
    cfg = yaml.safe_load(Path(path or PATH).read_text())
    for name, s in cfg["signals"].items():
        if "low" not in s and "high" not in s:
            raise ValueError(f"{path or PATH}: signal {name} has neither 'low' nor 'high'")
    for cause, names in cfg["causes"].items():
        missing = [n for n in names if n not in cfg["signals"]]
        if missing:
            raise ValueError(f"{path or PATH}: cause {cause} uses unknown signals {missing}")
    return cfg


def exceeded(x, s: dict):
    """Boolean array: x beyond the threshold(s) of signal spec s (NaN -> False)."""
    import numpy as np
    x = np.asarray(x, float)
    out = np.zeros(x.shape, bool)
    with np.errstate(invalid="ignore"):
        if "high" in s:
            out |= x > s["high"]
        if "low" in s:
            out |= x < s["low"]
    return out
