from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CI:
    low: float
    high: float


def stable_rng(*parts: object) -> np.random.Generator:
    raw = "::".join(str(p) for p in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    seed = int(digest[:16], 16) % (2**32)
    return np.random.default_rng(seed)


def bootstrap_ci(values: np.ndarray, n_boot: int = 500, alpha: float = 0.05) -> CI:
    if values.size == 0:
        return CI(float("nan"), float("nan"))
    rng = stable_rng("bootstrap", values.size, float(np.mean(values)))
    samples = []
    for _ in range(n_boot):
        draw = rng.choice(values, size=values.size, replace=True)
        samples.append(float(np.mean(draw)))
    low = float(np.quantile(samples, alpha / 2.0))
    high = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return CI(low=low, high=high)
