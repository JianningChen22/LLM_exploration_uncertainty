"""
Per-trajectory plateau probing, using independent trajectories to reduce noise.

"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

DEFAULT_LENGTH = 250


def one_reading(predictive_fn: Callable[[list[int]], float], prefix: Sequence[int],
                theta: float, rng: np.random.Generator,
                length: int = DEFAULT_LENGTH) -> tuple[float, int, int]:
    """
    generate one trajectory of outcome with length "length"
    and query the predictive function once.
    """
    prefix = list(prefix)
    traj = (rng.random(length) < theta).astype(int).tolist()
    reading = predictive_fn(prefix + traj)
    return reading, length, 1


def hypothesis_reading(predictive_fn: Callable[[list[int]], float], prefix: Sequence[int],
                       theta: float, rng: np.random.Generator, m_init: int = 10, m_step: int = 5,
                       m_max: int = 60, se_tol_rel: float = 0.20, se_floor_abs: float = 0.01,
                       length: int = DEFAULT_LENGTH) -> tuple[float, int, int]:
    """
    Generate multiple independent trajectories of the same latent hypothesis 
    and average their readings until the standard error of the mean is below the specified tolerance.
    """
    readings: list[float] = []
    n_queries = 0

    def add(n):
        nonlocal n_queries
        for _ in range(n):
            r, _, nq = one_reading(predictive_fn, prefix, theta, rng, length)
            readings.append(r)
            n_queries += nq

    add(m_init)
    while len(readings) < m_max:
        mean = float(np.mean(readings))
        se = float(np.std(readings, ddof=1) / np.sqrt(len(readings)))
        tol = max(se_tol_rel * abs(mean), se_floor_abs)
        if se <= tol:
            break
        add(min(m_step, m_max - len(readings)))

    return float(np.mean(readings)), len(readings), n_queries
