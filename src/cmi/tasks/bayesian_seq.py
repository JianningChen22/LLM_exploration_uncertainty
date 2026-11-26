"""Bayesian (Beta-Bernoulli) symbol sequences.


"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Episode:
    """One Bayesian-sequence episode.

    """

    symbols: list[str]
    theta: float
    a0: float
    b0: float

    @property
    def outcomes(self) -> np.ndarray:
        """Binary array, 1 for ``A`` (success), 0 for ``B``; length ``T``.

        """
        return np.array([1 if s.strip() == "A" else 0 for s in self.symbols], dtype=int)


def make_episode(
    T: int,
    a0: float,
    b0: float,
    rng: np.random.Generator,
    theta_fixed: float | None = None,
) -> Episode:
    """Sample one episode.

    Args:
        T: sequence length.
        a0, b0: Beta prior parameters.
        rng: a ``numpy`` Generator (deterministic given its seed).
        theta_fixed: if given, use this ``theta`` instead of sampling from the prior.
    """
    if T < 2:
        raise ValueError("T must be >= 2 so that at least one prediction is aligned.")
    theta = float(theta_fixed) if theta_fixed is not None else float(rng.beta(a0, b0))
    draws = rng.random(T) < theta
    symbols = ["A" if d else "B" for d in draws]
    return Episode(symbols=symbols, theta=theta, a0=a0, b0=b0)
