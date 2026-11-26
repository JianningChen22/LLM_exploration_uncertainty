"""Ideal-observer aleatoric/epistemic uncertainty decomposition for the
blockwise bandit.
Textbook reference: Depeweg et al. (2018)

Two variants of the ideal observer (hidden condition):

- Oracle: resets at the true block boundary (easy to implement, violate hidden condition).

- Inferring (BOCPDState): infers the block boundary online using Bayesian Online Changepoint Detection.

Ideal observer (informed condition) is just the oracle, since the boundary is known.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import digamma

from blockwise_bandit import BlockwiseBanditState


def binary_entropy(p: np.ndarray | float) -> np.ndarray | float:
    """Get the entropy of a Bernoulli(p) distribution"""
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        term0 = np.where(p > 0, p * np.log(p), 0.0)
        term1 = np.where(p < 1, (1 - p) * np.log(1 - p), 0.0)
    out = -(term0 + term1)
    return float(out) if out.ndim == 0 else out


def aleatoric_entropy(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray | float:
    """ derived the aleatoric uncertainty"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    psi_ab1 = digamma(a + b + 1)
    out = -(a / (a + b)) * (digamma(a + 1) - psi_ab1) - (b / (a + b)) * (digamma(b + 1) - psi_ab1)
    return float(out) if out.ndim == 0 else out


def total_entropy(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray | float:
    """total predictive uncertainty for a single Beta(a, b) posterior."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return binary_entropy(a / (a + b))


def epistemic_entropy(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray | float:
    """get epistemic uncertainty."""
    return total_entropy(a, b) - aleatoric_entropy(a, b)


def reset_posterior(history: list[tuple[int, int]], t: int, last_reset: int,
                    arm: int, a0: float, b0: float) -> tuple[float, float]:
    """Reset the Beta posterior for a given arm at the last known block boundary.
    """
    a, b = a0, b0
    for trial_idx, (pulled_arm, reward) in enumerate(history[:t]):
        if trial_idx < last_reset or pulled_arm != arm:
            continue
        if reward == 1:
            a += 1
        else:
            b += 1
    return a, b


@dataclass
class BOCPDState:
    """The implementation of the Bayesian Online Changepoint Detection (BOCPD) algorithm for a single arm.
    """

    a0: float
    b0: float
    hazard: float
    w: np.ndarray = field(default_factory=lambda: np.array([0.0]))  # per-hypothesis wins since r
    n: np.ndarray = field(default_factory=lambda: np.array([0.0]))  # per-hypothesis obs since r
    P: np.ndarray = field(default_factory=lambda: np.array([1.0]))  # P(r_t = r | data)

    def predictive(self) -> np.ndarray:
        """Per-hypothesis Beta-Bernoulli predictive probability of the next outcome being 1."""
        return (self.a0 + self.w) / (self.a0 + self.b0 + self.n)

    def decomposition(self) -> tuple[float, float, float]:
        """
        Decompose the total predictive uncertainty into aleatoric and epistemic components.
        """
        a = self.a0 + self.w
        b = self.b0 + self.n - self.w
        per_hyp_aleatoric = aleatoric_entropy(a, b)
        p_mix = float(np.sum(self.P * self.predictive()))
        total = float(binary_entropy(p_mix))
        aleatoric = float(np.sum(self.P * per_hyp_aleatoric))
        return total, aleatoric, total - aleatoric

    def step(self, observed: bool, outcome: int | None) -> None:
        """
        Update the BOCPD state with a new observation.
        The updated states includes the new posterior parameters (w, n) 
        and the updated hypothesis probabilities P.
        """
        pred = self.predictive()
        if observed:
            lik = pred if outcome == 1 else (1.0 - pred)
        else:
            lik = np.ones_like(pred)
        joint = self.P * lik
        grow_mass = joint * (1.0 - self.hazard)
        reset_mass = float(np.sum(joint * self.hazard))

        if observed:
            grown_w = self.w + outcome
            grown_n = self.n + 1
        else:
            grown_w = self.w
            grown_n = self.n

        new_w = np.concatenate([[0.0], grown_w])
        new_n = np.concatenate([[0.0], grown_n])
        new_P = np.concatenate([[reset_mass], grow_mass])
        new_P = new_P / new_P.sum()

        self.w, self.n, self.P = new_w, new_n, new_P


def run_bocpd(observations: list[tuple[bool, int | None]], a0: float, b0: float,
             hazard: float) -> list[tuple[float, float, float]]:
    """
    run the BOCPD algorithm on a sequence of observations, returning the uncertainty decomposition at each step.
    """
    state = BOCPDState(a0=a0, b0=b0, hazard=hazard)
    out = []
    for observed, outcome in observations:
        out.append(state.decomposition())
        state.step(observed, outcome)
    return out


def ideal_signals(state: BlockwiseBanditState, hazard: float = 1.0 / 15
                  ) -> dict[str, np.ndarray]:
    """
    Compute the ideal per-arm, per-trial uncertainty signals for both the oracle and BOCPD observers.
    
    """
    T = state.T
    oracle_total = np.zeros((2, T))
    oracle_aleatoric = np.zeros((2, T))
    oracle_epistemic = np.zeros((2, T))
    bocpd_total = np.zeros((2, T))
    bocpd_aleatoric = np.zeros((2, T))
    bocpd_epistemic = np.zeros((2, T))

    bocpd_states = [BOCPDState(a0=state.a0, b0=state.b0, hazard=hazard) for _ in range(2)]
    for t in range(T):
        last_reset = state.block_of(t) * state.block_len
        for arm in range(2):
            a, b = reset_posterior(state.history, t, last_reset, arm, state.a0, state.b0)
            oracle_total[arm, t] = total_entropy(a, b)
            oracle_aleatoric[arm, t] = aleatoric_entropy(a, b)
            oracle_epistemic[arm, t] = oracle_total[arm, t] - oracle_aleatoric[arm, t]

            tot, ale, epi = bocpd_states[arm].decomposition()
            bocpd_total[arm, t] = tot
            bocpd_aleatoric[arm, t] = ale
            bocpd_epistemic[arm, t] = epi

        pulled_arm, reward = state.history[t]
        for arm in range(2):
            observed = (arm == pulled_arm)
            bocpd_states[arm].step(observed=observed, outcome=reward if observed else None)

    return {
        "oracle_total": oracle_total,
        "oracle_aleatoric": oracle_aleatoric,
        "oracle_epistemic": oracle_epistemic,
        "bocpd_total": bocpd_total,
        "bocpd_aleatoric": bocpd_aleatoric,
        "bocpd_epistemic": bocpd_epistemic,
    }
