"""
Model-internal uncertainty signal via shuffle-and-plateau decomposition.

Provides Monte Carlo proxies for total, aleatoric, and epistemic uncertainty
by querying a predictive model on shuffled histories and plateaued synthetic
trajectories.

The workhorse of different version of the method.
Exist only to provide some helpers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.special import betaln

PredictiveFn = Callable[[Sequence[int]], float]


def bayesian_predictive_fn(history: Sequence[int], a0: float = 1.0, b0: float = 1.0) -> float:
    """The ideal Bayesian observer's predictive prob."""
    wins = sum(history)
    n = len(history)
    return (a0 + wins) / (a0 + b0 + n)


def sliding_window_predictive_fn(history: Sequence[int], k: int, a0: float = 1.0,
                                 b0: float = 1.0) -> float:
    """
    A non-Bayesian predictive function that only looks at the last k outcomes in history.
    A target to isolate the Bayesian flavour from the model itself.
    """
    window = list(history)[-k:] if k > 0 else []
    wins = sum(window)
    n = len(window)
    return (a0 + wins) / (a0 + b0 + n)


def shuffle_total_proxy(predictive_fn: PredictiveFn, history: Sequence[int], M: int,
                        rng: np.random.Generator) -> float:
    """
    Compute the average predictive probability across M random shuffles of the history.
    This serves as a proxy for the model's total uncertainty, marginalizing over order sensitivity.
    """
    probs = [predictive_fn(rng.permutation(history).tolist()) for _ in range(M)]
    return float(np.mean(probs))


def plateau_aleatoric_proxy(predictive_fn: PredictiveFn, true_p: float, n_trajectories: int,
                            plateau_n: int, rng: np.random.Generator) -> float:
    """
    Compute the average aleatoric uncertainty by plateau probing. 
    """
    from blockwise_uncertainty import binary_entropy

    entropies = []
    for _ in range(n_trajectories):
        trajectory = (rng.random(plateau_n) < true_p).astype(int).tolist()
        p_hat = predictive_fn(trajectory)
        entropies.append(binary_entropy(p_hat))
    return float(np.mean(entropies))


def ensemble_plateau_decomposition(predictive_fn: PredictiveFn, hypotheses: np.ndarray,
                                   n_trajectories_per_hypothesis: int, plateau_n: int,
                                   rng: np.random.Generator) -> tuple[float, float, float]:
    """
    A prototype of the uncertainty decomposition by ensemble plateau probing.
    Many flaws and test designs. Do not use it for the real experiment. 
    """
    from blockwise_uncertainty import binary_entropy

    P_k = np.zeros(len(hypotheses))
    for k, theta_k in enumerate(hypotheses):
        probs = []
        for _ in range(n_trajectories_per_hypothesis):
            trajectory = (rng.random(plateau_n) < theta_k).astype(int).tolist()
            probs.append(predictive_fn(trajectory))
        P_k[k] = np.mean(probs)

    total = float(binary_entropy(P_k.mean()))
    aleatoric = float(np.mean(binary_entropy(P_k)))
    epistemic = total - aleatoric
    return total, aleatoric, epistemic


def _beta_logpdf(theta: np.ndarray, a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    """The helper function to compute the log PDF of a Beta distribution."""
    theta = np.asarray(theta, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore"):
        return (a - 1) * np.log(theta) + (b - 1) * np.log(1 - theta) - betaln(a, b)


def init_particle_filter(n_particles: int, a0: float, b0: float, rng: np.random.Generator,
                         predictive_fn: PredictiveFn, n_trajectories_per_hypothesis: int,
                         plateau_n: int) -> tuple[dict, int]:
    """
    Initialize the particle filter with n_particles drawn from Beta(a0, b0).
    Each particles represents a hypothesis in plausible space. 
    """
    theta = rng.beta(a0, b0, size=n_particles)
    P = np.zeros(n_particles)
    for k, theta_k in enumerate(theta):
        probs = [predictive_fn((rng.random(plateau_n) < theta_k).astype(int).tolist())
                 for _ in range(n_trajectories_per_hypothesis)]
        P[k] = float(np.mean(probs))
    state = {
        "theta": theta, "P": P,
        "ref_a": np.full(n_particles, a0), "ref_b": np.full(n_particles, b0),
    }
    return state, n_particles * n_trajectories_per_hypothesis


def particle_filter_step(state: dict, predictive_fn: PredictiveFn, a_n: float, b_n: float,
                         n_trajectories_per_hypothesis: int, plateau_n: int, ess_threshold: float,
                         rng: np.random.Generator) -> tuple[dict, float, float, float, int, float]:
    """
    The pre-step computation of the particle filter implementation.
    compute the importance weights of each particle (i.e., hypothesis) against the 
    current Beta(a_n, b_n) posterior given the available history.
    
    """
    from blockwise_uncertainty import binary_entropy

    theta, P, ref_a, ref_b = state["theta"], state["P"], state["ref_a"], state["ref_b"]
    n_particles = len(theta)

    log_w = _beta_logpdf(theta, a_n, b_n) - _beta_logpdf(theta, ref_a, ref_b)
    log_w -= log_w.max()
    w = np.exp(log_w)
    w /= w.sum()
    ess = float(1.0 / np.sum(w ** 2))

    n_queries = 0
    if ess / n_particles < ess_threshold:
        theta = rng.beta(a_n, b_n, size=n_particles)
        P = np.zeros(n_particles)
        for k, theta_k in enumerate(theta):
            probs = [predictive_fn((rng.random(plateau_n) < theta_k).astype(int).tolist())
                     for _ in range(n_trajectories_per_hypothesis)]
            P[k] = float(np.mean(probs))
        n_queries = n_particles * n_trajectories_per_hypothesis
        ref_a = np.full(n_particles, a_n)
        ref_b = np.full(n_particles, b_n)
        w = np.full(n_particles, 1.0 / n_particles)

    new_state = {"theta": theta, "P": P, "ref_a": ref_a, "ref_b": ref_b}
    p_bar = float(np.sum(w * P))
    total = float(binary_entropy(p_bar))
    aleatoric = float(np.sum(w * binary_entropy(P)))
    epistemic = total - aleatoric
    return new_state, total, aleatoric, epistemic, n_queries, ess


def _within_hypothesis_se(probs_k: np.ndarray) -> float:
    """
    Check the consistency of the probing result s for a single hypothesis.
    """
    if len(probs_k) < 2:
        return float("inf")
    return float(np.std(probs_k, ddof=1) / np.sqrt(len(probs_k)))


def _bootstrap_epistemic_se(P: np.ndarray, w: np.ndarray, n_bootstrap: int,
                            rng: np.random.Generator) -> float:
    """
    Bootstrap the epistemic uncertainty estimate to get its standard error.
    
    """
    from blockwise_uncertainty import binary_entropy

    K = len(P)
    idx = rng.choice(K, size=(n_bootstrap, K), replace=True, p=w)
    Pb = P[idx]
    boot_epi = binary_entropy(Pb.mean(axis=1)) - binary_entropy(Pb).mean(axis=1)
    return float(boot_epi.std(ddof=1))


def init_adaptive_particle_filter(a0: float, b0: float, rng: np.random.Generator,
                                  predictive_fn: PredictiveFn, k_init: int, m_init: int,
                                  plateau_n: int) -> tuple[dict, int]:
    """
    draw k_init particles from Beta(a0, b0) and probe each with m_init plateau trajectories.
    A adaptive particle filter that grows the number of particles and trajectories per particle
    until the epistemic uncertainty estimate is stable enough.
    an upgrade of the fixed-particle filter implementation.
    """
    theta = rng.beta(a0, b0, size=k_init)
    probs = []
    for theta_k in theta:
        draws = np.array([predictive_fn((rng.random(plateau_n) < theta_k).astype(int).tolist())
                          for _ in range(m_init)])
        probs.append(draws)
    state = {"theta": theta, "probs": probs,
             "ref_a": np.full(k_init, a0), "ref_b": np.full(k_init, b0)}
    return state, k_init * m_init


def adaptive_particle_filter_step(state: dict, predictive_fn: PredictiveFn, a_n: float, b_n: float,
                                  within_se_tolerance: float, between_se_tolerance: float,
                                  m_step: int, m_max: int, k_step: int, k_max: int,
                                  n_bootstrap: int, ess_floor: float, plateau_n: int,
                                  rng: np.random.Generator
                                  ) -> tuple[dict, float, float, float, int, int]:
    """
    one step computation of the adaptive particle filter implementation.
    1. top-up each hypothesis's plateau probing until within-hypothesis SE is small
    2. grow the number of hypotheses (particles) if the between-hypothesis SE is too large, 
    
    suppose to reduce the number of queries, but it does not always achieve that.    
    """
    from blockwise_uncertainty import binary_entropy

    theta = list(state["theta"])
    probs = [np.asarray(p) for p in state["probs"]]
    ref_a = list(state["ref_a"])
    ref_b = list(state["ref_b"])
    n_queries = 0

    def weights_and_ess():
        th, ra, rb = np.array(theta), np.array(ref_a), np.array(ref_b)
        log_w = _beta_logpdf(th, a_n, b_n) - _beta_logpdf(th, ra, rb)
        log_w -= log_w.max()
        w_raw = np.exp(log_w)
        w = w_raw / w_raw.sum()
        return w, float(1.0 / np.sum(w ** 2))

    # 1. within-hypothesis top-up
    for k in range(len(theta)):
        while _within_hypothesis_se(probs[k]) > within_se_tolerance and len(probs[k]) < m_max:
            n_new = min(m_step, m_max - len(probs[k]))
            new_draws = np.array([predictive_fn((rng.random(plateau_n) < theta[k]).astype(int).tolist())
                                  for _ in range(n_new)])
            probs[k] = np.concatenate([probs[k], new_draws])
            n_queries += n_new

    # 2. between-hypothesis growth (ESS-degeneracy guarded)
    while True:
        w, ess = weights_and_ess()
        P = np.array([p.mean() for p in probs])
        degenerate = ess < ess_floor
        se_between = np.inf if degenerate else _bootstrap_epistemic_se(P, w, n_bootstrap, rng)
        if se_between <= between_se_tolerance or len(theta) >= k_max:
            break
        n_new_particles = min(k_step, k_max - len(theta))
        for _ in range(n_new_particles):
            theta_k = float(rng.beta(a_n, b_n))
            draws = np.array([predictive_fn((rng.random(plateau_n) < theta_k).astype(int).tolist())
                              for _ in range(m_step)])
            theta.append(theta_k)
            probs.append(draws)
            ref_a.append(a_n)
            ref_b.append(b_n)
            n_queries += m_step

    theta_arr = np.array(theta)
    ref_a_arr = np.array(ref_a)
    ref_b_arr = np.array(ref_b)
    P = np.array([p.mean() for p in probs])
    w, _ = weights_and_ess()

    new_state = {"theta": theta_arr, "probs": probs, "ref_a": ref_a_arr, "ref_b": ref_b_arr}
    p_bar = float(np.sum(w * P))
    total = float(binary_entropy(p_bar))
    aleatoric = float(np.sum(w * binary_entropy(P)))
    epistemic = total - aleatoric
    return new_state, total, aleatoric, epistemic, n_queries, len(theta_arr)
