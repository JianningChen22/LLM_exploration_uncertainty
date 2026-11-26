"""
Model-internal (not ideal-observer) per-arm epistemic/aleatoric/total decomposition.

"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from adaptive_plateau import DEFAULT_LENGTH, hypothesis_reading
from blockwise_model_signal import _beta_logpdf, _bootstrap_epistemic_se
from blockwise_uncertainty import binary_entropy

DEFAULT_KWARGS = dict(
    k_init=10, k_step=5, k_max=40, between_se_tolerance_rel=0.20, between_se_floor_abs=0.005,
    ess_floor=3.0, n_bootstrap=100,
    m_init=10, m_step=5, m_max=60, within_se_tolerance_rel=0.20, within_se_floor_abs=0.01,
    length=DEFAULT_LENGTH,
)


def extract_model_internal_epistemic(predictive_fn: Callable[[list[int]], float],
                                     choices: np.ndarray, revealed: np.ndarray, T: int,
                                     a0: float, b0: float, rng: np.random.Generator,
                                     kwargs: dict | None = None,
                                     verbose: bool = False,
                                     prepend_real_prefix: bool = True) -> dict[str, np.ndarray]:
    """
    Uncertainty decomposition for the internal epistemic uncertainty.

    prepend_real_prefix: if True (current production default), every hypothesis query is
    predictive_fn(real_prefix + synthetic_trajectory), the arm's real observed history so
    far, followed by the synthetic plateau rollout. If False, queries are
    predictive_fn(synthetic_trajectory) alone.
    """
    kw = {**DEFAULT_KWARGS, **(kwargs or {})}
    n_arms = 2
    model_total = np.zeros((n_arms, T))
    model_aleatoric = np.zeros((n_arms, T))
    model_epistemic = np.zeros((n_arms, T))
    n_queries = 0

    for arm in range(n_arms):
        arm_outcomes: list[int] = []
        pull_count_at_t = np.zeros(T, dtype=int)
        for t in range(T):
            pull_count_at_t[t] = len(arm_outcomes)
            if int(choices[t]) == arm:
                arm_outcomes.append(int(revealed[t]))

        theta: list[float] = []
        P: list[float] = []
        ref_a: list[float] = []
        ref_b: list[float] = []
        cache: dict[int, tuple[float, float, float]] = {}

        for count in sorted(set(pull_count_at_t.tolist())):
            prefix = arm_outcomes[:count]
            wins = sum(prefix)
            a_n, b_n = a0 + wins, b0 + (count - wins)

            def pf(traj, _prefix=prefix):
                if prepend_real_prefix:
                    return predictive_fn(_prefix + list(traj))
                return predictive_fn(list(traj))

            if not theta:
                for hi in range(kw["k_init"]):
                    theta_k = float(rng.beta(a0, b0))
                    reading, _, nq = hypothesis_reading(
                        pf, [], theta_k, rng, kw["m_init"], kw["m_step"], kw["m_max"],
                        kw["within_se_tolerance_rel"], kw["within_se_floor_abs"], kw["length"])
                    theta.append(theta_k)
                    P.append(reading)
                    ref_a.append(a0)
                    ref_b.append(b0)
                    n_queries += nq
                    if verbose:
                        print(f"[model_internal]   arm={arm} count={count} init hyp {hi + 1}/"
                             f"{kw['k_init']}  theta={theta_k:.3f} reading={reading:.3f} "
                             f"cum_queries={n_queries}", flush=True)

            while True:
                th, ra, rb = np.array(theta), np.array(ref_a), np.array(ref_b)
                log_w = _beta_logpdf(th, a_n, b_n) - _beta_logpdf(th, ra, rb)
                log_w -= log_w.max()
                w_raw = np.exp(log_w)
                w = w_raw / w_raw.sum()
                ess = float(1.0 / np.sum(w ** 2))
                P_arr = np.array(P)

                p_bar = float(np.sum(w * P_arr))
                total = float(binary_entropy(p_bar))
                aleatoric = float(np.sum(w * binary_entropy(P_arr)))
                epistemic = total - aleatoric

                degenerate = ess < kw["ess_floor"]
                se_between = np.inf if degenerate else _bootstrap_epistemic_se(
                    P_arr, w, kw["n_bootstrap"], rng)
                tol = max(kw["between_se_tolerance_rel"] * abs(epistemic),
                         kw["between_se_floor_abs"])
                if se_between <= tol or len(theta) >= kw["k_max"]:
                    break
                n_new = min(kw["k_step"], kw["k_max"] - len(theta))
                for _ in range(n_new):
                    theta_k = float(rng.beta(a_n, b_n))
                    reading, _, nq = hypothesis_reading(
                        pf, [], theta_k, rng, kw["m_init"], kw["m_step"], kw["m_max"],
                        kw["within_se_tolerance_rel"], kw["within_se_floor_abs"], kw["length"])
                    theta.append(theta_k)
                    P.append(reading)
                    ref_a.append(a_n)
                    ref_b.append(b_n)
                    n_queries += nq
                    if verbose:
                        print(f"[model_internal]   arm={arm} count={count} grew hypotheses to "
                             f"{len(theta)}  cum_queries={n_queries}", flush=True)

            cache[count] = (total, aleatoric, epistemic)
            if verbose:
                print(f"[model_internal] arm={arm} count={count}: total={total:.4f} "
                     f"aleatoric={aleatoric:.4f} epistemic={epistemic:.4f} "
                     f"n_hypotheses={len(theta)} cum_queries={n_queries}", flush=True)

        for t in range(T):
            tot, ale, epi = cache[int(pull_count_at_t[t])]
            model_total[arm, t] = tot
            model_aleatoric[arm, t] = ale
            model_epistemic[arm, t] = epi

    return {
        "model_total": model_total,
        "model_aleatoric": model_aleatoric,
        "model_epistemic": model_epistemic,
        "n_queries": n_queries,
    }
