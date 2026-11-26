"""Standard analysis pipeline for blockwise bandit experiments, 
including per-trial regret and Thompson-sampling reference curves.
"""

from __future__ import annotations

import numpy as np

from blockwise_bandit import BlockwiseBanditState


def per_trial_regret(state: BlockwiseBanditState, choices: np.ndarray) -> np.ndarray:
    T = state.T
    regret = np.zeros(T)
    for t in range(T):
        p_block = state.p_a_blocks[state.block_of(t)]
        regret[t] = p_block.max() - p_block[choices[t]]
    return regret


def random_policy_expected_regret(state: BlockwiseBanditState) -> np.ndarray:
    T = state.T
    regret = np.zeros(T)
    for t in range(T):
        p_block = state.p_a_blocks[state.block_of(t)]
        regret[t] = 0.5 * abs(float(p_block[0]) - float(p_block[1]))
    return regret


def thompson_sampling_regret(state: BlockwiseBanditState, rng: np.random.Generator,
                             a0: float = 1.0, b0: float = 1.0,
                             reset_at_boundaries: bool = True) -> np.ndarray:
    """
    Theoretical optimal regrets from Thompson sampling, using the true blockwise probabilities.
    """
    T = state.T
    a = np.full(2, a0)
    b = np.full(2, b0)
    regret = np.zeros(T)
    last_block = 0
    for t in range(T):
        block = state.block_of(t)
        if reset_at_boundaries and block != last_block:
            a[:] = a0
            b[:] = b0
            last_block = block
        theta = rng.beta(a, b)
        choice = int(theta[1] > theta[0])
        p_block = state.p_a_blocks[block]
        regret[t] = p_block.max() - p_block[choice]
        reward = int(rng.random() < p_block[choice])
        if reward:
            a[choice] += 1
        else:
            b[choice] += 1
    return regret
