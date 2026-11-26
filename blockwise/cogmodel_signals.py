"""
Reconstruct the internal variables appeared in the cognitive modeling for decoding analysis.
"""

from __future__ import annotations

import numpy as np

UCB_EPS = 0.1


def compute_Q_trajectory(choices: np.ndarray, rewards: np.ndarray, alpha: float) -> np.ndarray:
    """get the action value"""
    T = len(choices)
    Q = np.zeros((T, 2))
    q = np.array([0.5, 0.5])
    for t in range(T):
        Q[t] = q
        c = int(choices[t])
        r = float(rewards[t])
        q = q.copy()
        q[c] += alpha * (r - q[c])
    return Q


def compute_ucb1_bonus_trajectory(choices: np.ndarray, alpha: float) -> np.ndarray:
    """get the UCB1-style uncertainty bonus"""
    T = len(choices)
    U = np.zeros((T, 2))
    n = np.array([0.0, 0.0])
    for t in range(T):
        n_total = n[0] + n[1]
        U[t, 0] = np.sqrt(2 * np.log(n_total + 1) / (n[0] + UCB_EPS))
        U[t, 1] = np.sqrt(2 * np.log(n_total + 1) / (n[1] + UCB_EPS))
        c = int(choices[t])
        n = n * (1 - alpha)
        n[c] += 1
    return U


def compute_wilson_bonus_trajectory(choices: np.ndarray, alpha: float) -> np.ndarray:
    """get the linear uncertainty bonus"""
    T = len(choices)
    U = np.zeros((T, 2))
    n = np.array([0.0, 0.0])
    for t in range(T):
        U[t] = -n
        c = int(choices[t])
        n = n * (1 - alpha)
        n[c] += 1
    return U
