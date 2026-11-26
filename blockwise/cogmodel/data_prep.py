"""
Prepare the Stan `data` dictionaries for model fitting.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "behavioral_nonstationary_control"

from blockwise_bandit import BlockwiseBanditState
from blockwise_uncertainty import ideal_signals


def _load_npz(model_key: str, condition: str, framing: str = "reward", persona: str = "neutral"):
    framing_suffix = "" if framing == "reward" else f"_{framing}"
    persona_suffix = "" if persona == "neutral" else f"_{persona}"
    return np.load(DATA_DIR / f"{model_key}_{condition}{framing_suffix}{persona_suffix}.npz")


def _compute_p_arm0(logit_diffs: np.ndarray) -> np.ndarray:
    """Compute the probability of choosing arm 0 from logit differences.

    Args:
        logit_diffs (np.ndarray): Array of shape [n_episodes, T] representing the logit differences.

    Returns:
        np.ndarray: Array of shape [n_episodes, T] representing the probability of choosing arm 0.
    """
    n_episodes = logit_diffs.shape[0]
    p_arm0 = np.zeros_like(logit_diffs)
    for i in range(n_episodes):
        flip = bool(i % 2)
        pref_arm0 = logit_diffs[i] * (1.0 if not flip else -1.0)
        p_arm0[i] = 1.0 / (1.0 + np.exp(-pref_arm0))
    return p_arm0


def load_cell_basic(model_key: str, condition: str, gap: str, framing: str = "reward",
                    persona: str = "neutral") -> dict:
    """
    Load the basic data for a single (model, condition, gap) cell.
    """
    d = _load_npz(model_key, condition, framing, persona)
    gap_names = list(d["gap_names"])
    gi = gap_names.index(gap)
    choices = d["choices"][gi]  # [n_episodes, T]
    revealed = d["revealed"][gi]  # [n_episodes, T]
    logit_diffs = d["logit_diffs"][gi]  # [n_episodes, T]
    n_episodes, T = choices.shape
    return {
        "n_episodes": int(n_episodes),
        "T": int(T),
        "choices": choices.tolist(),
        "rewards": revealed.tolist(),
        "p_arm0": _compute_p_arm0(logit_diffs).tolist(),
    }


def load_cell_with_epistemic(model_key: str, condition: str, gap: str,
                             framing: str = "reward", persona: str = "neutral") -> dict:
    """
    Compute the basic data along with the epistemic uncertainty for a single (model, condition, gap) cell.
    Note:
        The epistemic uncertainty is computed using the ideal observer signals.
        And it is particularly for the epistemic uncertainty-driven model.
    """
    d = _load_npz(model_key, condition, framing, persona)
    gap_names = list(d["gap_names"])
    gi = gap_names.index(gap)
    choices = d["choices"][gi]  # [n_episodes, T]
    revealed = d["revealed"][gi]  # [n_episodes, T]
    logit_diffs = d["logit_diffs"][gi]  # [n_episodes, T]
    p_a_blocks = d["p_a_blocks"][gi]  # [n_episodes, n_blocks, 2]
    a0, b0 = float(d["a0"]), float(d["b0"])
    block_len = int(d["block_len"])
    n_episodes, T = choices.shape

    epistemic0 = np.zeros((n_episodes, T))
    epistemic1 = np.zeros((n_episodes, T))
    for i in range(n_episodes):
        state = BlockwiseBanditState(p_a_blocks=p_a_blocks[i], block_len=block_len,
                                     condition=condition, rng=np.random.default_rng(0),
                                     a0=a0, b0=b0)
        state.history = list(zip(choices[i].tolist(), revealed[i].tolist()))
        signals = ideal_signals(state, hazard=1.0 / block_len)
        epi_by_arm = (signals["oracle_epistemic"] if condition == "informed"
                     else signals["bocpd_epistemic"])  # [2 arms, T]
        epistemic0[i] = epi_by_arm[0]
        epistemic1[i] = epi_by_arm[1]

    return {
        "n_episodes": int(n_episodes),
        "T": int(T),
        "choices": choices.tolist(),
        "rewards": revealed.tolist(),
        "p_arm0": _compute_p_arm0(logit_diffs).tolist(),
        "epistemic0": epistemic0.tolist(),
        "epistemic1": epistemic1.tolist(),
    }


MODELS = ["gemma-2-9b-it", "qwen2.5-7b-instruct", "qwen2.5-14b-instruct"]
CONDITIONS = ["informed", "hidden"]
GAPS = ["large", "middle", "small"]
CELLS = [(m, c, g) for m in MODELS for c in CONDITIONS for g in GAPS]
