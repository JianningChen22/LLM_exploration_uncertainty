"""
Helpers to load the result from the experiment and convert into the format that the decoding pipeline uses.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data" / "decodability_nonstationary"


TARGET_BASES = ["epi", "Q", "ucb1_bonus", "wilson_bonus"]
TARGET_KEYS = [f"{base}_{tag}" for base in TARGET_BASES for tag in ("chosen", "unchosen")]


RPE_KEY = "rpe"

PULLS_KEYS = ["pulls_arm0", "pulls_arm1"]


def _framing_suffix(framing: str) -> str:
    return "" if framing == "reward" else f"_{framing}"


def _persona_suffix(persona: str) -> str:
    return "" if persona == "neutral" else f"_{persona}"


def load_decodability_cell(model: str, condition: str, gap: str, framing: str = "reward",
                          persona: str = "neutral") -> dict:
    """Stack the result
    """
    cell_dir = DATA_DIR / f"{model}_{condition}{_framing_suffix(framing)}{_persona_suffix(persona)}"
    files = sorted(cell_dir.glob(f"gap_{gap}_ep*.npz"))
    if not files:
        raise FileNotFoundError(f"no extracted episodes found in {cell_dir} for gap={gap}")

    feats_list = []
    targets = {k: [] for k in TARGET_KEYS}
    rpe_list = []
    pulls0_list = []
    pulls1_list = []
    episode_id_list = []

    for ei, f in enumerate(files):
        d = np.load(f)
        feats_list.append(d["feats"])  # [L, T, d_model]
        T = d["feats"].shape[1]
        choices = d["choices"]  # [T], 0/1

        for base in TARGET_BASES:
            arm0, arm1 = d[f"{base}_arm0"], d[f"{base}_arm1"]
            targets[f"{base}_chosen"].append(np.where(choices == 0, arm0, arm1))
            targets[f"{base}_unchosen"].append(np.where(choices == 0, arm1, arm0))

        revealed = d["revealed"]  # [T], 0/1
        Q_chosen = np.where(choices == 0, d["Q_arm0"], d["Q_arm1"])
        rpe_list.append(revealed - Q_chosen)

        is_arm0 = (choices == 0).astype(int)
        is_arm1 = (choices == 1).astype(int)
        pulls0 = np.concatenate([[0], np.cumsum(is_arm0)[:-1]])  # count BEFORE trial t
        pulls1 = np.concatenate([[0], np.cumsum(is_arm1)[:-1]])
        pulls0_list.append(pulls0)
        pulls1_list.append(pulls1)

        episode_id_list.append(np.full(T, ei, dtype=int))

    feats = np.concatenate(feats_list, axis=1)  # [L, N, d]
    out = {
        "feats": feats,
        "episode_id": np.concatenate(episode_id_list),
        "n_layers": int(feats.shape[0]),
        "d_model": int(feats.shape[2]),
        RPE_KEY: np.concatenate(rpe_list),
        "pulls_arm0": np.concatenate(pulls0_list),
        "pulls_arm1": np.concatenate(pulls1_list),
    }
    for k in TARGET_KEYS:
        out[k] = np.concatenate(targets[k])
    return out
