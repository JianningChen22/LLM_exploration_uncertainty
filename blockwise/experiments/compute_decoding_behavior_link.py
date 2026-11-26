"""
Bridge per-condition combo decodability to the behavioral measure (i.e., regret and uncertainty preference).

Usage:
    python extension/blockwise/experiments/compute_decoding_behavior_link.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from blockwise_bandit import BlockwiseBanditState
from blockwise_uncertainty import ideal_signals

DECODE_RESULTS_PATH = (Path(__file__).resolve().parent.parent.parent / "analysis"
                       / "decodability_nonstationary" / "decoding_results_percell.npz")
NONSTAT_DIR = Path(__file__).resolve().parent.parent / "data" / "behavioral_nonstationary_control"
OUT_PATH = (Path(__file__).resolve().parent.parent.parent / "analysis"
           / "decodability_nonstationary" / "decoding_behavior_link.npz")

MODELS = ["gemma-2-9b-it", "qwen2.5-7b-instruct", "qwen2.5-14b-instruct"]
CONDITIONS = ("informed", "hidden")
FRAMINGS = ("reward", "decoupled")
PERSONAS = ("neutral", "explorer", "uncertainty_seeking")
GAPS = ("large", "middle", "small")


TARGET_GROUPS = [("epi", "chosen", "unchosen"), ("Q", "chosen", "unchosen"),
                 ("wilson_bonus", "chosen", "unchosen"), ("pulls", "arm0", "arm1")]


def _persona_suffix(persona):
    return "" if persona == "neutral" else f"_{persona}"


def _framing_suffix(framing):
    return "" if framing == "reward" else f"_{framing}"


def cell_key(model, condition, framing, persona, gap):
    return f"{model}|{condition}|{framing}|{persona}|{gap}"


def clipped_mean_r2(real, null):
    """Mean over layers of real R^2, clipped to real range."""
    null_max = null.max(axis=0)
    clipped = np.where((real > 0) & (real > null_max), real, 0.0)
    return float(clipped.mean())


def compute_cell_behavior(model, condition, framing, persona, gap):
    """Get the average behavioral measure."""
    fname = f"{model}_{condition}{_framing_suffix(framing)}{_persona_suffix(persona)}.npz"
    d = np.load(NONSTAT_DIR / fname)
    gap_names = list(d["gap_names"])
    gi = gap_names.index(gap)
    block_len = int(d["block_len"])
    regret = d["regret"][gi]
    choices = d["choices"][gi]
    revealed = d["revealed"][gi]
    p_a_blocks = d["p_a_blocks"][gi]
    a0, b0 = float(d["a0"]), float(d["b0"])
    n_episodes, T = choices.shape

    avg_regret = float(regret.mean(axis=-1).mean())

    mismatches_per_episode = []
    for i in range(n_episodes):
        state = BlockwiseBanditState(p_a_blocks=p_a_blocks[i], block_len=block_len,
                                     condition=condition, rng=np.random.default_rng(0), a0=a0, b0=b0)
        state.history = list(zip(choices[i].tolist(), revealed[i].tolist()))
        signals = ideal_signals(state, hazard=1.0 / block_len)
        epi_by_arm = signals["oracle_epistemic"] if condition == "informed" else signals["bocpd_epistemic"]
        mismatches = []
        for t in range(1, T): 
            c = int(choices[i, t])
            u = 1 - c
            mismatches.append(epi_by_arm[c, t] - epi_by_arm[u, t])
        mismatches_per_episode.append(np.mean(mismatches))
    avg_uncertainty_preference = float(np.mean(mismatches_per_episode))

    return avg_regret, avg_uncertainty_preference


def run():
    decode_results = dict(np.load(DECODE_RESULTS_PATH))

    rows = []
    for model in MODELS:
        n_before = len(rows)
        for condition in CONDITIONS:
            for framing in FRAMINGS:
                for persona in PERSONAS:
                    for gap in GAPS:
                        ck = cell_key(model, condition, framing, persona, gap)
                        row = {"model": model, "condition": condition, "framing": framing,
                              "persona": persona, "gap": gap}
                        for base, tag1, tag2 in TARGET_GROUPS:
                            rk1, nk1 = f"real_{ck}_{base}_{tag1}", f"null_{ck}_{base}_{tag1}"
                            rk2, nk2 = f"real_{ck}_{base}_{tag2}", f"null_{ck}_{base}_{tag2}"
                            row[f"r2_{base}_{tag1}"] = clipped_mean_r2(decode_results[rk1], decode_results[nk1])
                            row[f"r2_{base}_{tag2}"] = clipped_mean_r2(decode_results[rk2], decode_results[nk2])
                        avg_regret, avg_uncertainty_preference = compute_cell_behavior(
                            model, condition, framing, persona, gap)
                        row["regret"] = avg_regret
                        row["uncertainty_preference"] = avg_uncertainty_preference
                        rows.append(row)
        print(f"[link] {model}: {len(rows) - n_before} cells", flush=True)

    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_PATH, **out)
    print(f"[link] saved {len(rows)} rows to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    run()
