"""
Runner for the blockwise decodability experiment. Extracts residual-stream activations
for already-completed behavioral stationary episodes, in the rollover replay manner.
Usage:
    python extension/blockwise/experiments/blockwise_decodability_experiment.py \\
        --model qwen2.5-14b-instruct --condition informed
    # cheaper first look:
    python extension/blockwise/experiments/blockwise_decodability_experiment.py \\
        --model gemma-2-2b-it --condition informed --n-scenarios 1 --n-episodes 2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
STATIONARY_DIR = Path(__file__).resolve().parent.parent / "data" / "behavioral_stationary"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "decodability"

from blockwise_bandit import BlockwiseBanditState
from blockwise_uncertainty import ideal_signals
from extract_blockwise_feats import extract_blockwise_replay_feats

from cmi.signals.model_signals import ModelSignals


def run_decodability_extraction(model_key, condition, out_path, models_path="config/models.yaml",
                                n_episodes=None, n_scenarios=None):
    with open(models_path) as f:
        mcfg = yaml.safe_load(f)
    mspec = mcfg["models"][model_key]
    device = mcfg.get("device", "auto")

    stationary_path = STATIONARY_DIR / f"{model_key}_{condition}.npz"
    d = np.load(stationary_path)
    arm_probs = d["arm_probs"]  # [n_pairs, 2]
    choices = d["choices"]      # [n_pairs, n_ep, T]
    revealed = d["revealed"]    # [n_pairs, n_ep, T]
    T = int(d["T"])
    block_len = T
    n_pairs_total, n_ep_total, _ = choices.shape
    n_pairs = n_pairs_total if n_scenarios is None else min(n_scenarios, n_pairs_total)
    n_ep = n_ep_total if n_episodes is None else min(n_episodes, n_ep_total)

    print(f"[decodability] model={mspec['model_name']} condition={condition} "
          f"n_scenarios={n_pairs} n_episodes={n_ep} T={T} (source: {stationary_path.name})")
    ms = ModelSignals(mspec["model_name"], device=device, dtype=mspec.get("dtype", "float32"),
                      symbols=(" A", " B"), feature_frame="post", framing=None)
    n_layers = ms.model.cfg.n_layers
    d_model = ms.model.cfg.d_model
    print(f"[decodability] loaded on {ms.device}; n_layers={n_layers} d_model={d_model}")

    all_feats, all_epi_better, all_epi_worse = [], [], []
    all_episode_id, all_scenario_id, all_trial_idx = [], [], []

    episode_counter = 0
    for pi in range(n_pairs):
        p_a, p_b = arm_probs[pi]
        better_arm = int(p_a < p_b)
        worse_arm = 1 - better_arm
        for i in range(n_ep):
            flip = bool(i % 2)
            choices_ep = choices[pi, i]
            revealed_ep = revealed[pi, i]


            state = BlockwiseBanditState(p_a_blocks=np.array([[p_a, p_b]]), block_len=T,
                                         condition=condition, rng=np.random.default_rng(0),
                                         a0=1.0, b0=1.0)
            state.history = list(zip(choices_ep.tolist(), revealed_ep.tolist()))
            sig = ideal_signals(state)
            epi = sig["oracle_epistemic"]  # [2, T]

            feats = extract_blockwise_replay_feats(ms.model, choices_ep, revealed_ep, T, block_len,
                                                    condition, flip=flip, verbose=True)  # [L, T, d]

            all_feats.append(feats)
            all_epi_better.append(epi[better_arm])
            all_epi_worse.append(epi[worse_arm])
            all_episode_id.append(np.full(T, episode_counter, dtype=int))
            all_scenario_id.append(np.full(T, pi, dtype=int))
            all_trial_idx.append(np.arange(T, dtype=int))
            episode_counter += 1

            print(f"[decodability] scenario {pi} (p={p_a:.1f}/{p_b:.1f}) episode {i}: "
                  f"extracted feats {feats.shape}")

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

    feats_all = np.concatenate(all_feats, axis=1)     # [L, N, d]
    epi_better_all = np.concatenate(all_epi_better)   # [N]
    epi_worse_all = np.concatenate(all_epi_worse)
    episode_id_all = np.concatenate(all_episode_id)
    scenario_id_all = np.concatenate(all_scenario_id)
    trial_idx_all = np.concatenate(all_trial_idx)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, feats=feats_all, epi_better=epi_better_all, epi_worse=epi_worse_all,
            episode_id=episode_id_all, scenario_id=scenario_id_all, trial_idx=trial_idx_all,
            n_layers=n_layers, d_model=d_model, model_key=model_key, condition=condition)
    print(f"[decodability] saved {out_path}  feats shape={feats_all.shape}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="config/models.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", default="informed")
    ap.add_argument("--n-episodes", type=int, default=None,
                    help="cap episodes/scenario (default: all in the source file)")
    ap.add_argument("--n-scenarios", type=int, default=None,
                    help="cap number of scenarios (default: all in the source file)")
    ap.add_argument("--output", default=None,
                    help="write to extension/blockwise/data/decodability/; "
                         "pass a filename, or an absolute path")
    args = ap.parse_args(argv)

    if args.output:
        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = DATA_DIR / out_path
    else:
        out_path = DATA_DIR / f"{args.model}_{args.condition}.npz"
    run_decodability_extraction(args.model, args.condition, out_path, models_path=args.models,
                                n_episodes=args.n_episodes, n_scenarios=args.n_scenarios)


if __name__ == "__main__":
    main()
