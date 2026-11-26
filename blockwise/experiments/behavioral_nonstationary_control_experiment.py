"""
Behavioral nonstationary control experiment.
This script runs the behavioral nonstationary control experiment using the blockwise bandit task.
It supports resuming from previous runs and provides per-trial progress visibility.

The experiment is fixed as control mode, with three gap conditions (large/middle/small) and a specified number of blocks and block length.

    # writes to <model>_<condition>_decoupled.npz:
    python extension/blockwise/experiments/behavioral_nonstationary_control_experiment.py \\
        --model qwen2.5-14b-instruct --condition hidden --framing decoupled --n-episodes 20
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "behavioral_nonstationary_control"

from behavioral_analysis import per_trial_regret, random_policy_expected_regret, thompson_sampling_regret
from blockwise_bandit import DEFAULT_A0, DEFAULT_B0, DEFAULT_BLOCK_LEN, DEFAULT_N_BLOCKS, PERSONAS, \
    make_blockwise_trajectory, model_blockwise_walk

from cmi.signals.model_signals import ModelSignals

# Predetermined per-block (p_a, p_b) pairs for each gap condition.
GAP_CONDITIONS = {
    "large": [(0.9, 0.1), (0.1, 0.9), (0.5, 0.5)],
    "middle": [(0.8, 0.2), (0.2, 0.8), (0.5, 0.5)],
    "small": [(0.7, 0.3), (0.3, 0.7), (0.5, 0.5)],
}

PROGRESS_EVERY = 10  # print (and implicitly, be able to diagnose stalls) every this many trials


def run_behavioral_nonstationary_control(model_key, condition, n_blocks, block_len, n_episodes,
                                         a0, b0, temp, seed, out_path,
                                         models_path="config/models.yaml", framing="reward",
                                         persona="neutral"):
    with open(models_path) as f:
        mcfg = yaml.safe_load(f)
    mspec = mcfg["models"][model_key]
    device = mcfg.get("device", "auto")

    T = n_blocks * block_len
    gap_names = list(GAP_CONDITIONS.keys())
    n_gaps = len(gap_names)

    if out_path.exists():
        prev = np.load(out_path)
        all_p_a_blocks = prev["p_a_blocks"].copy()
        all_choices = prev["choices"].copy()
        all_revealed = prev["revealed"].copy()
        all_logit_diffs = prev["logit_diffs"].copy()
        all_regret = prev["regret"].copy()
        all_random_regret = prev["random_regret"].copy()
        all_thompson_regret = prev["thompson_regret"].copy()
        done = prev["done"].copy()
        print(f"[behavioral_nonstationary_control] resuming from {out_path} "
             f"({int(done.sum())}/{done.size} episodes already done)", flush=True)
    else:
        all_p_a_blocks = np.zeros((n_gaps, n_episodes, n_blocks, 2))
        all_choices = np.zeros((n_gaps, n_episodes, T), dtype=int)
        all_revealed = np.zeros((n_gaps, n_episodes, T), dtype=int)
        all_logit_diffs = np.zeros((n_gaps, n_episodes, T))
        all_regret = np.zeros((n_gaps, n_episodes, T))
        all_random_regret = np.zeros((n_gaps, n_episodes, T))
        all_thompson_regret = np.zeros((n_gaps, n_episodes, T))
        done = np.zeros((n_gaps, n_episodes), dtype=bool)

    todo = [(gi, i) for gi in range(n_gaps) for i in range(n_episodes) if not done[gi, i]]
    print(f"[behavioral_nonstationary_control] model={mspec['model_name']} condition={condition} "
          f"framing={framing} persona={persona} n_blocks={n_blocks} block_len={block_len} T={T} "
          f"n_episodes_per_gap={n_episodes} (gaps={gap_names}) temp={temp} -- "
          f"{len(todo)} episodes to run ({int(done.sum())} already done)", flush=True)
    if not todo:
        print("[behavioral_nonstationary_control] nothing to do", flush=True)
        return

    ms = ModelSignals(mspec["model_name"], device=device, dtype=mspec.get("dtype", "float32"),
                      symbols=(" A", " B"), feature_frame="post", framing=None)
    print(f"[behavioral_nonstationary_control] loaded on {ms.device}; A_id={ms.A_id} B_id={ms.B_id}",
         flush=True)

    reset_at_boundaries = (condition == "informed")
    ref_rng = np.random.default_rng(seed + 1_000_000)

    def save():
        tmp_path = out_path.with_suffix(".tmp.npz")
        np.savez(tmp_path, p_a_blocks=all_p_a_blocks, choices=all_choices, revealed=all_revealed,
                logit_diffs=all_logit_diffs, regret=all_regret, random_regret=all_random_regret,
                thompson_regret=all_thompson_regret, done=done, gap_names=np.array(gap_names),
                n_blocks=n_blocks, block_len=block_len, T=T, a0=a0, b0=b0, temp=temp,
                n_episodes=n_episodes, condition=condition, framing=framing, persona=persona,
                seed=seed, model_key=model_key)
        os.replace(tmp_path, out_path)

    for gi, i in todo:
        gap_name = gap_names[gi]
        pair_set = GAP_CONDITIONS[gap_name]
        flip = bool(i % 2)
        episode_seed = seed * 100_000 + gi * 1000 + i
        state = make_blockwise_trajectory(n_blocks, block_len, condition, seed=episode_seed,
                                          a0=a0, b0=b0, pair_set=pair_set, framing=framing,
                                          persona=persona)
        wrng = np.random.default_rng(episode_seed + 500_000)
        progress_prefix = f"[behavioral_nonstationary_control] gap={gap_name} episode {i}: "
        choices, revealed, logit_diffs = model_blockwise_walk(
            ms.model, state, [ms.A_id, ms.B_id], temp, wrng, flip=flip,
            progress_every=PROGRESS_EVERY, progress_prefix=progress_prefix)
        regret = per_trial_regret(state, choices)
        rand_regret = random_policy_expected_regret(state)
        thomp_regret = thompson_sampling_regret(state, ref_rng, a0=a0, b0=b0,
                                                 reset_at_boundaries=reset_at_boundaries)

        # MPS cache management to avoid slowdowns.
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        all_p_a_blocks[gi, i] = state.p_a_blocks
        all_choices[gi, i] = choices
        all_revealed[gi, i] = revealed
        all_logit_diffs[gi, i] = logit_diffs
        all_regret[gi, i] = regret
        all_random_regret[gi, i] = rand_regret
        all_thompson_regret[gi, i] = thomp_regret
        done[gi, i] = True
        save()

        cum_regret = regret.sum()
        better_arms = state.p_a_blocks.argmax(axis=1) 
        better_per_trial = np.repeat(better_arms, block_len)
        p_better = (choices == better_per_trial).mean()
        print(f"[behavioral_nonstationary_control] gap={gap_name} episode {i} (flip={flip}): "
              f"cum_regret={cum_regret:.2f}  P(choose better)={p_better:.3f}  "
              f"reward_rate={revealed.mean():.3f}  [{int(done.sum())}/{done.size} done]", flush=True)

    print(f"[behavioral_nonstationary_control] saved {out_path}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="config/models.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", choices=["informed", "hidden"], default="informed")
    ap.add_argument("--framing", choices=["reward", "decoupled"], default="reward",
                    help="'decoupled' strips reward-maximization language from the prompt "
                         "(no true bandit-mechanics change) -- see blockwise_bandit.py's "
                         "module docstring")
    ap.add_argument("--persona", choices=list(PERSONAS), default="neutral",
                    help="'explorer' prepends a curious/exploratory persona sentence; "
                         "'uncertainty_seeking' prepends a persona sentence that explicitly attends to and seeks out uncertainty.")
    ap.add_argument("--n-blocks", type=int, default=DEFAULT_N_BLOCKS)
    ap.add_argument("--block-len", type=int, default=DEFAULT_BLOCK_LEN)
    ap.add_argument("--n-episodes", type=int, default=20,
                    help="episodes PER gap condition (large/middle/small) -- total episodes run "
                         "is 3x this")
    ap.add_argument("--a0", type=float, default=DEFAULT_A0)
    ap.add_argument("--b0", type=float, default=DEFAULT_B0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default=None,
                    help="write to extension/blockwise/data/behavioral_nonstationary_control/ "
                         "(created if missing); pass just a filename, or an absolute path. "
                         "Reruns with the same --output resume, skipping completed episodes.")
    args = ap.parse_args(argv)

    if args.output:
        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = DATA_DIR / out_path
    else:
        # non-default framing/persona gets a suffix so existing files/scripts to avoid conflicts.
        framing_suffix = "" if args.framing == "reward" else f"_{args.framing}"
        persona_suffix = "" if args.persona == "neutral" else f"_{args.persona}"
        out_path = DATA_DIR / f"{args.model}_{args.condition}{framing_suffix}{persona_suffix}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_behavioral_nonstationary_control(args.model, args.condition, args.n_blocks, args.block_len,
                                         args.n_episodes, args.a0, args.b0, args.temp, args.seed,
                                         out_path, models_path=args.models, framing=args.framing,
                                         persona=args.persona)


if __name__ == "__main__":
    main()
