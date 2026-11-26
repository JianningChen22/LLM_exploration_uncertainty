"""
Runner for the behavioral stationary experiment.

This script runs the behavioral stationary experiment using the blockwise bandit task.
It supports resuming from previous runs and provides per-trial progress visibility.

Usage:
    python extension/blockwise/experiments/behavioral_stationary_experiment.py \\
        --model qwen2.5-14b-instruct --condition hidden --n-episodes 20 \\
        --arm-probs "0.8,0.2 0.9,0.1 0.3,0.7 0.5,0.5" --T 30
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
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "behavioral_stationary"

from behavioral_analysis import per_trial_regret, random_policy_expected_regret, thompson_sampling_regret
from blockwise_bandit import BlockwiseBanditState, model_blockwise_walk

from cmi.signals.model_signals import ModelSignals

PROGRESS_EVERY = 10


def run_behavioral_stationary(model_key, condition, arm_probs, n_episodes, T, a0, b0, temp, seed,
                              out_path, models_path="config/models.yaml"):
    with open(models_path) as f:
        mcfg = yaml.safe_load(f)
    mspec = mcfg["models"][model_key]
    device = mcfg.get("device", "auto")

    n_pairs = len(arm_probs)

    if out_path.exists():
        prev = np.load(out_path)
        all_choices = prev["choices"].copy()
        all_revealed = prev["revealed"].copy()
        all_logit_diffs = prev["logit_diffs"].copy()
        all_regret = prev["regret"].copy()
        all_random_regret = prev["random_regret"].copy()
        all_thompson_regret = prev["thompson_regret"].copy()
        done = prev["done"].copy()
        print(f"[behavioral_stationary] resuming from {out_path} "
             f"({int(done.sum())}/{done.size} episodes already done)", flush=True)
    else:
        all_choices = np.zeros((n_pairs, n_episodes, T), dtype=int)
        all_revealed = np.zeros((n_pairs, n_episodes, T), dtype=int)
        all_logit_diffs = np.zeros((n_pairs, n_episodes, T))
        all_regret = np.zeros((n_pairs, n_episodes, T))
        all_random_regret = np.zeros((n_pairs, n_episodes, T))
        all_thompson_regret = np.zeros((n_pairs, n_episodes, T))
        done = np.zeros((n_pairs, n_episodes), dtype=bool)

    todo = [(pi, i) for pi in range(n_pairs) for i in range(n_episodes) if not done[pi, i]]
    print(f"[behavioral_stationary] model={mspec['model_name']} condition={condition} "
          f"arm_probs={arm_probs} n_episodes={n_episodes} T={T} temp={temp} -- "
          f"{len(todo)} episodes to run ({int(done.sum())} already done)", flush=True)
    if not todo:
        print("[behavioral_stationary] nothing to do", flush=True)
        return

    ms = ModelSignals(mspec["model_name"], device=device, dtype=mspec.get("dtype", "float32"),
                      symbols=(" A", " B"), feature_frame="post", framing=None)
    print(f"[behavioral_stationary] loaded on {ms.device}; A_id={ms.A_id} B_id={ms.B_id}", flush=True)

    ref_rng = np.random.default_rng(seed + 1_000_000)  # independent stream from episode generation

    def save():
        tmp_path = out_path.with_suffix(".tmp.npz")
        np.savez(tmp_path, choices=all_choices, revealed=all_revealed, logit_diffs=all_logit_diffs,
                regret=all_regret, random_regret=all_random_regret, thompson_regret=all_thompson_regret,
                done=done, arm_probs=np.array(arm_probs), T=T, a0=a0, b0=b0, temp=temp,
                n_episodes=n_episodes, condition=condition, seed=seed, model_key=model_key)
        os.replace(tmp_path, out_path)

    for pi, i in todo:
        p_a, p_b = arm_probs[pi]
        flip = bool(i % 2)
        episode_seed = seed * 100_000 + pi * 1000 + i
        state = BlockwiseBanditState(
            p_a_blocks=np.array([[p_a, p_b]]), block_len=T, condition=condition,
            rng=np.random.default_rng(episode_seed), a0=a0, b0=b0,
        )
        wrng = np.random.default_rng(episode_seed + 500_000)
        progress_prefix = f"[behavioral_stationary] (p_a={p_a},p_b={p_b}) episode {i}: "
        choices, revealed, logit_diffs = model_blockwise_walk(
            ms.model, state, [ms.A_id, ms.B_id], temp, wrng, flip=flip,
            progress_every=PROGRESS_EVERY, progress_prefix=progress_prefix)
        regret = per_trial_regret(state, choices)
        rand_regret = random_policy_expected_regret(state)
        thomp_regret = thompson_sampling_regret(state, ref_rng, a0=a0, b0=b0)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        all_choices[pi, i] = choices
        all_revealed[pi, i] = revealed
        all_logit_diffs[pi, i] = logit_diffs
        all_regret[pi, i] = regret
        all_random_regret[pi, i] = rand_regret
        all_thompson_regret[pi, i] = thomp_regret
        done[pi, i] = True
        save()

        cum_regret = regret.sum()
        better_arm = int(state.p_a_blocks[0].argmax())
        p_better = (choices == better_arm).mean()
        print(f"[behavioral_stationary] (p_a={p_a},p_b={p_b}) episode {i} (flip={flip}): "
              f"cum_regret={cum_regret:.2f}  P(choose better)={p_better:.3f}  "
              f"reward_rate={revealed.mean():.3f}  [{int(done.sum())}/{done.size} done]", flush=True)

    print(f"[behavioral_stationary] saved {out_path}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="config/models.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", choices=["informed", "hidden"], default="hidden")
    ap.add_argument("--n-episodes", type=int, default=20)
    ap.add_argument("--T", type=int, default=30, help="single block length = total episode length")
    ap.add_argument("--arm-probs", default="0.8,0.2 0.9,0.1 0.3,0.7 0.5,0.5",
                    help='space-separated "p_a,p_b" pairs')
    ap.add_argument("--a0", type=float, default=1.0)
    ap.add_argument("--b0", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default=None,
                    help="write to extension/blockwise/data/behavioral_stationary/ (created if "
                         "missing); pass just a filename, or an absolute path. Reruns with the "
                         "same --output resume, skipping completed episodes.")
    args = ap.parse_args(argv)

    arm_probs = [tuple(float(x) for x in pair.split(",")) for pair in args.arm_probs.split()]
    if args.output:
        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = DATA_DIR / out_path
    else:
        out_path = DATA_DIR / f"{args.model}_{args.condition}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_behavioral_stationary(args.model, args.condition, arm_probs, args.n_episodes, args.T,
                              args.a0, args.b0, args.temp, args.seed, out_path,
                              models_path=args.models)


if __name__ == "__main__":
    main()
