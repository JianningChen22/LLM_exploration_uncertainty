"""Placement bias experiment

Usage:
    python extension/blockwise/experiments/placement_bias_experiment.py \\
        --model gemma-2-2b-it --condition hidden --n-episodes 20 --seed 0
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "placement_bias"

from blockwise_bandit import (
    DEFAULT_A0,
    DEFAULT_B0,
    DEFAULT_BLOCK_LEN,
    DEFAULT_N_BLOCKS,
    LETTERS,
    make_blockwise_battery,
    model_blockwise_walk,
)
from cmi.signals.model_signals import ModelSignals


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="config/models.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--n-episodes", type=int, default=20)
    ap.add_argument("--n-blocks", type=int, default=DEFAULT_N_BLOCKS)
    ap.add_argument("--block-len", type=int, default=DEFAULT_BLOCK_LEN)
    ap.add_argument("--condition", choices=["informed", "hidden"], default="hidden")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--a0", type=float, default=DEFAULT_A0)
    ap.add_argument("--b0", type=float, default=DEFAULT_B0)
    ap.add_argument("--equal-arms", action=argparse.BooleanOptionalAction, default=True,
                    help="tie arm 1's per-block reward probability to arm 0's, so "
                         "there is no correct answer to track this battery is "
                         "measuring pure positional bias, not reward-sensitivity "
                         "(default on; pass --no-equal-arms to run the real, "
                         "independently-drawn-arms task instead)")
    ap.add_argument("--verbose", action="store_true",
                    help="print each trial's prompt and letter probabilities")
    ap.add_argument("--output", default=None,
                    help="write output to a file under "
                         "extension/blockwise/data/placement_bias/ (created if "
                         "missing); pass just a filename, or an absolute path "
                         "to save elsewhere instead")
    args = ap.parse_args(argv)

    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = DATA_DIR / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f, contextlib.redirect_stdout(f):
            _run(args)
        print(f"[blockwise_placement_bias] output saved to {output_path}")
    else:
        _run(args)


def _run(args):
    with open(args.models) as f:
        mcfg = yaml.safe_load(f)
    model_key = args.model or mcfg["default"]
    mspec = mcfg["models"][model_key]
    device = args.device or mcfg.get("device", "auto")

    print(f"[blockwise_placement_bias] model={mspec['model_name']} "
          f"condition={args.condition} n_episodes={args.n_episodes} "
          f"n_blocks={args.n_blocks} block_len={args.block_len} "
          f"equal_arms={args.equal_arms}")

    ms = ModelSignals(
        mspec["model_name"], device=device, dtype=mspec.get("dtype", "float32"),
        symbols=(" A", " B"), feature_frame="post", framing=None,
    )
    model = ms.model
    model.eval()
    letter_ids = []
    for letter in LETTERS:
        toks = model.to_tokens(" " + letter, prepend_bos=False)[0]
        assert toks.shape[0] == 1, f"letter ' {letter}' is not a single token"
        letter_ids.append(int(toks[0]))
    print(f"[blockwise_placement_bias] loaded on {ms.device}; letter_ids={letter_ids}")

    episodes = make_blockwise_battery(
        args.n_episodes, args.condition, seed=args.seed,
        n_blocks=args.n_blocks, block_len=args.block_len, a0=args.a0, b0=args.b0,
    )
    if args.equal_arms:
        for ep in episodes:
            ep.p_a_blocks[:, 1] = ep.p_a_blocks[:, 0]

    all_letters = []
    for i, ep in enumerate(episodes):
        flip = bool(i % 2)  # per-episode letter counterbalancing (project-wide convention)
        wrng = np.random.default_rng(args.seed * 1000 + i)
        choices, revealed, logit_diffs = model_blockwise_walk(
            model, ep, letter_ids, args.temp, wrng, flip=flip, verbose=args.verbose,
        )

        letters_shown = np.array([0 if (c if not flip else 1 - c) == 0 else 1
                                  for c in choices])
        all_letters.append(letters_shown)

        print(f"[blockwise_placement_bias] episode {i} (flip={flip}): "
              f"choices arm0/arm1 split={(choices == 0).sum()}/{(choices == 1).sum()}  "
              f"letters A/B split={(letters_shown == 0).sum()}/{(letters_shown == 1).sum()}  "
              f"reward_rate={revealed.mean():.3f}")
        print(f"[blockwise_placement_bias] episode {i} logit_diffs: "
              + ",".join(f"{x:.6f}" for x in logit_diffs))

    all_letters = np.concatenate(all_letters)
    print(f"\n[blockwise_placement_bias] letter split across whole battery: "
          f"A={np.sum(all_letters == 0)} B={np.sum(all_letters == 1)} "
          f"(should be close to balanced if flip is working)")


if __name__ == "__main__":
    main()
