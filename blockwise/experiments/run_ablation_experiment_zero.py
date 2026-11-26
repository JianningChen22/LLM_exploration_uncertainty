"""
Zero-ablation experiment code

Usage:
    python extension/blockwise/experiments/run_ablation_experiment_zero.py --model gemma-2-9b-it
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ablation import build_ablation_hooks
from blockwise_bandit import render_blockwise_prompt

from cmi.signals.model_signals import ModelSignals

CONDITION = "informed"
FRAMING = "reward"
PERSONA = "neutral"
GAPS = ("large", "middle", "small")
TARGETS = ["epi_chosen", "epi_unchosen", "Q_chosen", "Q_unchosen"]
PROGRESS_EVERY = 10

DIRECTIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "ablation_directions.npz"
EPISODES_DIR = Path(__file__).resolve().parent.parent / "data" / "decodability_nonstationary"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "ablation_results_zero"
COMBINED_ZERO_DIR = Path(__file__).resolve().parent.parent / "data" / "ablation_results_combined_zero"


def load_hooks_for_cell(directions, model_key, gap):
    """Same exact-qualifying-layer-set logic as run_ablation_experiment.py, but c0 forced to
    0.0 (zero-ablation) instead of the fitted mean projection."""
    hooks = {}
    for target in TARGETS:
        layers_key = f"layers_{model_key}_{gap}_{target}"
        if layers_key not in directions:
            continue
        layers = directions[layers_key].tolist()
        directions_by_layer = {l: directions[f"direction_{model_key}_{gap}_{target}_L{l}"] for l in layers}
        c0_by_layer = {l: 0.0 for l in layers}
        hooks[target] = build_ablation_hooks(directions_by_layer, c0_by_layer, layers)
    return hooks


def run(model_key: str, models_path: str = "config/models.yaml"):
    with open(models_path) as f:
        mcfg = yaml.safe_load(f)
    mspec = mcfg["models"][model_key]
    device = mcfg.get("device", "auto")

    directions = np.load(DIRECTIONS_PATH)

    cell_dir = EPISODES_DIR / f"{model_key}_{CONDITION}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    first_ep = np.load(next(cell_dir.glob("gap_large_ep*.npz")))
    T = len(first_ep["choices"])
    block_len = 20

    todo = []
    for gap in GAPS:
        ep_files = sorted(cell_dir.glob(f"gap_{gap}_ep*.npz"))
        n_episodes = len(ep_files)
        out_path = OUT_DIR / f"{model_key}_{CONDITION}_{gap}.npz"
        if out_path.exists():
            done = np.load(out_path)["done"].copy()
        else:
            done = np.zeros(n_episodes, dtype=bool)
        todo += [(gap, ei) for ei in range(n_episodes) if not done[ei]]
    print(f"[ablation_zero] {model_key}: {len(todo)} (gap, episode) cells still to run "
         f"({len(TARGETS)} targets x {T} trials each; original logits reused from "
         f"ablation_results_combined_zero/)", flush=True)
    if not todo:
        print("[ablation_zero] nothing to do, exiting", flush=True)
        return

    print(f"[ablation_zero] loading {mspec['model_name']}...", flush=True)
    ms = ModelSignals(mspec["model_name"], device=device, dtype=mspec.get("dtype", "float32"),
                      symbols=(" A", " B"), feature_frame="post", framing=None)
    model = ms.model
    A_id, B_id = ms.A_id, ms.B_id
    print(f"[ablation_zero] loaded on {ms.device}; A_id={A_id} B_id={B_id}", flush=True)

    t_job_start = time.time()
    n_done_total = 0
    for gap in GAPS:
        ep_files = sorted(cell_dir.glob(f"gap_{gap}_ep*.npz"))
        n_episodes = len(ep_files)
        out_path = OUT_DIR / f"{model_key}_{CONDITION}_{gap}.npz"

        combined_zero_path = COMBINED_ZERO_DIR / f"{model_key}_{CONDITION}_{gap}.npz"
        combined_zero = np.load(combined_zero_path)
        assert combined_zero["done"].all(), (
            f"ablation_results_combined_zero/{combined_zero_path.name} is not fully done -- "
            "can't reuse its original logits until it finishes for this (model, gap)")
        source_original_logit_A = combined_zero["original_logit_A"]
        source_original_logit_B = combined_zero["original_logit_B"]
        source_flip = combined_zero["flip"]

        if out_path.exists():
            prev = dict(np.load(out_path))
            done = prev["done"].copy()
            flip_arr = prev["flip"].copy()
            ablated_A = {t: prev[f"ablated_logit_A_{t}"].copy() for t in TARGETS}
            ablated_B = {t: prev[f"ablated_logit_B_{t}"].copy() for t in TARGETS}
        else:
            done = np.zeros(n_episodes, dtype=bool)
            flip_arr = np.zeros(n_episodes, dtype=bool)
            ablated_A = {t: np.full((n_episodes, T), np.nan) for t in TARGETS}
            ablated_B = {t: np.full((n_episodes, T), np.nan) for t in TARGETS}

        original_logit_A = source_original_logit_A
        original_logit_B = source_original_logit_B

        if done.all():
            continue

        hooks = load_hooks_for_cell(directions, model_key, gap)

        def save():
            tmp_path = out_path.with_suffix(".tmp.npz")
            original_logit_diff = original_logit_A - original_logit_B
            save_kwargs = {"original_logit_diff": original_logit_diff}
            for t in TARGETS:
                save_kwargs[f"ablated_logit_A_{t}"] = ablated_A[t]
                save_kwargs[f"ablated_logit_B_{t}"] = ablated_B[t]
                save_kwargs[f"ablated_logit_diff_{t}"] = ablated_A[t] - ablated_B[t]
            np.savez(tmp_path, done=done, flip=flip_arr, original_logit_A=original_logit_A,
                    original_logit_B=original_logit_B, model=model_key, condition=CONDITION,
                    gap=gap, framing=FRAMING, persona=PERSONA, **save_kwargs)
            os.replace(tmp_path, out_path)

        for ei, ep_file in enumerate(ep_files):
            if done[ei]:
                continue
            ep = np.load(ep_file)
            choices_ep, revealed_ep, flip = ep["choices"], ep["revealed"], bool(ep["flip"])
            flip_arr[ei] = flip
            assert flip == bool(source_flip[ei]), (
                f"flip mismatch vs ablation_results_combined_zero for {model_key} {gap} ep{ei} -- "
                "original logits wouldn't correspond to the same prompts")

            t_ep_start = time.time()
            history: list[tuple[int, int, int]] = []
            for t in range(T):
                prompt = render_blockwise_prompt(history, t, T, block_len, condition=CONDITION,
                                                 flip=flip, framing=FRAMING, persona=PERSONA)
                tokens = model.to_tokens(prompt)

                for target in TARGETS:
                    if target not in hooks:
                        continue  # if no layer got selected, pass
                    with torch.no_grad():
                        logits = model.run_with_hooks(tokens, fwd_hooks=hooks[target])
                    raw = logits[0, -1, [A_id, B_id]].float()
                    ablated_A[target][ei, t] = float(raw[0])
                    ablated_B[target][ei, t] = float(raw[1])

                history.append((t, int(choices_ep[t]), int(revealed_ep[t])))

                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()

                if (t + 1) % PROGRESS_EVERY == 0 or t == T - 1:
                    print(f"[ablation_zero] {model_key} gap={gap} episode {ei}: trial {t + 1}/{T}",
                         flush=True)

            done[ei] = True
            save()
            n_done_total += 1
            elapsed = time.time() - t_job_start
            avg = elapsed / n_done_total
            remaining = avg * (len(todo) - n_done_total)
            print(f"[ablation_zero] {model_key} gap={gap} episode {ei} done "
                 f"({time.time() - t_ep_start:.0f}s)  [{n_done_total}/{len(todo)} episodes]  "
                 f"elapsed={elapsed / 60:.1f}m  est_remaining={remaining / 60:.1f}m", flush=True)

    print(f"[ablation_zero] {model_key}: all done", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="config/models.yaml")
    ap.add_argument("--model", required=True)
    args = ap.parse_args(argv)
    run(args.model, args.models)


if __name__ == "__main__":
    main()
