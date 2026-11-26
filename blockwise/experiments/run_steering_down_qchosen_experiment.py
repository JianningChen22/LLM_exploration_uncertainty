"""
Negative steering for the chosen arm's action value

Usage:
    python extension/blockwise/experiments/run_steering_down_qchosen_experiment.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from blockwise_bandit import render_blockwise_prompt
from decodability_nonstationary_loader import load_decodability_cell
from steering import build_combined_steering_hooks, compute_residual_std

from cmi.signals.model_signals import ModelSignals

MODELS = ["gemma-2-9b-it", "qwen2.5-7b-instruct", "qwen2.5-14b-instruct"]
GAPS = ["large", "middle", "small"]
CONDITION, FRAMING, PERSONA = "informed", "reward", "neutral"
K_VALUES = [-1, -3, -6, -9]
TARGETS = ["Q_chosen"]
PROGRESS_EVERY = 10

DIRECTIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "ablation_directions.npz"
EPISODES_DIR = Path(__file__).resolve().parent.parent / "data" / "decodability_nonstationary"
COMBINED_ZERO_DIR = Path(__file__).resolve().parent.parent / "data" / "ablation_results_combined_zero"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "steering_down_qchosen"


def build_hooks_per_k(directions, model_key: str, gap: str):
    """get the hook for the steering vector and calibrates the size"""
    cell = load_decodability_cell(model_key, CONDITION, gap, framing=FRAMING, persona=PERSONA)

    per_layer_pairs_unit = {}  # dict[layer] -> list of (direction, residual_std)
    residual_std_cache = {}
    for target in TARGETS:
        layers_key = f"layers_{model_key}_{gap}_{target}"
        if layers_key not in directions:
            continue
        for layer in directions[layers_key].tolist():
            d = directions[f"direction_{model_key}_{gap}_{target}_L{layer}"]
            if layer not in residual_std_cache:
                residual_std_cache[layer] = compute_residual_std(cell, layer)
            per_layer_pairs_unit.setdefault(layer, []).append((d, residual_std_cache[layer]))

    hooks_by_k = {}
    for K in K_VALUES:
        per_layer_pairs = {layer: [(d, K * std) for d, std in pairs]
                           for layer, pairs in per_layer_pairs_unit.items()}
        hooks_by_k[K] = build_combined_steering_hooks(per_layer_pairs)
    return hooks_by_k


def out_path_for(model_key: str, gap: str) -> Path:
    return OUT_DIR / f"{model_key}_{CONDITION}_{gap}.npz"


def steer_cell(model, A_id, B_id, directions, model_key: str, gap: str):
    hooks_by_k = build_hooks_per_k(directions, model_key, gap)

    cell_dir = EPISODES_DIR / f"{model_key}_{CONDITION}"
    ep_files = sorted(cell_dir.glob(f"gap_{gap}_ep*.npz"))
    n_episodes = len(ep_files)
    T = len(np.load(ep_files[0])["choices"])
    block_len = 20

    combined_zero_path = COMBINED_ZERO_DIR / f"{model_key}_{CONDITION}_{gap}.npz"
    combined_zero = np.load(combined_zero_path)
    assert combined_zero["done"].all()
    source_original_logit_A = combined_zero["original_logit_A"]
    source_original_logit_B = combined_zero["original_logit_B"]
    source_flip = combined_zero["flip"]

    out_path = out_path_for(model_key, gap)
    if out_path.exists():
        prev = dict(np.load(out_path))
        done = prev["done"].copy()
        flip_arr = prev["flip"].copy()
        steered_A = {K: prev[f"steered_logit_A_K{K}"].copy() for K in K_VALUES}
        steered_B = {K: prev[f"steered_logit_B_K{K}"].copy() for K in K_VALUES}
    else:
        done = np.zeros(n_episodes, dtype=bool)
        flip_arr = np.zeros(n_episodes, dtype=bool)
        steered_A = {K: np.full((n_episodes, T), np.nan) for K in K_VALUES}
        steered_B = {K: np.full((n_episodes, T), np.nan) for K in K_VALUES}

    def save():
        import os
        tmp_path = out_path.with_suffix(".tmp.npz")
        save_kwargs = {"original_logit_A": source_original_logit_A, "original_logit_B": source_original_logit_B}
        for K in K_VALUES:
            save_kwargs[f"steered_logit_A_K{K}"] = steered_A[K]
            save_kwargs[f"steered_logit_B_K{K}"] = steered_B[K]
        np.savez(tmp_path, done=done, flip=flip_arr, model=model_key, condition=CONDITION,
                gap=gap, framing=FRAMING, persona=PERSONA, **save_kwargs)
        os.replace(tmp_path, out_path)

    if done.all():
        print(f"[steering_down_qchosen] {model_key} {gap}: already done, skipping", flush=True)
        return

    for ei, ep_file in enumerate(ep_files):
        if done[ei]:
            continue
        ep = np.load(ep_file)
        choices_ep, revealed_ep, flip = ep["choices"], ep["revealed"], bool(ep["flip"])
        flip_arr[ei] = flip
        assert flip == bool(source_flip[ei])

        t_ep_start = time.time()
        history: list[tuple[int, int, int]] = []
        for t in range(T):
            prompt = render_blockwise_prompt(history, t, T, block_len, condition=CONDITION,
                                             flip=flip, framing=FRAMING, persona=PERSONA)
            tokens = model.to_tokens(prompt)

            for K in K_VALUES:
                with torch.no_grad():
                    logits = model.run_with_hooks(tokens, fwd_hooks=hooks_by_k[K])
                raw = logits[0, -1, [A_id, B_id]].float()
                steered_A[K][ei, t] = float(raw[0])
                steered_B[K][ei, t] = float(raw[1])

            history.append((t, int(choices_ep[t]), int(revealed_ep[t])))

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

            if (t + 1) % PROGRESS_EVERY == 0 or t == T - 1:
                print(f"[steering_down_qchosen] {model_key} {gap} episode {ei}: trial {t + 1}/{T}", flush=True)

        done[ei] = True
        save()
        print(f"[steering_down_qchosen] {model_key} {gap} episode {ei} done ({time.time() - t_ep_start:.0f}s)  "
             f"[{int(done.sum())}/{n_episodes} episodes]", flush=True)

    print(f"[steering_down_qchosen] {model_key} {gap}: all done", flush=True)


def run():
    with open("config/models.yaml") as f:
        mcfg = yaml.safe_load(f)
    directions = np.load(DIRECTIONS_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    t_job_start = time.time()
    for model_key in MODELS:
        mspec = mcfg["models"][model_key]
        device = mcfg.get("device", "auto")

        # skip loading this model entirely if every gap for it is already fully done
        all_gaps_done = all(
            out_path_for(model_key, gap).exists() and np.load(out_path_for(model_key, gap))["done"].all()
            for gap in GAPS)
        if all_gaps_done:
            print(f"[steering_down_qchosen] {model_key}: all gaps already done, skipping model load", flush=True)
            continue

        print(f"[steering_down_qchosen] loading {mspec['model_name']}...", flush=True)
        ms = ModelSignals(mspec["model_name"], device=device, dtype=mspec.get("dtype", "float32"),
                          symbols=(" A", " B"), feature_frame="post", framing=None)
        model = ms.model
        A_id, B_id = ms.A_id, ms.B_id
        print(f"[steering_down_qchosen] loaded {model_key} on {ms.device}; A_id={A_id} B_id={B_id}", flush=True)

        for gap in GAPS:
            steer_cell(model, A_id, B_id, directions, model_key, gap)

        del model, ms
        print(f"[steering_down_qchosen] {model_key}: done ({((time.time() - t_job_start) / 60):.1f}m elapsed total)", flush=True)

    print("[steering_down_qchosen] all done", flush=True)


if __name__ == "__main__":
    run()
