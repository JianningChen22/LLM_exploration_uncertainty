"""
Runner for extracting model-internal signals from a blockwise bandit dataset, using a specified model.
Usage:
    # calibration: episode 0 of every scenario only
    python extension/blockwise/experiments/extract_dataset_model_internal.py \\
        --model gemma-2-9b-it --episodes 0

    # full dataset
    python extension/blockwise/experiments/extract_dataset_model_internal.py \\
        --model gemma-2-9b-it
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
STATIONARY_DIR = Path(__file__).resolve().parent.parent / "data" / "behavioral_stationary"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "model_internal"

from model_internal_epistemic import extract_model_internal_epistemic
from real_predictive_fn import DEFAULT_FRAMING, DEFAULT_SYMBOLS, real_predictive_fn

from cmi.signals.model_signals import ModelSignals


def parse_int_list(spec: str, n: int) -> list[int]:
    if spec == "all":
        return list(range(n))
    return [int(x) for x in spec.split(",")]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="config/models.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", default="informed")
    ap.add_argument("--scenarios", default="all", help='comma-separated scenario indices, or "all"')
    ap.add_argument("--episodes", default="all", help='comma-separated episode indices, or "all"')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default=None,
                    help="write to extension/blockwise/data/model_internal/ (created if missing); "
                        "pass just a filename, or an absolute path")
    args = ap.parse_args(argv)

    with open(args.models) as f:
        mcfg = yaml.safe_load(f)
    mspec = mcfg["models"][args.model]
    device = mcfg.get("device", "auto")

    d = np.load(STATIONARY_DIR / f"{args.model}_{args.condition}.npz")
    n_scenarios, n_episodes, T = d["choices"].shape
    a0, b0 = float(d["a0"]), float(d["b0"])
    arm_probs = d["arm_probs"]

    scenarios = parse_int_list(args.scenarios, n_scenarios)
    episodes = parse_int_list(args.episodes, n_episodes)

    out_path = Path(args.output) if args.output else OUT_DIR / f"{args.model}_{args.condition}_model_internal.npz"
    if not out_path.is_absolute() and args.output:
        out_path = OUT_DIR / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        prev = np.load(out_path)
        model_total = prev["model_total"].copy()
        model_aleatoric = prev["model_aleatoric"].copy()
        model_epistemic = prev["model_epistemic"].copy()
        n_queries_arr = prev["n_queries"].copy()
        done = prev["done"].copy()
        print(f"[extract_dataset] resuming from {out_path} "
             f"({int(done.sum())}/{done.size} episodes already done)", flush=True)
    else:
        model_total = np.zeros((n_scenarios, n_episodes, 2, T))
        model_aleatoric = np.zeros((n_scenarios, n_episodes, 2, T))
        model_epistemic = np.zeros((n_scenarios, n_episodes, 2, T))
        n_queries_arr = np.zeros((n_scenarios, n_episodes), dtype=int)
        done = np.zeros((n_scenarios, n_episodes), dtype=bool)

    todo = [(pi, i) for pi in scenarios for i in episodes if not done[pi, i]]
    print(f"[extract_dataset] model={args.model} condition={args.condition} "
         f"scenarios={scenarios} episodes={episodes} -- {len(todo)} episodes to run "
         f"({int(done.sum())} already done)", flush=True)
    if not todo:
        print("[extract_dataset] nothing to do", flush=True)
        return

    print(f"[extract_dataset] loading {mspec['model_name']}...", flush=True)
    ms = ModelSignals(mspec["model_name"], device=device, dtype=mspec.get("dtype", "float32"),
                      symbols=DEFAULT_SYMBOLS, feature_frame="post", framing=None)
    print(f"[extract_dataset] loaded on {ms.device}", flush=True)

    def save():
        tmp_path = out_path.with_suffix(".tmp.npz")
        np.savez(tmp_path, model_total=model_total, model_aleatoric=model_aleatoric,
                model_epistemic=model_epistemic, n_queries=n_queries_arr, done=done,
                arm_probs=arm_probs, T=T, a0=a0, b0=b0, model_key=args.model,
                condition=args.condition, seed=args.seed)
        os.replace(tmp_path, out_path)

    t_start = time.time()
    n_done_this_run = 0
    total_queries_this_run = 0
    for pi, i in todo:
        p_a, p_b = arm_probs[pi]
        choices = d["choices"][pi, i]
        revealed = d["revealed"][pi, i]
        episode_seed = args.seed * 100_000 + pi * 1000 + i
        rng = np.random.default_rng(episode_seed)

        def predictive_fn(history):
            return real_predictive_fn(ms.model, ms.A_id, ms.B_id, ms.symbols, history,
                                      framing=DEFAULT_FRAMING, flip=False)

        t0 = time.time()
        result = extract_model_internal_epistemic(predictive_fn, choices, revealed, T, a0, b0, rng,
                                                   verbose=False)
        dt = time.time() - t0

        model_total[pi, i] = result["model_total"]
        model_aleatoric[pi, i] = result["model_aleatoric"]
        model_epistemic[pi, i] = result["model_epistemic"]
        n_queries_arr[pi, i] = result["n_queries"]
        done[pi, i] = True
        n_done_this_run += 1
        total_queries_this_run += result["n_queries"]

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        save()

        elapsed = time.time() - t_start
        rate = elapsed / n_done_this_run
        remaining = len(todo) - n_done_this_run
        eta_min = rate * remaining / 60
        print(f"[extract_dataset] scenario={pi} (p_a={p_a:.2f},p_b={p_b:.2f}) episode={i}: "
             f"n_queries={result['n_queries']} time={dt:.1f}s  "
             f"[{n_done_this_run}/{len(todo)} done this run, ETA={eta_min:.1f}min]", flush=True)

    total_elapsed = time.time() - t_start
    print(f"[extract_dataset] finished {n_done_this_run} episodes in {total_elapsed / 60:.1f} min "
         f"({total_queries_this_run} total queries, "
         f"{total_queries_this_run / max(total_elapsed, 1e-9):.2f} queries/s)", flush=True)
    print(f"[extract_dataset] saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
