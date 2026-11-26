"""
Nonstationary decodability extraction: replays real nonstationary (blockwise, control-mode)
episodes -- the same task the cognitive models were fit on -- to cache full-layer
residual-stream activations, paired with the internal variables in cognitive models.

Usage:
    python extension/blockwise/experiments/blockwise_decodability_nonstationary_experiment.py \\
        --model gemma-2-9b-it --condition informed --framing reward --persona neutral \\
        --n-episodes 10
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
NONSTAT_DIR = Path(__file__).resolve().parent.parent / "data" / "behavioral_nonstationary_control"
COGMODEL_RESULTS_DIR = Path(__file__).resolve().parent.parent / "cogmodel" / "results"
OUT_ROOT = Path(__file__).resolve().parent.parent / "data" / "decodability_nonstationary"

from blockwise_uncertainty import BlockwiseBanditState, ideal_signals
from cogmodel_signals import (compute_Q_trajectory, compute_ucb1_bonus_trajectory,
                              compute_wilson_bonus_trajectory)
from extract_blockwise_feats import extract_blockwise_replay_feats

from cmi.signals.model_signals import ModelSignals


def _framing_suffix(framing: str) -> str:
    return "" if framing == "reward" else f"_{framing}"


def _persona_suffix(persona: str) -> str:
    return "" if persona == "neutral" else f"_{persona}"


def load_fitted_alphas(model_key: str, condition: str, gap: str, framing: str, persona: str) -> dict:
    """alpha_mean for the Wilson and UCB1 models, from the already-completed Stan fits."""
    suffix = _persona_suffix(persona)
    fname = f"cv_results_choice_{framing}{suffix}.json"
    cv = json.loads((COGMODEL_RESULTS_DIR / fname).read_text())
    ckey = f"{model_key}|{condition}|{gap}"
    return {
        "wilson_alpha": cv["model2b_wilson"][ckey]["full"]["alpha_mean"],
        "ucb1_alpha": cv["model2a_ucb1"][ckey]["full"]["alpha_mean"],
    }


def run(model_key: str, condition: str, framing: str, persona: str, n_episodes: int,
       models_path: str):
    with open(models_path) as f:
        mcfg = yaml.safe_load(f)
    mspec = mcfg["models"][model_key]
    device = mcfg.get("device", "auto")

    behavioral_path = NONSTAT_DIR / f"{model_key}_{condition}{_framing_suffix(framing)}{_persona_suffix(persona)}.npz"
    d = np.load(behavioral_path)
    gap_names = list(d["gap_names"])
    choices_all = d["choices"]     # [n_gaps, n_episodes_avail, T]
    revealed_all = d["revealed"]   # [n_gaps, n_episodes_avail, T]
    p_a_blocks_all = d["p_a_blocks"]  # [n_gaps, n_episodes_avail, n_blocks, 2]
    a0, b0 = float(d["a0"]), float(d["b0"])
    block_len = int(d["block_len"])
    T = int(d["T"])
    n_gaps, n_ep_avail, _ = choices_all.shape
    n_ep = min(n_episodes, n_ep_avail)

    out_dir = OUT_ROOT / f"{model_key}_{condition}{_framing_suffix(framing)}{_persona_suffix(persona)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for gi, gname in enumerate(gap_names):
        for ei in range(n_ep):
            out_path = out_dir / f"gap_{gname}_ep{ei:02d}.npz"
            if not out_path.exists():
                todo.append((gi, gname, ei))
    print(f"[decodability_ns] {model_key} {condition} {framing} {persona}: "
         f"{len(todo)}/{n_gaps * n_ep} (gap,episode) cells still to extract", flush=True)
    if not todo:
        print("[decodability_ns] nothing to do, exiting", flush=True)
        return

    print(f"[decodability_ns] loading {mspec['model_name']}...", flush=True)
    ms = ModelSignals(mspec["model_name"], device=device, dtype=mspec.get("dtype", "float32"),
                      symbols=(" A", " B"), feature_frame="post", framing=None)
    n_layers = ms.model.cfg.n_layers
    d_model = ms.model.cfg.d_model
    print(f"[decodability_ns] loaded on {ms.device}; n_layers={n_layers} d_model={d_model}", flush=True)

    t_start = time.time()
    for done_count, (gi, gname, ei) in enumerate(todo):
        out_path = out_dir / f"gap_{gname}_ep{ei:02d}.npz"
        alphas = load_fitted_alphas(model_key, condition, gname, framing, persona)

        choices_ep = choices_all[gi, ei]
        revealed_ep = revealed_all[gi, ei]
        flip = bool(ei % 2)

        state = BlockwiseBanditState(p_a_blocks=p_a_blocks_all[gi, ei], block_len=block_len,
                                     condition=condition, rng=np.random.default_rng(0),
                                     a0=a0, b0=b0)
        state.history = list(zip(choices_ep.tolist(), revealed_ep.tolist()))
        sig = ideal_signals(state, hazard=1.0 / block_len)
        epi_by_arm = sig["oracle_epistemic"] if condition == "informed" else sig["bocpd_epistemic"]

        Q = compute_Q_trajectory(choices_ep, revealed_ep, alphas["wilson_alpha"])
        ucb1_bonus = compute_ucb1_bonus_trajectory(choices_ep, alphas["ucb1_alpha"])
        wilson_bonus = compute_wilson_bonus_trajectory(choices_ep, alphas["wilson_alpha"])

        t0 = time.time()
        feats = extract_blockwise_replay_feats(ms.model, choices_ep, revealed_ep, T, block_len,
                                               condition, flip=flip, verbose=True,
                                               framing=framing, persona=persona)
        dt = time.time() - t0

        tmp_path = out_path.with_suffix(".tmp.npz")
        np.savez(tmp_path, feats=feats, epi_arm0=epi_by_arm[0], epi_arm1=epi_by_arm[1],
                Q_arm0=Q[:, 0], Q_arm1=Q[:, 1],
                ucb1_bonus_arm0=ucb1_bonus[:, 0], ucb1_bonus_arm1=ucb1_bonus[:, 1],
                wilson_bonus_arm0=wilson_bonus[:, 0], wilson_bonus_arm1=wilson_bonus[:, 1],
                choices=choices_ep, revealed=revealed_ep, flip=flip, gap=gname, episode=ei,
                n_layers=n_layers, d_model=d_model,
                wilson_alpha=alphas["wilson_alpha"], ucb1_alpha=alphas["ucb1_alpha"])
        tmp_path.replace(out_path)

        elapsed = time.time() - t_start
        avg = elapsed / (done_count + 1)
        remaining = avg * (len(todo) - done_count - 1)
        print(f"[decodability_ns] gap={gname} episode {ei}: extracted feats {feats.shape} "
             f"({dt:.1f}s)  [{done_count + 1}/{len(todo)}]  "
             f"elapsed={elapsed / 60:.1f}m  est_remaining={remaining / 60:.1f}m", flush=True)

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    print(f"[decodability_ns] done: {len(todo)} episodes extracted to {out_dir}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="config/models.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", choices=["informed", "hidden"], required=True)
    ap.add_argument("--framing", choices=["reward", "decoupled"], default="reward")
    ap.add_argument("--persona", choices=["neutral", "explorer", "uncertainty_seeking"],
                    default="neutral")
    ap.add_argument("--n-episodes", type=int, default=10,
                    help="episodes per gap condition to extract (resumable -- a later call "
                         "with a larger value only extracts the missing episodes)")
    args = ap.parse_args(argv)

    run(args.model, args.condition, args.framing, args.persona, args.n_episodes, args.models)


if __name__ == "__main__":
    main()
