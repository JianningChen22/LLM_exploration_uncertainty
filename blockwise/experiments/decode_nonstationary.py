"""
Layer-sweep decodability (real R^2 + shuffled baseline) for all 11 targets --
epi/Q/ucb1_bonus/wilson_bonus x chosen/unchosen, rpe, pulls_arm0/1.

Usage:
    python extension/blockwise/experiments/decode_nonstationary.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
OUT_PATH = (Path(__file__).resolve().parent.parent.parent / "analysis" / "decodability_nonstationary"
           / "decoding_results_percell.npz")

from decodability_nonstationary_loader import PULLS_KEYS, RPE_KEY, TARGET_KEYS, load_decodability_cell

from cmi.probes.linear import layer_sweep

MODELS = ["gemma-2-9b-it", "qwen2.5-7b-instruct", "qwen2.5-14b-instruct"]
CONDITIONS = ("informed", "hidden")
FRAMINGS = ("reward", "decoupled")
PERSONAS = ("neutral", "explorer", "uncertainty_seeking")
GAPS = ("large", "middle", "small")
N_SHUFFLES = 10
ALL_KEYS = TARGET_KEYS + [RPE_KEY] + PULLS_KEYS


def cell_key(model, condition, framing, persona, gap):
    return f"{model}|{condition}|{framing}|{persona}|{gap}"


def run():
    results = dict(np.load(OUT_PATH)) if OUT_PATH.exists() else {}

    cells = [(model, condition, framing, persona, gap)
            for model in MODELS
            for condition in CONDITIONS
            for framing in FRAMINGS
            for persona in PERSONAS
            for gap in GAPS]
    print(f"[decode] {len(cells)} cells total", flush=True)

    for model, condition, framing, persona, gap in cells:
        ck = cell_key(model, condition, framing, persona, gap)
        if any(f"real_{ck}_{key}" in results for key in ALL_KEYS):
            print(f"[decode] {ck}: already done, skipping", flush=True)
            continue

        t0 = time.time()
        d = load_decodability_cell(model, condition, gap, framing, persona)
        n_layers = d["n_layers"]

        for key in ALL_KEYS:
            out = layer_sweep(d["feats"], d[key], groups=d["episode_id"], n_splits=5)
            results[f"real_{ck}_{key}"] = np.array([out[l]["cv_r2"] for l in range(n_layers)])
        print(f"[decode] {ck}: real sweep done for {len(ALL_KEYS)} targets "
             f"({time.time() - t0:.1f}s)", flush=True)

        rng = np.random.default_rng(0)
        for key in ALL_KEYS:
            curves = []
            for s in range(N_SHUFFLES):
                y_shuf = rng.permutation(d[key])
                out_s = layer_sweep(d["feats"], y_shuf, groups=d["episode_id"], n_splits=5, seed=s)
                curves.append([out_s[l]["cv_r2"] for l in range(n_layers)])
            results[f"null_{ck}_{key}"] = np.array(curves)  # [N_SHUFFLES, n_layers]
        print(f"[decode] {ck}: null baseline done for {len(ALL_KEYS)} targets "
             f"({time.time() - t0:.1f}s total)", flush=True)

        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = OUT_PATH.with_suffix(".tmp.npz")
        np.savez(tmp_path, **results)
        tmp_path.replace(OUT_PATH)
        print(f"[decode] checkpoint saved to {OUT_PATH} after {ck}", flush=True)

    print(f"[decode] all done, saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    run()
