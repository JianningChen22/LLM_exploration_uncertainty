"""
Get the mean ablation vector (steering vector) for four signals (epi-uncertainty and action value)

Usage:
    python extension/blockwise/experiments/fit_ablation_directions.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ablation import fit_directions_for_target
from decodability_nonstationary_loader import load_decodability_cell

MODELS = ["gemma-2-9b-it", "qwen2.5-7b-instruct", "qwen2.5-14b-instruct"]
GAPS = ("large", "middle", "small")
TARGETS = ["epi_chosen", "epi_unchosen", "Q_chosen", "Q_unchosen"]
DECODE_RESULTS_PATH = (Path(__file__).resolve().parent.parent.parent / "analysis"
                       / "decodability_nonstationary" / "decoding_results_percell.npz")
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "ablation_directions.npz"


def qualifying_layers(decode_results, model, gap, target):
    ck = f"{model}|informed|reward|neutral|{gap}"
    real = decode_results[f"real_{ck}_{target}"]
    null_max = decode_results[f"null_{ck}_{target}"].max(axis=0)
    return np.where((real > 0) & (real > null_max))[0].tolist()


def run():
    t0 = time.time()
    decode_results = dict(np.load(DECODE_RESULTS_PATH))
    out = {}
    for model in MODELS:
        for gap in GAPS:
            cell = load_decodability_cell(model, "informed", gap, framing="reward", persona="neutral")
            for target in TARGETS:
                layers = qualifying_layers(decode_results, model, gap, target)
                print(f"[fit_directions] {model} {gap} {target}: {len(layers)} qualifying layers "
                     f"{layers}", flush=True)
                if not layers:
                    continue
                directions, c0s = fit_directions_for_target(cell, target, layers)
                out[f"layers_{model}_{gap}_{target}"] = np.array(layers)
                for layer in layers:
                    out[f"direction_{model}_{gap}_{target}_L{layer}"] = directions[layer]
                    out[f"c0_{model}_{gap}_{target}_L{layer}"] = np.array(c0s[layer])
            print(f"[fit_directions] {model} {gap}: done  ({time.time() - t0:.0f}s elapsed)", flush=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_PATH, **out)
    print(f"[fit_directions] saved {len(out)} arrays to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    run()
