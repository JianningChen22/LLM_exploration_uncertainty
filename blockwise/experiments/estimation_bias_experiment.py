"""Estimation bias experiment

Usage:
    python extension/blockwise/experiments/estimation_bias_experiment.py \\
        --model qwen2.5-14b-instruct --n-repeats 15
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "estimation_bias"

from real_predictive_fn import DEFAULT_FRAMING, DEFAULT_SYMBOLS, real_predictive_fn

from cmi.signals.model_signals import ModelSignals
from cmi.tasks.bayesian_seq import make_episode


def run_estimation_bias_sweep(model_key, theta_grid, T_grid, n_repeats, a0, b0, seed, out_path,
                              models_path="config/models.yaml"):
    with open(models_path) as f:
        mcfg = yaml.safe_load(f)
    mspec = mcfg["models"][model_key]
    device = mcfg.get("device", "auto")

    print(f"[estimation_bias] model={mspec['model_name']} theta_grid={theta_grid} "
          f"T_grid={T_grid} n_repeats={n_repeats} a0={a0} b0={b0}")
    ms = ModelSignals(mspec["model_name"], device=device, dtype=mspec.get("dtype", "float32"),
                      symbols=DEFAULT_SYMBOLS, feature_frame="post", framing=None)
    print(f"[estimation_bias] loaded on {ms.device}; 1_id={ms.A_id} 0_id={ms.B_id}")

    rng = np.random.default_rng(seed)
    n_theta, n_T = len(theta_grid), len(T_grid)
    mean_est = np.zeros((n_theta, n_T))
    std_est = np.zeros((n_theta, n_T))
    all_readings = np.zeros((n_theta, n_T, n_repeats))
    for ti, theta in enumerate(theta_grid):
        for Ti, T in enumerate(T_grid):
            readings = np.zeros(n_repeats)
            for r in range(n_repeats):
                ep = make_episode(T, a0, b0, rng, theta_fixed=theta)
                history = ep.outcomes.tolist()
                readings[r] = real_predictive_fn(ms.model, ms.A_id, ms.B_id, ms.symbols,
                                                 history, framing=DEFAULT_FRAMING, flip=False)
            all_readings[ti, Ti] = readings
            mean_est[ti, Ti] = readings.mean()
            std_est[ti, Ti] = readings.std(ddof=1)
            print(f"[estimation_bias] theta={theta:.2f}  T={T:3d}  "
                  f"mean_est={mean_est[ti, Ti]:.4f}(+/-{std_est[ti, Ti]:.4f})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, theta_grid=np.array(theta_grid), T_grid=np.array(T_grid),
            mean_est=mean_est, std_est=std_est, all_readings=all_readings,
            a0=a0, b0=b0, n_repeats=n_repeats, seed=seed, model_key=model_key)
    print(f"[estimation_bias] saved {out_path}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="config/models.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--theta-grid", default="0.1,0.3,0.5,0.7,0.9")
    ap.add_argument("--T-grid", default="5,10,20,40")
    ap.add_argument("--n-repeats", type=int, default=15)
    ap.add_argument("--a0", type=float, default=1.0)
    ap.add_argument("--b0", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default=None,
                    help="write to extension/blockwise/data/estimation_bias/ (created if "
                         "missing); pass just a filename, or an absolute path")
    args = ap.parse_args(argv)

    theta_grid = [float(x) for x in args.theta_grid.split(",")]
    T_grid = [int(x) for x in args.T_grid.split(",")]
    if args.output:
        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = DATA_DIR / out_path
    else:
        out_path = DATA_DIR / f"{args.model}.npz"
    run_estimation_bias_sweep(args.model, theta_grid, T_grid, args.n_repeats, args.a0, args.b0,
                              args.seed, out_path, models_path=args.models)


if __name__ == "__main__":
    main()
