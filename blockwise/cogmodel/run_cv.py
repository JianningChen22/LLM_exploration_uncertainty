"""
K-fold cross-validation for model comparison

--target {choice,prob}: whether the fitting target is the actual discrete choice ("choice") 
                        or the LLM's own output probability ("prob").
--framing {reward,decoupled}: the dataset own condition.

Usage:
    python extension/blockwise/cogmodel/run_cv.py --target choice --framing reward
    python extension/blockwise/cogmodel/run_cv.py --target prob --framing decoupled
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cmdstanpy
import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_prep import CELLS, load_cell_basic, load_cell_with_epistemic

STAN_DIR = Path(__file__).resolve().parent / "stan"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

COGMODELS = ["model1_baseline", "model2a_ucb1", "model2b_wilson", "model2c_ideal_observer"]
N_FOLDS = 10
CHAINS = 4
ITER_WARMUP = 1000
ITER_SAMPLING = 1000
FOLD_SEED = 42


def make_folds(n_episodes: int, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create K-fold train/test splits for episodes."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_episodes)
    fold_sizes = np.full(n_folds, n_episodes // n_folds)
    fold_sizes[: n_episodes % n_folds] += 1
    folds = []
    start = 0
    for size in fold_sizes:
        test_idx = perm[start : start + size]
        train_idx = np.setdiff1d(perm, test_idx)
        folds.append((np.sort(train_idx), np.sort(test_idx)))
        start += size
    return folds


def subset_episodes(data: dict, idx, has_epistemic: bool, target: str) -> dict:
    idx = list(idx)
    out = {
        "n_episodes": len(idx),
        "T": data["T"],
        "choices": [data["choices"][i] for i in idx],
        "rewards": [data["rewards"][i] for i in idx],
    }
    if target == "prob":
        out["p_arm0"] = [data["p_arm0"][i] for i in idx]
    if has_epistemic:
        out["epistemic0"] = [data["epistemic0"][i] for i in idx]
        out["epistemic1"] = [data["epistemic1"][i] for i in idx]
    return out


def extract_draws(fit, has_phi: bool, target: str):
    alpha = fit.stan_variable("alpha")
    beta_ = fit.stan_variable("beta_")
    phi = fit.stan_variable("phi") if has_phi else None
    sigma = fit.stan_variable("sigma") if target == "prob" else None
    return alpha, beta_, phi, sigma


def build_stan_data(train: dict, test: dict | None, has_epistemic: bool, target: str) -> dict:
    """Build up the stan data block for a given training set and optional held-out test set."""
    out = {
        "n_episodes": train["n_episodes"], "T": train["T"],
        "choices": train["choices"], "rewards": train["rewards"],
    }
    if target == "prob":
        out["p_arm0"] = train["p_arm0"]
    if has_epistemic:
        out["epistemic0"] = train["epistemic0"]
        out["epistemic1"] = train["epistemic1"]

    out["n_episodes_heldout"] = test["n_episodes"] if test is not None else 0
    out["choices_heldout"] = test["choices"] if test is not None else []
    out["rewards_heldout"] = test["rewards"] if test is not None else []
    if target == "prob":
        out["p_arm0_heldout"] = test["p_arm0"] if test is not None else []
    if has_epistemic:
        out["epistemic0_heldout"] = test["epistemic0"] if test is not None else []
        out["epistemic1_heldout"] = test["epistemic1"] if test is not None else []
    return out


def heldout_elpd_from_fit(fit) -> float:
    """extract the expected log predictive density (elpd) from a fitted Stan model."""
    draws = fit.stan_variable("heldout_loglik")  # [S]
    return float(logsumexp(draws) - np.log(len(draws)))


def cell_key(model_key: str, condition: str, gap: str) -> str:
    return f"{model_key}|{condition}|{gap}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["choice", "prob"], required=True,
                    help="'choice' = fit discrete sampled choice (Bernoulli); "
                         "'prob' = fit LLM's continuous output probability (Normal)")
    ap.add_argument("--framing", choices=["reward", "decoupled"], default="reward")
    ap.add_argument("--persona", choices=["neutral", "explorer", "uncertainty_seeking"],
                    default="neutral")
    args = ap.parse_args(argv)
    target, framing, persona = args.target, args.framing, args.persona

    RESULTS_DIR.mkdir(exist_ok=True)
    print(f"[run_cv] target={target} framing={framing} persona={persona}", flush=True)
    print("[run_cv] compiling all 4 Stan models...", flush=True)
    stan_models = {name: cmdstanpy.CmdStanModel(stan_file=str(STAN_DIR / f"{name}_{target}.stan"))
                  for name in COGMODELS}

    persona_suffix = "" if persona == "neutral" else f"_{persona}"
    results_path = RESULTS_DIR / f"cv_results_{target}_{framing}{persona_suffix}.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}

    def save():
        tmp = results_path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(results, indent=1))
        os.replace(tmp, results_path)


    total_cells = len(COGMODELS) * len(CELLS)
    total_fits = total_cells * (N_FOLDS + 1)
    fits_done = 0
    for m in results.values():
        for c in m.values():
            fits_done += len(c["folds"])
            if c.get("full") is not None:
                fits_done += 1
    if fits_done:
        print(f"[run_cv] resuming: {fits_done}/{total_fits} fits already done from a "
              f"previous run", flush=True)

    run_start = time.time()

    def progress_line() -> str:
        elapsed = time.time() - run_start
        pct = 100.0 * fits_done / total_fits
        if fits_done > 0:
            avg = elapsed / fits_done
            remaining = avg * (total_fits - fits_done)
            eta = f"  elapsed={elapsed / 60:.1f}m  avg={avg:.1f}s/fit  est_remaining={remaining / 60:.1f}m"
        else:
            eta = ""
        return f"[{fits_done}/{total_fits} fits, {pct:.1f}%]{eta}"

    done_cells = 0
    for cogmodel in COGMODELS:
        has_phi = cogmodel != "model1_baseline"
        has_epistemic = cogmodel == "model2c_ideal_observer"
        loader = load_cell_with_epistemic if has_epistemic else load_cell_basic

        print(f"[run_cv] ##### starting cognitive model: {cogmodel} #####", flush=True)

        for model_key, condition, gap in CELLS:
            ckey = cell_key(model_key, condition, gap)
            data = loader(model_key, condition, gap, framing=framing, persona=persona)
            folds = make_folds(data["n_episodes"], N_FOLDS, seed=FOLD_SEED)

            results.setdefault(cogmodel, {}).setdefault(ckey, {"folds": {}, "full": None})
            cell_results = results[cogmodel][ckey]

            for fold_idx, (train_idx, test_idx) in enumerate(folds):
                fkey = str(fold_idx)
                if fkey in cell_results["folds"]:
                    continue  # resume: already done
                train_data = subset_episodes(data, train_idx, has_epistemic, target)
                test_data = subset_episodes(data, test_idx, has_epistemic, target)
                stan_data = build_stan_data(train_data, test_data, has_epistemic, target)

                t0 = time.time()
                fit = stan_models[cogmodel].sample(
                    data=stan_data, chains=CHAINS, iter_warmup=ITER_WARMUP,
                    iter_sampling=ITER_SAMPLING, show_progress=False, show_console=False)
                elpd = heldout_elpd_from_fit(fit)
                dt = time.time() - t0

                cell_results["folds"][fkey] = {"elpd": elpd, "fit_time_s": dt}
                save()
                fits_done += 1
                print(f"[run_cv] {cogmodel} {ckey} fold {fold_idx}: elpd={elpd:.2f} "
                      f"({dt:.1f}s)  {progress_line()}", flush=True)

            if cell_results["full"] is None:
                full_stan_data = build_stan_data(data, None, has_epistemic, target)
                t0 = time.time()
                fit = stan_models[cogmodel].sample(
                    data=full_stan_data, chains=CHAINS, iter_warmup=ITER_WARMUP,
                    iter_sampling=ITER_SAMPLING, show_progress=False, show_console=False)
                alpha, beta_, phi, sigma = extract_draws(fit, has_phi, target)
                summary = {
                    "alpha_mean": float(np.mean(alpha)), "alpha_sd": float(np.std(alpha)),
                    "beta_mean": float(np.mean(beta_)), "beta_sd": float(np.std(beta_)),
                }
                if sigma is not None:
                    summary["sigma_mean"] = float(np.mean(sigma))
                    summary["sigma_sd"] = float(np.std(sigma))
                if has_phi:
                    summary["phi_mean"] = float(np.mean(phi))
                    summary["phi_sd"] = float(np.std(phi))
                cell_results["full"] = summary
                save()
                fits_done += 1
                dt = time.time() - t0
                print(f"[run_cv] {cogmodel} {ckey} full-data fit done ({dt:.1f}s)  "
                      f"{progress_line()}", flush=True)

            done_cells += 1
            total_fold_elpd = sum(f["elpd"] for f in cell_results["folds"].values())
            print(f"[run_cv] === {cogmodel} {ckey} DONE ({done_cells}/{total_cells} cells) "
                  f"total_cv_elpd={total_fold_elpd:.2f} === {progress_line()}", flush=True)

    print("[run_cv] all done", flush=True)


if __name__ == "__main__":
    main()
