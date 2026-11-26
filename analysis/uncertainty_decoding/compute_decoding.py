"""Computes layer_sweep R^2

Usage:
    python analysis/uncertainty_decoding/compute_decoding.py [--force]
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

BLOCKWISE_DIR = Path(__file__).resolve().parent.parent.parent / "blockwise"
SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
sys.path.insert(0, str(BLOCKWISE_DIR))
sys.path.insert(0, str(SRC_DIR))

from cmi.probes.linear import layer_sweep
from blockwise_bandit import BlockwiseBanditState
from blockwise_uncertainty import ideal_signals

STATIONARY_DIR = BLOCKWISE_DIR / "data" / "behavioral_stationary"
DECODE_DIR = BLOCKWISE_DIR / "data" / "decodability"
MODEL_INTERNAL_DIR = BLOCKWISE_DIR / "data" / "model_internal"
CACHE_PATH = Path(__file__).resolve().parent / "decoding_cache.pkl"

MODELS = ["gemma-2-9b-it", "qwen2.5-7b-instruct", "qwen2.5-14b-instruct"]
CONDITION = "informed"
N_SHUFFLES = 10


def log(msg, t0):
    print(f"[compute_decoding] {msg}  ({time.time() - t0:.0f}s elapsed)", flush=True)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def compute_part1_data(ARM_PROBS, order):
    """"""
    part1_data = {}
    for model in MODELS:
        d = np.load(STATIONARY_DIR / f"{model}_{CONDITION}.npz")
        logit_diffs = d["logit_diffs"]
        temp = float(d["temp"])
        n_pairs, n_episodes, _ = logit_diffs.shape
        flip = (np.arange(n_episodes) % 2 == 1)
        rows = []
        for pi in order:
            p_a, p_b = ARM_PROBS[pi]
            better_arm = int(p_a < p_b)
            ld = logit_diffs[pi]
            p_arm0 = np.where(flip[:, None], sigmoid(-ld / temp), sigmoid(ld / temp))
            p_better_ep = p_arm0 if better_arm == 0 else 1 - p_arm0
            rows.append({
                "gap": abs(p_a - p_b), "p_a": p_a, "p_b": p_b,
                "mean": p_better_ep.mean(axis=0),
                "se": p_better_ep.std(axis=0, ddof=1) / np.sqrt(n_episodes),
            })
        part1_data[model] = rows
    return part1_data


def decode_with_shuffle_baseline(feats, targets, episode_id, shuffle_rng, n_layers):
    res, shuf = {}, {}
    for target, y in targets.items():
        out = layer_sweep(feats, y, groups=episode_id, n_splits=5)
        res[target] = np.array([out[l]["cv_r2"] for l in range(n_layers)])
        curves = []
        for s in range(N_SHUFFLES):
            y_shuf = shuffle_rng.permutation(y)
            out_shuf = layer_sweep(feats, y_shuf, groups=episode_id, n_splits=5, seed=s)
            curves.append([out_shuf[l]["cv_r2"] for l in range(n_layers)])
        shuf[target] = np.array(curves)
    return res, shuf


def residualize(y, x):
    """y with its linear dependence on x removed (OLS, one predictor + intercept)."""
    slope, intercept = np.polyfit(x, y, deg=1)
    return y - (slope * x + intercept), slope, intercept


def episode_oracle_epistemic(p_a, p_b, choices_ep, revealed_ep, T):
    """Closed-form ideal-Bayesian-observer epistemic uncertainty per arm per trial"""
    state = BlockwiseBanditState(p_a_blocks=np.array([[p_a, p_b]]), block_len=T,
                                 condition="informed", rng=np.random.default_rng(0), a0=1.0, b0=1.0)
    state.history = list(zip(choices_ep.tolist(), revealed_ep.tolist()))
    sig = ideal_signals(state)
    return sig["oracle_epistemic"]


def oracle_epistemic_by_scenario(ARM_PROBS, choices_all, revealed_all, T):
    """[n_pairs, n_episodes, 2, T] oracle epistemic uncertainty, indexed by raw arm (0/1),
    for every scenario/episode in the stationary behavioral data."""
    n_pairs, n_episodes, _ = choices_all.shape
    epi = np.zeros((n_pairs, n_episodes, 2, T))
    for pi, (p_a, p_b) in enumerate(ARM_PROBS):
        for i in range(n_episodes):
            epi[pi, i] = episode_oracle_epistemic(p_a, p_b, choices_all[pi, i], revealed_all[pi, i], T)
    return epi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="ignore any existing cache, recompute everything")
    args = ap.parse_args()

    t0 = time.time()
    cache = {}
    if CACHE_PATH.exists() and not args.force:
        with open(CACHE_PATH, "rb") as f:
            cache = pickle.load(f)
        log(f"resuming from existing cache ({len(cache)} keys already present)", t0)

    def have(*keys):
        return all(k in cache for k in keys)

    _e0 = np.load(STATIONARY_DIR / f"{MODELS[0]}_{CONDITION}.npz")
    ARM_PROBS = cache.get("ARM_PROBS", _e0["arm_probs"].tolist())
    T = cache.get("T", int(_e0["T"]))
    order = cache.get("order", sorted(range(len(ARM_PROBS)), key=lambda i: -abs(ARM_PROBS[i][0] - ARM_PROBS[i][1])))
    log(f"arm_probs={ARM_PROBS}  T={T}", t0)

    part1_data = cache.get("part1_data")
    if part1_data is None:
        part1_data = compute_part1_data(ARM_PROBS, order)
        log("part1_data computed", t0)

    DECODE_MODELS = cache.get("DECODE_MODELS", [m for m in MODELS if (DECODE_DIR / f"{m}_{CONDITION}.npz").exists()])
    log(f"decodability data available for: {DECODE_MODELS}", t0)

    shuffle_rng = np.random.default_rng(0)


    epi_chosen_by_model = cache.get("epi_chosen_by_model", {})
    epi_unchosen_by_model = cache.get("epi_unchosen_by_model", {})
    if have("decode_results", "shuffle_results", "epi_chosen_by_model", "epi_unchosen_by_model"):
        decode_results, shuffle_results = cache["decode_results"], cache["shuffle_results"]
        epi_chosen_by_model, epi_unchosen_by_model = cache["epi_chosen_by_model"], cache["epi_unchosen_by_model"]
        log("Part 3: reused from cache", t0)
    else:
        decode_results, shuffle_results = {}, {}
        for model in DECODE_MODELS:
            d = np.load(DECODE_DIR / f"{model}_{CONDITION}.npz")
            d_stat = np.load(STATIONARY_DIR / f"{model}_{CONDITION}.npz")
            choices_all = d_stat["choices"]      # [n_pairs, n_episodes, T]
            revealed_all = d_stat["revealed"]    # [n_pairs, n_episodes, T]
            n_episodes_stat = choices_all.shape[1]

            epi_oracle = oracle_epistemic_by_scenario(ARM_PROBS, choices_all, revealed_all, T)

            scenario_id = d["scenario_id"]
            episode_id = d["episode_id"]
            trial_idx = d["trial_idx"]
            ep_within = episode_id % n_episodes_stat
            assert np.array_equal(episode_id // n_episodes_stat, scenario_id), \
                f"{model}: episode_id/scenario_id alignment assumption violated (stationary)"

            chosen_arm_row = choices_all[scenario_id, ep_within, trial_idx]
            epi_chosen = epi_oracle[scenario_id, ep_within, chosen_arm_row, trial_idx]
            epi_unchosen = epi_oracle[scenario_id, ep_within, 1 - chosen_arm_row, trial_idx]
            epi_chosen_by_model[model] = epi_chosen
            epi_unchosen_by_model[model] = epi_unchosen

            better_arm_row = np.array([int(ARM_PROBS[pi][0] < ARM_PROBS[pi][1]) for pi in scenario_id])
            frac_chose_better = float((chosen_arm_row == better_arm_row).mean())
            part1_overall = float(np.mean([row["mean"][-5:].mean() for row in part1_data[model]]))
            log(f"{model}: frac_chose_better={frac_chose_better:.3f}  "
               f"part1_P(choose_better)~{part1_overall:.3f} (should be close)", t0)

            feats = d["feats"]
            n_layers = feats.shape[0]
            targets = {"epi_chosen": epi_chosen, "epi_unchosen": epi_unchosen}
            decode_results[model], shuffle_results[model] = decode_with_shuffle_baseline(
                feats, targets, episode_id, shuffle_rng, n_layers)
            log(f"Part 3: {model} done", t0)

    
    if have("part4_data"):
        part4_data = cache["part4_data"]
        log("Part 4: reused from cache", t0)
    else:
        part4_data = {}
        for model in DECODE_MODELS:
            d = np.load(DECODE_DIR / f"{model}_{CONDITION}.npz")
            feats = d["feats"]
            episode_id = d["episode_id"]
            scenario_id = d["scenario_id"]
            n_layers = feats.shape[0]
            rows = []
            for rank, pi in enumerate(order):
                mask = scenario_id == pi
                feats_s = feats[:, mask, :]
                ep_s = episode_id[mask]
                out_better = layer_sweep(feats_s, d["epi_better"][mask], groups=ep_s, n_splits=5)
                out_worse = layer_sweep(feats_s, d["epi_worse"][mask], groups=ep_s, n_splits=5)
                r2_better = np.array([out_better[l]["cv_r2"] for l in range(n_layers)])
                r2_worse = np.array([out_worse[l]["cv_r2"] for l in range(n_layers)])
                rows.append({
                    "gap": part1_data[model][rank]["gap"],
                    "perf": part1_data[model][rank]["mean"][-5:].mean(),
                    "r2_better": r2_better.max(), "layer_better": int(r2_better.argmax()),
                    "r2_worse": r2_worse.max(), "layer_worse": int(r2_worse.argmax()),
                })
            part4_data[model] = rows
            log(f"Part 4: {model} done", t0)


    MODEL_INTERNAL_MODELS = []
    for m in MODELS:
        p = MODEL_INTERNAL_DIR / f"{m}_{CONDITION}_model_internal.npz"
        if p.exists() and bool(np.load(p)["done"].all()):
            MODEL_INTERNAL_MODELS.append(m)
    log(f"model-internal epistemic data (COMPLETE only) available for: {MODEL_INTERNAL_MODELS}", t0)


    model6_chosen_targets = cache.get("model6_chosen_targets", {})
    model6_unchosen_targets = cache.get("model6_unchosen_targets", {})
    for model in MODEL_INTERNAL_MODELS:
        if model not in DECODE_MODELS or model in model6_chosen_targets:
            continue
        dd = np.load(DECODE_DIR / f"{model}_{CONDITION}.npz")
        d_stat = np.load(STATIONARY_DIR / f"{model}_{CONDITION}.npz")
        mi = np.load(MODEL_INTERNAL_DIR / f"{model}_{CONDITION}_model_internal.npz")
        epi = mi["model_epistemic"]  # indexed by raw arm (0/1), unlike the DECODE_DIR
        # cache -- so the chosen arm can be indexed directly, no better/worse detour needed
        n_episodes_model = epi.shape[1]
        scenario_id = dd["scenario_id"]
        episode_id = dd["episode_id"]
        trial_idx = dd["trial_idx"]
        ep_within = episode_id % n_episodes_model
        assert np.array_equal(episode_id // n_episodes_model, scenario_id), \
            f"{model}: episode_id/scenario_id alignment assumption violated"
        chosen_arm_row = d_stat["choices"][scenario_id, ep_within, trial_idx]
        model6_chosen_targets[model] = epi[scenario_id, ep_within, chosen_arm_row, trial_idx]
        model6_unchosen_targets[model] = epi[scenario_id, ep_within, 1 - chosen_arm_row, trial_idx]
        log(f"{model}: 6b/6d targets built (chosen/unchosen)", t0)
    MODEL6_DECODE_MODELS = [m for m in MODEL_INTERNAL_MODELS if m in model6_chosen_targets]
    log(f"model-internal decodability targets: {MODEL6_DECODE_MODELS}", t0)

    decode6_results = cache.get("decode6_results", {})
    shuffle6_results = cache.get("shuffle6_results", {})
    for model in MODEL6_DECODE_MODELS:
        if model in decode6_results:
            continue
        d = np.load(DECODE_DIR / f"{model}_{CONDITION}.npz")
        feats = d["feats"]
        episode_id = d["episode_id"]
        n_layers = feats.shape[0]
        targets = {"model_chosen": model6_chosen_targets[model], "model_unchosen": model6_unchosen_targets[model]}
        decode6_results[model], shuffle6_results[model] = decode_with_shuffle_baseline(
            feats, targets, episode_id, shuffle_rng, n_layers)
        log(f"Part 6b: {model} done", t0)

    # 6d: residual of model_epistemic after removing its linear dependence on oracle_epistemic
    residual6_chosen = cache.get("residual6_chosen", {})
    residual6_unchosen = cache.get("residual6_unchosen", {})
    var_explained = cache.get("var_explained", {})
    for model in MODEL6_DECODE_MODELS:
        if model in residual6_chosen:
            continue
        resid_c, slope_c, intercept_c = residualize(model6_chosen_targets[model], epi_chosen_by_model[model])
        resid_u, slope_u, intercept_u = residualize(model6_unchosen_targets[model], epi_unchosen_by_model[model])
        residual6_chosen[model] = resid_c
        residual6_unchosen[model] = resid_u
        var_explained[model] = {
            "chosen": 1 - resid_c.var() / model6_chosen_targets[model].var(),
            "unchosen": 1 - resid_u.var() / model6_unchosen_targets[model].var(),
            "slope_chosen": slope_c, "intercept_chosen": intercept_c,
            "slope_unchosen": slope_u, "intercept_unchosen": intercept_u,
        }
        log(f"{model}: var_explained_by_oracle chosen={var_explained[model]['chosen']:.3f} "
           f"unchosen={var_explained[model]['unchosen']:.3f}", t0)

    decode6r_results = cache.get("decode6r_results", {})
    shuffle6r_results = cache.get("shuffle6r_results", {})
    for model in MODEL6_DECODE_MODELS:
        if model in decode6r_results:
            continue
        d = np.load(DECODE_DIR / f"{model}_{CONDITION}.npz")
        feats = d["feats"]
        episode_id = d["episode_id"]
        n_layers = feats.shape[0]
        targets = {"model_chosen_resid": residual6_chosen[model], "model_unchosen_resid": residual6_unchosen[model]}
        decode6r_results[model], shuffle6r_results[model] = decode_with_shuffle_baseline(
            feats, targets, episode_id, shuffle_rng, n_layers)
        log(f"Part 6d: {model} done", t0)


    residual_oracle_chosen = cache.get("residual_oracle_chosen", {})
    residual_oracle_unchosen = cache.get("residual_oracle_unchosen", {})
    var_explained_oracle = cache.get("var_explained_oracle", {})
    for model in MODEL6_DECODE_MODELS:
        if model in residual_oracle_chosen:
            continue
        resid_oc, slope_oc, intercept_oc = residualize(epi_chosen_by_model[model], model6_chosen_targets[model])
        resid_ou, slope_ou, intercept_ou = residualize(epi_unchosen_by_model[model], model6_unchosen_targets[model])
        residual_oracle_chosen[model] = resid_oc
        residual_oracle_unchosen[model] = resid_ou
        var_explained_oracle[model] = {
            "chosen": 1 - resid_oc.var() / epi_chosen_by_model[model].var(),
            "unchosen": 1 - resid_ou.var() / epi_unchosen_by_model[model].var(),
            "slope_chosen": slope_oc, "intercept_chosen": intercept_oc,
            "slope_unchosen": slope_ou, "intercept_unchosen": intercept_ou,
        }
        log(f"{model}: var_explained_by_model(oracle target) chosen="
           f"{var_explained_oracle[model]['chosen']:.3f} unchosen={var_explained_oracle[model]['unchosen']:.3f}", t0)

    decode6e_results = cache.get("decode6e_results", {})
    shuffle6e_results = cache.get("shuffle6e_results", {})
    for model in MODEL6_DECODE_MODELS:
        if model in decode6e_results:
            continue
        d = np.load(DECODE_DIR / f"{model}_{CONDITION}.npz")
        feats = d["feats"]
        episode_id = d["episode_id"]
        n_layers = feats.shape[0]
        targets = {"oracle_chosen_resid": residual_oracle_chosen[model],
                  "oracle_unchosen_resid": residual_oracle_unchosen[model]}
        decode6e_results[model], shuffle6e_results[model] = decode_with_shuffle_baseline(
            feats, targets, episode_id, shuffle_rng, n_layers)
        log(f"Part 6e: {model} done", t0)

    cache.update({
        "ARM_PROBS": ARM_PROBS, "T": T, "order": order, "N_SHUFFLES": N_SHUFFLES,
        "part1_data": part1_data,
        "DECODE_MODELS": DECODE_MODELS,
        "epi_chosen_by_model": epi_chosen_by_model, "epi_unchosen_by_model": epi_unchosen_by_model,
        "decode_results": decode_results, "shuffle_results": shuffle_results,
        "part4_data": part4_data,
        "MODEL_INTERNAL_MODELS": MODEL_INTERNAL_MODELS,
        "MODEL6_DECODE_MODELS": MODEL6_DECODE_MODELS,
        "model6_chosen_targets": model6_chosen_targets, "model6_unchosen_targets": model6_unchosen_targets,
        "decode6_results": decode6_results, "shuffle6_results": shuffle6_results,
        "residual6_chosen": residual6_chosen, "residual6_unchosen": residual6_unchosen,
        "var_explained": var_explained,
        "decode6r_results": decode6r_results, "shuffle6r_results": shuffle6r_results,
        "residual_oracle_chosen": residual_oracle_chosen, "residual_oracle_unchosen": residual_oracle_unchosen,
        "var_explained_oracle": var_explained_oracle,
        "decode6e_results": decode6e_results, "shuffle6e_results": shuffle6e_results,
    })
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(cache, f)
    log(f"saved cache to {CACHE_PATH}", t0)


if __name__ == "__main__":
    main()
