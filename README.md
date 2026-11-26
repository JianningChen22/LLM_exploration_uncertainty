# Language Models Montior But Aviod Epistemic Uncertainty Mediated by Instruction

The code for reproduce the result in the paper "Language Models Montior But Aviod Epistemic Uncertainty Mediated by Instruction"

## layout

```
src/cmi/              shared library (model wrapper, probes, ideal-observer helpers)
blockwise/             task env + experiment scripts
blockwise/cogmodel/    Stan cognitive-model fitting
blockwise/experiments/ all experiment scripts
analysis/            figure notebooks
```

Run everything from the repo root with `.venv/bin/python`.

## Setup

```bash
pip install -e ".[model,cogmodel,notebook,dev]"
```

`model` pulls in `torch`/`transformer_lens`.
`cogmodel` pulls in `cmdstanpy`/`arviz` (needed only for `cogmodel/run_cv.py`;`cmdstanpy` additionally needs`python -m cmdstanpy.install_cmdstan`).

## Pipeline

### 1. Non-stationary behavioral experiment

2-armed Bernoulli bandit as the stationary task, but reward probabilities change blockwise. Three gap conditions per call: large `(0.9,0.1)`, middle `(0.8,0.2)`, small`(0.7,0.3)` (each paired with flipped reward settings and a null `(0.5,0.5)` block).

```bash
.venv/bin/python blockwise/experiments/behavioral_nonstationary_control_experiment.py \
    --model qwen2.5-14b-instruct --condition informed --n-episodes 20
```

Independent prompt manipulations: `--condition {informed,hidden}`, `--framing {reward,decoupled}`, `--persona {neutral,explorer}`. Writes `data/behavioral_nonstationary_control/<model>_<condition>...npz`.

### 2. Cognitive modeling (`cogmodel/`)

Stan fits of four cognitive models listed in the paper

```bash
.venv/bin/python blockwise/cogmodel/run_cv.py --target choice --framing reward
```

Writes `cogmodel/results/cv_results_<target>_<framing>.json` (per-fold ELPD + posterior means/sds). Pre-computed results for all 8 (target, framing/persona).

### 3. Decodability dataset extraction

Replays the exact choice/reward sequence from step 1 to cache residual-stream activations at each trial's decision point, paired with: the closed-form ideal-Bayesian epistemic-uncertainty target (`blockwise_uncertainty.py`) and the cogmodel Q-value trajectory (`cogmodel_signals.py`, using step 2's fitted parameters).

```bash
.venv/bin/python blockwise/experiments/blockwise_decodability_nonstationary_experiment.py \
    --model qwen2.5-14b-instruct --condition informed
```

Writes `data/decodability_nonstationary/<model>_<condition>/gap_<gap>_ep<N>.npz` (`feats[layer, trial, d_model]`, `epi_arm0`/`epi_arm1`, `Q_arm0`/`Q_arm1`). Loaded by every downstream script via `decodability_nonstationary_loader.py`.

### 4. Layer-sweep decodability

```bash
.venv/bin/python blockwise/experiments/decode_nonstationary.py
```

CV-ridge probe R² per layer for each target, against a shuffled baseline.

### 5. Causal ablation & steering

- `fit_ablation_directions.py` : fits a Ridge direction per (model, gap, target, layer), restricted to layers where real R² > 0 and > the shuffled-null max; writes `data/ablation_directions.npz`.
- `run_ablation_experiment_zero.py`, `run_ablation_experiment_combined_zero.py` : zero-ablates a target's (or combined targets') direction at the decision-time position, measures % change in a uncertainty-preference metric.
- `run_steering_experiment.py`, `run_steering_down_qchosen_experiment.py` : additive steering up or down, at several `K`.
- `compute_decoding_behavior_link.py`: result aggregation.

## Bias controls

### Placement bias

Controls for order/position effects in how options are presented in the prompt (`blockwise_placement_bias.py`, `placement_bias_experiment.py`).

### Estimation bias

Controls for systematic bias in the model's self-reported predictive probability (`estimation_bias_experiment.py`, reusing `real_predictive_fn.py`).
