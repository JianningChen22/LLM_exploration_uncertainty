"""Linear probes: ridge (continuous signals) with K-fold CV, layer sweep, and a
generic baseline helper. Returns out-of-fold R^2 and the unit-norm probe direction.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold


def cv_probe(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 10.0,
    n_splits: int = 5,
    seed: int = 0,
    groups: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Cross-validated ridge probe.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = X.shape[0]
    splits = _grouped_splits(n, n_splits, groups, seed)

    oof = np.full(n, np.nan)
    for train_idx, test_idx in splits:
        model = Ridge(alpha=alpha)
        model.fit(X[train_idx], y[train_idx])
        oof[test_idx] = model.predict(X[test_idx])

    cv_r2 = _r2(y, oof)

    full = Ridge(alpha=alpha).fit(X, y)
    direction = full.coef_
    norm = np.linalg.norm(direction)
    direction = direction / norm if norm > 0 else direction
    return cv_r2, direction


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    """compute the coefficient of variance, R^2, as the measure for decodability"""
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    if ss_tot <= 0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _grouped_splits(n: int, n_splits: int, groups: np.ndarray | None, seed: int):
    """
    Generate K-fold train/test dataset.
    """
    if groups is None:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(kf.split(np.arange(n)))
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    folds = np.array_split(uniq, min(n_splits, len(uniq)))
    splits = []
    for fold in folds:
        test_mask = np.isin(groups, fold)
        splits.append((np.where(~test_mask)[0], np.where(test_mask)[0]))
    return splits


def layer_sweep(
    feats: np.ndarray,
    y: np.ndarray,
    alpha: float = 10.0,
    n_splits: int = 5,
    groups: np.ndarray | None = None,
    seed: int = 0,
) -> dict[int, dict]:
    """
    sweep across layers for probing.
    """
    out = {}
    for layer in range(feats.shape[0]):
        r2, direction = cv_probe(feats[layer], y, alpha, n_splits, seed, groups)
        out[layer] = {"cv_r2": r2, "direction": direction}
    return out
