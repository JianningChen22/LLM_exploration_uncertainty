"""
Mean-ablation of a fitted probe direction, extracting the vector for ablation and steering
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


def fit_ablation_direction(X: np.ndarray, y: np.ndarray, alpha: float = 10.0) -> tuple[np.ndarray, float]:
    """Fits Ridge(X, y) on all rows (not an another decoding, but to get the vector for manipulation)
    """
    fit = Ridge(alpha=alpha).fit(X, y)
    direction = fit.coef_
    norm = np.linalg.norm(direction)
    direction = direction / norm if norm > 0 else direction
    c0 = float((X @ direction).mean())
    return direction, c0


def fit_directions_for_target(cell: dict, target_key: str, layers, alpha: float = 10.0):
    """
    """
    y = cell[target_key]
    directions, c0s = {}, {}
    for layer in layers:
        X = cell["feats"][layer]
        directions[layer], c0s[layer] = fit_ablation_direction(X, y, alpha=alpha)
    return directions, c0s


def make_mean_ablation_hook(direction: np.ndarray, c0: float, position: int = -1):
    """
    """
    import torch

    direction_t = torch.as_tensor(direction, dtype=torch.float32)

    def hook_fn(resid, hook):

        d = direction_t.to(device=resid.device)
        h = resid[:, position, :].float()
        c = (h * d).sum(dim=-1, keepdim=True)
        h_new = h - c * d + c0 * d
        resid[:, position, :] = h_new.to(resid.dtype)
        return resid

    return hook_fn


def build_ablation_hooks(directions_by_layer: dict, c0_by_layer: dict, layers, position: int = -1):
    """build up a hook for the ablatio."""
    return [(f"blocks.{layer}.hook_resid_post",
            make_mean_ablation_hook(directions_by_layer[layer], c0_by_layer[layer], position))
           for layer in layers]


def make_multi_mean_ablation_hook(direction_c0_pairs: list[tuple[np.ndarray, float]], position: int = -1):
    """
    Sequentially fit the probe to get vector by the order of its explanatory power to the variance
    """
    import torch

    pairs_t = [(torch.as_tensor(d, dtype=torch.float32), c0) for d, c0 in direction_c0_pairs]

    def hook_fn(resid, hook):
        h = resid[:, position, :].float()
        for d, c0 in pairs_t:
            d = d.to(device=resid.device)
            c = (h * d).sum(dim=-1, keepdim=True)
            h = h - c * d + c0 * d
        resid[:, position, :] = h.to(resid.dtype)
        return resid

    return hook_fn


def build_combined_ablation_hooks(per_layer_direction_c0_pairs: dict, position: int = -1):
    """
    Runner
    """
    return [(f"blocks.{layer}.hook_resid_post", make_multi_mean_ablation_hook(pairs, position))
           for layer, pairs in per_layer_direction_c0_pairs.items()]
