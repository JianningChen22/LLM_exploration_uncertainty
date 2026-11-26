"""
Activation steering manipulation
"""

from __future__ import annotations

import numpy as np


def compute_residual_std(cell: dict, layer: int) -> float:
    """get the standard deviation of the residual stream per layer as the calibration reference."""
    X = cell["feats"][layer]
    return float(X.std())


def make_multi_steering_hook(direction_c_pairs: list[tuple[np.ndarray, float]], position: int = -1):
    """do more than one steering at a forward pass"""
    import torch

    pairs_t = [(torch.as_tensor(d, dtype=torch.float32), c) for d, c in direction_c_pairs]

    def hook_fn(resid, hook):
        h = resid[:, position, :].float()
        for d, c in pairs_t:
            d = d.to(device=resid.device)
            h = h + c * d
        resid[:, position, :] = h.to(resid.dtype)
        return resid

    return hook_fn


def build_combined_steering_hooks(per_layer_direction_c_pairs: dict, position: int = -1):
    """build the steering hook"""
    return [(f"blocks.{layer}.hook_resid_post", make_multi_steering_hook(pairs, position))
           for layer, pairs in per_layer_direction_c_pairs.items()]
