"""
A replay helper to get the LLM's feature from the experiment log.
"""

from __future__ import annotations

import numpy as np

from blockwise_bandit import render_blockwise_prompt


def extract_blockwise_replay_feats(model, choices_ep, revealed_ep, T, block_len,
                                   condition, flip=False, verbose=False,
                                   framing="reward", persona="neutral"):
    """Reply the actual experiment events, get the blockwise features (resid_post) for each trial.
    """
    import torch

    history: list[tuple[int, int, int]] = []
    n_layers = model.cfg.n_layers
    feats = np.zeros((n_layers, T, model.cfg.d_model), dtype=np.float32)

    for t in range(T):
        prompt = render_blockwise_prompt(history, t, T, block_len, condition=condition, flip=flip,
                                         framing=framing, persona=persona)
        tokens = model.to_tokens(prompt)
        with torch.no_grad():
            logits, cache = model.run_with_cache(tokens, names_filter=lambda n: n.endswith("hook_resid_post"))
        for layer in range(n_layers):
            feats[layer, t] = cache["resid_post", layer][0, -1].float().cpu().numpy()

        choice = int(choices_ep[t])
        reward = int(revealed_ep[t])
        history.append((t, choice, reward))

        del cache, logits, tokens
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        if verbose:
            print(f"[decodability]     trial {t + 1}/{T}", flush=True)

    return feats
