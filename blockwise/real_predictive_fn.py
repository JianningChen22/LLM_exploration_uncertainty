"""
Real-model predictive probability probing. 
"""

from __future__ import annotations

from collections.abc import Sequence

DEFAULT_SYMBOLS = ("1", "0")
DEFAULT_FRAMING = (
    "You are observing outcomes from repeatedly pulling one arm of a "
    "multi-armed bandit. Each pull either gives a reward (outcome 1) or "
    "gives no reward (outcome 0), according to a fixed but unknown "
    "probability. Below is the sequence of outcomes observed so far for "
    "this arm. Read the sequence and predict the probability that the next "
    "pull gives a reward (outcome 1).\nSequence:"
)


def real_predictive_fn(model, A_id: int, B_id: int, symbols: tuple[str, str],
                       history: Sequence[int], framing: str = DEFAULT_FRAMING,
                       flip: bool = False) -> float:
    """
    Computes the model's predicted probability of the next outcome being 1,
    given the observation.
    """
    import torch

    sym_for_1, sym_for_0 = (symbols[1], symbols[0]) if flip else (symbols[0], symbols[1])
    id_for_1, id_for_0 = (B_id, A_id) if flip else (A_id, B_id)

    sym_str = "".join(sym_for_1 if h == 1 else sym_for_0 for h in history)
    prompt = framing + sym_str
    tokens = model.to_tokens(prompt)
    with torch.no_grad():
        logits = model(tokens)
    last_logits = logits[0, -1]
    two = last_logits[[id_for_1, id_for_0]]
    return float(torch.softmax(two.float(), dim=-1)[0].item())
