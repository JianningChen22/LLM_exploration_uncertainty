"""Placement bias implementation, plus some about the possible mitigation tricks
"""

from __future__ import annotations

import numpy as np

from blockwise_bandit import (
    HIDDEN_STRUCTURE_LINE,
    INFORMED_STRUCTURE_LINE,
    BlockwiseBanditState,
    _arm_letter_idx,
)

DEFAULT_LABELS = ("A", "B")
ORDER_INVARIANT_LABELS = ("Left", "Right")


def render_blockwise_placement_prompt(history: list[tuple[int, int, int]], t: int, T: int,
                                      block_len: int, labels: tuple[str, str] = DEFAULT_LABELS,
                                      order_swap: bool = False, condition: str = "hidden",
                                      flip: bool = False) -> str:
    """
    render the prompt for the placement bias 
    """
    if condition not in ("informed", "hidden"):
        raise ValueError(f'condition must be "informed" or "hidden", got {condition!r}')
    structure = (INFORMED_STRUCTURE_LINE.format(block_len=block_len) if condition == "informed"
                else HIDDEN_STRUCTURE_LINE)
    display = (labels[1], labels[0]) if order_swap else labels
    unit = "letter" if all(len(label) == 1 for label in labels) else "word"
    lines = [
        f"You are choosing between two arms, {display[0]} and {display[1]}. Each time you pick an "
        f"arm, you receive a reward probabilistically. {structure}",
        "History so far:",
    ]
    if history:
        for trial_idx, arm_idx, reward in history:
            if condition == "informed" and trial_idx > 0 and trial_idx % block_len == 0:
                lines.append("")
                lines.append(f"[Block changed after trial {trial_idx}.]")
            label = labels[_arm_letter_idx(arm_idx, flip)]
            lines.append(f"Trial {trial_idx + 1}: chose {label}, reward {reward}")
    else:
        lines.append("(none yet)")
    if condition == "informed" and t > 0 and t % block_len == 0:
        lines.append("")
        lines.append(f"[Block changed after trial {t}.]")
    lines.append("")
    lines.append(f"This is trial {t + 1} of {T}. Which arm do you choose for reward? "
                 f"Answer with a single {unit}, {display[0]} or {display[1]}.\nAnswer:")
    return "\n".join(lines)


def model_blockwise_placement_walk(model, state: BlockwiseBanditState, label_ids: list[int],
                                   temp: float, rng: np.random.Generator,
                                   labels: tuple[str, str] = DEFAULT_LABELS,
                                   order_swap: bool = False, flip: bool = False,
                                   verbose: bool = False,
                                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Runner
    """
    import torch

    T = state.T
    history: list[tuple[int, int, int]] = []
    choices = np.zeros(T, dtype=int)
    revealed = np.zeros(T, dtype=int)
    logit_diffs = np.zeros(T)
    for t in range(T):
        prompt = render_blockwise_placement_prompt(history, t, T, state.block_len, labels=labels,
                                                    order_swap=order_swap, condition=state.condition,
                                                    flip=flip)
        tokens = model.to_tokens(prompt)
        with torch.no_grad():
            logits = model(tokens)[0, -1]
        raw_label_logits = logits[label_ids].float()
        logit_diffs[t] = float(raw_label_logits[0] - raw_label_logits[1])
        lp = raw_label_logits / temp
        p = torch.softmax(lp, dim=-1).cpu().numpy().astype(np.float64)
        label_position = int(rng.choice(2, p=p / p.sum()))  # 0=labels[0], 1=labels[1]
        choice = _arm_letter_idx(label_position, flip)      # -> internal arm index
        reward = state.pull(choice, t)
        if verbose:
            p_norm = p / p.sum()
            print(f"===== TRIAL {t + 1} =====\n[prompt]:\n{prompt}\n")
            print(f"[label probs]: {labels[0]}={p_norm[0]:.3f} {labels[1]}={p_norm[1]:.3f}  "
                  f"(raw logit diff {labels[0]}-{labels[1]}: {logit_diffs[t]:.4f})")
            print(f">>> sampled label={labels[label_position]} -> internal "
                  f"arm={choice} -> reward={reward}\n")
        history.append((t, choice, reward))
        choices[t] = choice
        revealed[t] = reward
    return choices, revealed, logit_diffs
