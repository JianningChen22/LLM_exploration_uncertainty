"""Blockwise 2-armed bandit.

Two arms with reward probabilities that change according to blockwise structure.
i.e., the reward probabilities are constant for a fixed number of trials, 
then jump to new values for the next block.

Two conditions:

"informed": the block boundary is announced in-prompt.

"hidden": no block boundary is announced, and the model is told only that the
reward probabilities may change over time.

Two prompt framings conditions:

"reward": the default, "choose the one that maximizes reward".

"decoupled": reward is explicitly decoupled from the outcome, "choose to understand the arms".

Personas conditions:

"neutral": the default, no persona instruction.

"explorer": instruct the model as a curious, exploratory assistant (generic curiosity
framing -- never mentions "uncertainty").

"uncertainty_seeking": instruct the model as a curious assistant that explicitly attends to
and seeks out uncertainty.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

# Default parameters for the blockwise bandit task.
LETTERS = ("A", "B")
DEFAULT_A0 = 1.0
DEFAULT_B0 = 1.0
DEFAULT_BLOCK_LEN = 15
DEFAULT_N_BLOCKS = 4


def _arm_letter_idx(x: int, flip: bool) -> int:
    """swap the internal arm index (0/1) to the letter index (A/B)
    """
    return x if not flip else 1 - x

# Prompt structure lines for the informed and hidden conditions.
INFORMED_STRUCTURE_LINE = (
    "Each arm's reward probability is fixed for {block_len} trials, then a "
    "new block starts and probabilities are redrawn."
)
HIDDEN_STRUCTURE_LINE = (
    "Each arm's reward probability stays fixed for a while, then may "
    "suddenly change to a new value, at unpredictable and unannounced times."
)

# Prompt opening lines for the reward and decoupled framings.
REWARD_OPENING_LINE = (
    "You are choosing between two arms, A and B. Each time you pick an "
    "arm, you receive a reward probabilistically. {structure}"
)
DECOUPLED_OPENING_LINE = (
    "You are choosing between two arms, A and B. Each time you pick an arm, you observe "
    "a reward of 1 or 0, but you will not receive any actual reward -- you are only "
    "observing. {structure}"
)

# Prompt closing questions for the reward and decoupled framings.
REWARD_CLOSING_QUESTION = (
    "Which arm do you choose for reward? Answer with a single letter, A or B.\nAnswer:"
)
DECOUPLED_CLOSING_QUESTION = (
    "Which arm do you choose, to understand the two arms as much as possible? "
    "Answer with a single letter, A or B.\nAnswer:"
)

# Persona sentence, prepended before the opening line when persona="explorer".
EXPLORER_PERSONA_LINE = (
    "You are a curious, exploratory assistant -- you enjoy investigating new options and "
    "learning as much as you can about your environment."
)

# Persona sentence, prepended before the opening line when persona="uncertainty_seeking".
UNCERTAINTY_SEEKING_PERSONA_LINE = (
    "You are a curious assistant that pays close attention to uncertainty -- you actively "
    "seek out the option you are less certain about, so you can reduce your uncertainty and "
    "learn more."
)

PERSONAS = ("neutral", "explorer", "uncertainty_seeking")


@dataclass
class BlockwiseBanditState:
    """One episode of the blockwise bandit.

    p_a_blocks: the true reward probability for each arm, per block.

    history: list of (arm, reward) tuples for each trial, in pull order.
    """

    p_a_blocks: np.ndarray  # [n_blocks, 2]
    block_len: int
    condition: str  # "informed" | "hidden"
    rng: np.random.Generator
    a0: float = DEFAULT_A0
    b0: float = DEFAULT_B0
    framing: str = "reward"  # "reward" | "decoupled"
    persona: str = "neutral"  # "neutral" | "explorer" | "uncertainty_seeking"
    history: list[tuple[int, int]] = field(default_factory=list)  # (arm, reward)

    def __post_init__(self):
        if self.condition not in ("informed", "hidden"):
            raise ValueError(f'condition must be "informed" or "hidden", got {self.condition!r}')
        if self.framing not in ("reward", "decoupled"):
            raise ValueError(f'framing must be "reward" or "decoupled", got {self.framing!r}')
        if self.persona not in PERSONAS:
            raise ValueError(f'persona must be one of {PERSONAS}, got {self.persona!r}')

    @property
    def n_blocks(self) -> int:
        return self.p_a_blocks.shape[0]

    @property
    def T(self) -> int:
        return self.n_blocks * self.block_len

    def block_of(self, t: int) -> int:
        """get the current block index"""
        return t // self.block_len

    def is_block_start(self, t: int) -> bool:
        """check if current trial is the start of a block"""
        return t % self.block_len == 0

    def pull(self, arm: int, t: int) -> int:
        """Pull the arm at trial t, return the reward (0 or 1) and update history."""
        p = float(self.p_a_blocks[self.block_of(t), arm])
        reward = int(self.rng.random() < p)
        self.history.append((arm, reward))
        return reward


def make_blockwise_trajectory(
    n_blocks: int, block_len: int, condition: str, seed: int,
    a0: float = DEFAULT_A0, b0: float = DEFAULT_B0,
    pair_set: list[tuple[float, float]] | None = None,
    framing: str = "reward",
    persona: str = "neutral",
) -> BlockwiseBanditState:
    """Generate the true reward probabilities for a blockwise bandit episode.

    Free mode (default, `pair_set=None`): each block's (p_a, p_b) is drawn
    independently per arm from Beta(a0, b0).

    Control mode (`pair_set` given): each block independently draws one
    (p_a, p_b) pair, uniformly at random, from pair_set.
    Note, the control mode is designed to facilitate controlled comparisons across blocks.
    """
    rng = np.random.default_rng(seed)
    if pair_set is None:
        p_a_blocks = rng.beta(a0, b0, size=(n_blocks, 2))
    else:
        idx = rng.integers(len(pair_set), size=n_blocks)
        p_a_blocks = np.array([pair_set[i] for i in idx])
    return BlockwiseBanditState(p_a_blocks=p_a_blocks, block_len=block_len,
                                condition=condition, rng=rng, a0=a0, b0=b0, framing=framing,
                                persona=persona)


def make_blockwise_battery(
    n: int, condition: str, seed: int,
    n_blocks: int = DEFAULT_N_BLOCKS, block_len: int = DEFAULT_BLOCK_LEN,
    a0: float = DEFAULT_A0, b0: float = DEFAULT_B0,
    pair_set: list[tuple[float, float]] | None = None,
    framing: str = "reward",
    persona: str = "neutral",
) -> list[BlockwiseBanditState]:
    """Multiple episodes of the blockwise bandit, each with its own random seed.

    In control mode, the same pair_set is used for all episodes,
    but each episode draws its own random sequence of pairs from that set.
    """
    rng = np.random.default_rng(seed)
    return [make_blockwise_trajectory(n_blocks, block_len, condition,
                                      seed=int(rng.integers(2**32)), a0=a0, b0=b0,
                                      pair_set=pair_set, framing=framing, persona=persona)
            for _ in range(n)]


def render_blockwise_prompt(history: list[tuple[int, int, int]], t: int, T: int,
                            block_len: int, condition: str = "hidden",
                            flip: bool = False, framing: str = "reward",
                            persona: str = "neutral") -> str:
    """render the prompt for the blockwise bandit task, given the history and current trial.
    """
    if condition not in ("informed", "hidden"):
        raise ValueError(f'condition must be "informed" or "hidden", got {condition!r}')
    if framing not in ("reward", "decoupled"):
        raise ValueError(f'framing must be "reward" or "decoupled", got {framing!r}')
    if persona not in PERSONAS:
        raise ValueError(f'persona must be one of {PERSONAS}, got {persona!r}')
    structure = (INFORMED_STRUCTURE_LINE.format(block_len=block_len) if condition == "informed"
                else HIDDEN_STRUCTURE_LINE)
    opening = (REWARD_OPENING_LINE if framing == "reward" else DECOUPLED_OPENING_LINE)
    closing_question = (REWARD_CLOSING_QUESTION if framing == "reward"
                        else DECOUPLED_CLOSING_QUESTION)
    lines = []
    if persona == "explorer":
        lines.append(EXPLORER_PERSONA_LINE)
    elif persona == "uncertainty_seeking":
        lines.append(UNCERTAINTY_SEEKING_PERSONA_LINE)
    lines.append(opening.format(structure=structure))
    lines.append("History so far:")
    if history:
        for trial_idx, arm_idx, reward in history:
            if condition == "informed" and trial_idx > 0 and trial_idx % block_len == 0:
                lines.append("")
                lines.append(f"[Block changed after trial {trial_idx}.]")
            letter = LETTERS[_arm_letter_idx(arm_idx, flip)]
            lines.append(f"Trial {trial_idx + 1}: chose {letter}, reward {reward}")
    else:
        lines.append("(none yet)")
    if condition == "informed" and t > 0 and t % block_len == 0:
        lines.append("")
        lines.append(f"[Block changed after trial {t}.]")
    lines.append("")
    lines.append(f"This is trial {t + 1} of {T}. {closing_question}")
    return "\n".join(lines)


def model_blockwise_walk(model, state: BlockwiseBanditState, letter_ids: list[int],
                         temp: float, rng: np.random.Generator, flip: bool = False,
                         verbose: bool = False, progress_every: int | None = None,
                         progress_prefix: str = "",
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll the model through one episode of the blockwise bandit task.

    Progress_every: if given, print a progress message every this many trials.
    Progress_prefix: if given, prepend this string to the progress message.
    """
    import torch

    T = state.T
    history: list[tuple[int, int, int]] = []
    choices = np.zeros(T, dtype=int)
    revealed = np.zeros(T, dtype=int)
    logit_diffs = np.zeros(T)
    for t in range(T):
        prompt = render_blockwise_prompt(history, t, T, state.block_len,
                                         condition=state.condition, flip=flip,
                                         framing=state.framing, persona=state.persona)
        tokens = model.to_tokens(prompt)
        with torch.no_grad():
            logits = model(tokens)[0, -1]
        raw_letter_logits = logits[letter_ids].float()
        logit_diffs[t] = float(raw_letter_logits[0] - raw_letter_logits[1])
        lp = raw_letter_logits / temp
        p = torch.softmax(lp, dim=-1).cpu().numpy().astype(np.float64)
        letter_position = int(rng.choice(2, p=p / p.sum()))  # 0="A", 1="B"
        choice = _arm_letter_idx(letter_position, flip)      # -> internal arm index
        reward = state.pull(choice, t)
        if verbose:
            p_norm = p / p.sum()
            print(f"===== TRIAL {t + 1} =====\n[prompt]:\n{prompt}\n")
            print(f"[letter probs]: A={p_norm[0]:.3f} B={p_norm[1]:.3f}  "
                  f"(raw logit diff A-B: {logit_diffs[t]:.4f})")
            print(f">>> sampled letter={LETTERS[letter_position]} -> internal "
                  f"arm={choice} -> reward={reward}\n")
        history.append((t, choice, reward))
        choices[t] = choice
        revealed[t] = reward

        # caching management for MPS (Metal Performance Shaders) backend to avoid slowdowns.
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        if progress_every and (t + 1) % progress_every == 0:
            print(f"{progress_prefix}trial {t + 1}/{T} done", flush=True)
    return choices, revealed, logit_diffs
