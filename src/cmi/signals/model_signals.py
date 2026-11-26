"""Loads a HookedTransformer and surface a A or B for multiple block experiemnt
"""

from __future__ import annotations


def _resolve_device(device: str) -> str:
    """device selection, auto goes first."""
    if device != "auto":
        return device
    from cmi.models import pick_device

    return pick_device()


class ModelSignals:
    """
    """

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        dtype: str = "float32",
        symbols: tuple[str, str] = (" A", " B"),
        feature_frame: str = "post",
        framing: str | None = None,
    ):
        """
        """
        import torch
        from transformer_lens import HookedTransformer

        self.device = _resolve_device(device)
        self.dtype = getattr(torch, dtype)

        if self.dtype in (torch.float16, torch.bfloat16):
            self.model = HookedTransformer.from_pretrained_no_processing(
                model_name, device=self.device, dtype=self.dtype
            )
        else:
            self.model = HookedTransformer.from_pretrained(
                model_name, device=self.device, dtype=self.dtype
            )
        self.model.eval()
        self.symbols = symbols

        self.framing = framing

        if feature_frame not in ("pre", "post"):
            raise ValueError("feature_frame must be 'pre' or 'post'")
        self.feature_frame = feature_frame

        self.tok_ids = []
        for s in symbols:
            ids = self.model.to_tokens(s, prepend_bos=False)[0]
            if ids.shape[0] != 1:
                raise AssertionError(
                    f"symbol {s!r} tokenizes to {ids.shape[0]} tokens, expected 1; "
                    "pick symbols that are single tokens for this model."
                )
            self.tok_ids.append(int(ids[0]))
        self.A_id, self.B_id = self.tok_ids
