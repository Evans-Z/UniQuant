from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
from torch import nn


@torch.no_grad()
def evaluate_ppl(
    model: nn.Module,
    tokenizer,
    texts: Sequence[str] | Iterable[str],
    max_length: int = 512,
    device: str | torch.device | None = None,
) -> float:
    """
    Compute perplexity for causal language models.

    Notes:
    - Expects model outputs to include `logits`.
    - Uses next-token prediction loss with shifted labels.
    """
    model.eval()
    if device is not None:
        model.to(device)

    total_nll = 0.0
    total_tokens = 0

    for text in texts:
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        if device is not None:
            encoded = {k: v.to(device) for k, v in encoded.items()}

        outputs = model(**encoded)
        if not hasattr(outputs, "logits"):
            raise ValueError("Model output does not contain logits; PPL expects a causal LM.")
        logits = outputs.logits
        input_ids = encoded["input_ids"]

        # Shift for next-token prediction.
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids[..., 1:].contiguous()
        if shift_labels.numel() == 0:
            continue

        loss = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="sum",
        )
        total_nll += loss.item()
        total_tokens += shift_labels.numel()

    if total_tokens == 0:
        raise ValueError("No valid tokens were available for PPL computation.")
    return float(math.exp(total_nll / total_tokens))
