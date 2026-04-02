from __future__ import annotations

from typing import Any


def load_hf_model(model_name_or_path: str, **kwargs: Any):
    """
    Lightweight HF loader wrapper.

    Keeps Hugging Face dependency isolated to this integration layer.
    """
    try:
        from transformers import AutoModel
    except ImportError as exc:
        raise ImportError(
            "transformers is required for load_hf_model(). "
            "Install with: pip install transformers"
        ) from exc
    return AutoModel.from_pretrained(model_name_or_path, **kwargs)


def load_hf_causal_lm(model_name_or_path: str, **kwargs: Any):
    """Load a Hugging Face causal LM model."""
    try:
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise ImportError(
            "transformers is required for load_hf_causal_lm(). "
            "Install with: pip install transformers"
        ) from exc
    return AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs)


def load_hf_tokenizer(model_name_or_path: str, **kwargs: Any):
    """Load a Hugging Face tokenizer."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "transformers is required for load_hf_tokenizer(). "
            "Install with: pip install transformers"
        ) from exc
    return AutoTokenizer.from_pretrained(model_name_or_path, **kwargs)
