#!/usr/bin/env python3
"""Print architecture summary and quantizable modules (for designing ReplacePolicy)."""

from __future__ import annotations

import argparse

import torch

from quantization import (
    ReplacePolicy,
    load_hf_causal_lm,
    load_hf_model,
    print_architecture_analysis,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze HF model for quantization targets.")
    parser.add_argument(
        "model",
        type=str,
        help="Hugging Face model name or path (e.g. gpt2, distilbert-base-uncased)",
    )
    parser.add_argument(
        "--causal-lm",
        action="store_true",
        help="Load with AutoModelForCausalLM (default: AutoModel)",
    )
    parser.add_argument(
        "--include-pattern",
        action="append",
        default=[],
        metavar="GLOB",
        help="fnmatch pattern; if any given, only matching quantizable names are selected (policy preview)",
    )
    parser.add_argument(
        "--exclude-pattern",
        action="append",
        default=[],
        metavar="GLOB",
        help="fnmatch pattern excluded from replacement (policy preview)",
    )
    parser.add_argument(
        "--max-types",
        type=int,
        default=40,
        help="Max distinct module types to print in histogram",
    )
    parser.add_argument(
        "--no-list-quant",
        action="store_true",
        help="Only print histogram and counts, not every quantizable module",
    )
    args = parser.parse_args()

    if args.causal_lm:
        model = load_hf_causal_lm(args.model)
    else:
        model = load_hf_model(args.model)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    policy = ReplacePolicy(
        include_name_patterns=tuple(args.include_pattern),
        exclude_name_patterns=tuple(args.exclude_pattern),
    )

    print_architecture_analysis(
        model,
        policy=policy,
        list_all_quantizable=not args.no_list_quant,
        max_type_counts=args.max_types,
    )


if __name__ == "__main__":
    main()
