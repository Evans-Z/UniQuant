import torch

from quantization import (
    QuantConfig,
    calibrate,
    evaluate_ppl,
    load_hf_causal_lm,
    load_hf_tokenizer,
    prepare,
)


def main() -> None:
    model_name = "gpt2"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = load_hf_tokenizer(model_name)
    fp_model = load_hf_causal_lm(model_name).to(device)

    eval_texts = [
        "Quantization-aware training can preserve model quality.",
        "Perplexity measures how well a language model predicts text.",
        "Replacing linear layers with quantized modules reduces memory usage.",
    ]

    fp_ppl = evaluate_ppl(fp_model, tokenizer, eval_texts, max_length=128, device=device)
    print(f"FP model PPL: {fp_ppl:.4f}")

    q_model = load_hf_causal_lm(model_name).to(device)
    q_model = prepare(q_model, QuantConfig(weight_bits=8, act_bits=8, mode='fake_quant'))

    # In practice use a representative calibration dataset.
    calibration_batches = []
    for text in eval_texts:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        batch = {k: v.to(device) for k, v in batch.items()}
        calibration_batches.append(batch)
    calibrate(q_model, calibration_batches)
    q_ppl = evaluate_ppl(q_model, tokenizer, eval_texts, max_length=128, device=device)
    print(f"Quantized model PPL: {q_ppl:.4f}")
    print(f"Delta PPL: {q_ppl - fp_ppl:.4f}")


if __name__ == "__main__":
    main()
