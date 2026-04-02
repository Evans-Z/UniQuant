# UniQuant

Minimal scaffold for a Hugging Face-oriented quantization framework.

## Design

The project isolates quantization into independent parts:

- `quantization/config.py`: quantization configuration.
- `quantization/observers.py`: calibration statistics collection.
- `quantization/quantizers.py`: quant/dequant and fake-quant logic.
- `quantization/modules/`: quantized replacements (`Linear`, `Conv1d`, `Conv2d`).
- `quantization/replace_policy.py`: fine-grained replacement rules (name patterns, custom predicates).
- `quantization/replace.py`: recursive module replacement (shared walk with analysis).
- `quantization/analysis.py`: architecture summary — module types, quantizable layers, policy preview.
- `quantization/pipeline.py`: `prepare -> calibrate -> convert`.
- `quantization/hf.py`: Hugging Face loading bridge.
- `quantization/validation.py`: accuracy validation utilities (PPL).

## Quick start

```python
from quantization import QuantConfig, calibrate, load_hf_model, prepare

model = load_hf_model("distilbert-base-uncased")
config = QuantConfig(weight_bits=8, act_bits=8, mode="fake_quant")
model = prepare(model, config)

calibration_batches = []  # add tokenized inputs
model = calibrate(model, calibration_batches)
```

## Fine-grained replacement (name / layer index)

Replacement uses each submodule’s **qualified name** (same style as `named_modules()`, e.g. `model.layers.2.mlp.gate_proj`). Use `ReplacePolicy`:

- **`include_name_patterns`**: fnmatch patterns; if non-empty, only matching modules are candidates.
- **`exclude_name_patterns`**: never replace if the name matches any pattern.
- **`should_replace`**: optional `(qualified_name, module) -> bool` for arbitrary logic (e.g. layer index).

```python
from quantization import QuantConfig, ReplacePolicy, layer_index_from_fqn, prepare

def only_early_layers(fqn, mod):
    idx = layer_index_from_fqn(fqn)
    if idx is None:
        return True
    return idx < 8

policy = ReplacePolicy(
    exclude_name_patterns=("*.lm_head*",),
    should_replace=only_early_layers,
)
model = prepare(model, QuantConfig(), policy=policy)
```

## Architecture analysis (before choosing a policy)

Inspect module type counts and every `Linear` / `Conv1d` / `Conv2d` with qualified name, parameter count, inferred `layer_index`, and whether it would be swapped under a `ReplacePolicy`:

```python
from quantization import ReplacePolicy, print_architecture_analysis
from quantization import load_hf_causal_lm

model = load_hf_causal_lm("gpt2")
print_architecture_analysis(model)  # default policy: all quantizable targets selected

policy = ReplacePolicy(exclude_name_patterns=("*.lm_head*",))
print_architecture_analysis(model, policy=policy)
```

CLI (from repo root, with `transformers` + `torch` installed):

```bash
python3 examples/analyze_model.py gpt2 --causal-lm
python3 examples/analyze_model.py distilbert-base-uncased --exclude-pattern '*lm_head*'
```

## Validate quantization quality

Use perplexity (PPL) for causal language models:

```python
from quantization import evaluate_ppl, load_hf_causal_lm, load_hf_tokenizer

model_name = "gpt2"
tokenizer = load_hf_tokenizer(model_name)
model = load_hf_causal_lm(model_name)
texts = ["hello world", "quantization can reduce model size"]
ppl = evaluate_ppl(model, tokenizer, texts, max_length=128)
print(ppl)
```

For a full FP-vs-quantized comparison, run:

```bash
python3 examples/eval_ppl.py
```

## Next steps

- Add per-channel activation support.
- Add QAT utilities (train/eval hooks).
- Add backend conversion to int kernels.
