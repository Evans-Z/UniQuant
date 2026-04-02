import torch

from quantization import QuantConfig, calibrate, load_hf_model, prepare


def main() -> None:
    model = load_hf_model("distilbert-base-uncased")
    cfg = QuantConfig(weight_bits=8, act_bits=8, mode="fake_quant")
    model = prepare(model, cfg)

    # Dummy calibration for structure validation.
    calibration_data = [
        {
            "input_ids": torch.randint(0, 1000, (1, 16)),
            "attention_mask": torch.ones((1, 16), dtype=torch.long),
        }
        for _ in range(4)
    ]
    calibrate(model, calibration_data)

    with torch.no_grad():
        out = model(**calibration_data[0])
    print(type(out))


if __name__ == "__main__":
    main()
