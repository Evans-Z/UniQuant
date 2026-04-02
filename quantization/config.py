from dataclasses import dataclass
from typing import Literal


@dataclass
class QuantConfig:
    """Configuration shared by observers/quantizers/modules."""

    weight_bits: int = 8
    act_bits: int = 8
    symmetric: bool = True
    weight_per_channel: bool = True
    act_per_channel: bool = False
    calibration_momentum: float = 0.95
    eps: float = 1e-8
    mode: Literal["float", "fake_quant"] = "fake_quant"
