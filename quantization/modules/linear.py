from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..config import QuantConfig
from .base import QuantMixin


class QuantLinear(QuantMixin):
    def __init__(self, in_features: int, out_features: int, bias: bool, config: QuantConfig) -> None:
        super().__init__(config=config)
        self.linear = nn.Linear(in_features=in_features, out_features=out_features, bias=bias)

    @classmethod
    def from_float(cls, module: nn.Linear, config: QuantConfig) -> "QuantLinear":
        qmod = cls(
            in_features=module.in_features,
            out_features=module.out_features,
            bias=module.bias is not None,
            config=config,
        )
        qmod.linear.weight = nn.Parameter(module.weight.detach().clone())
        if module.bias is not None:
            qmod.linear.bias = nn.Parameter(module.bias.detach().clone())
        return qmod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.quantize_activation(x)
        ch_axis = 0 if self.config.weight_per_channel else None
        w_q = self.quantize_weight(self.linear.weight, ch_axis=ch_axis)
        return F.linear(x_q, w_q, self.linear.bias)
