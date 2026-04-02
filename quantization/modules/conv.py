from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..config import QuantConfig
from .base import QuantMixin


class QuantConv1d(QuantMixin):
    def __init__(self, module: nn.Conv1d, config: QuantConfig) -> None:
        super().__init__(config=config)
        self.conv = nn.Conv1d(
            in_channels=module.in_channels,
            out_channels=module.out_channels,
            kernel_size=module.kernel_size,
            stride=module.stride,
            padding=module.padding,
            dilation=module.dilation,
            groups=module.groups,
            bias=module.bias is not None,
            padding_mode=module.padding_mode,
        )
        self.conv.weight = nn.Parameter(module.weight.detach().clone())
        if module.bias is not None:
            self.conv.bias = nn.Parameter(module.bias.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.quantize_activation(x)
        ch_axis = 0 if self.config.weight_per_channel else None
        w_q = self.quantize_weight(self.conv.weight, ch_axis=ch_axis)
        return F.conv1d(
            x_q,
            w_q,
            self.conv.bias,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )


class QuantConv2d(QuantMixin):
    def __init__(self, module: nn.Conv2d, config: QuantConfig) -> None:
        super().__init__(config=config)
        self.conv = nn.Conv2d(
            in_channels=module.in_channels,
            out_channels=module.out_channels,
            kernel_size=module.kernel_size,
            stride=module.stride,
            padding=module.padding,
            dilation=module.dilation,
            groups=module.groups,
            bias=module.bias is not None,
            padding_mode=module.padding_mode,
        )
        self.conv.weight = nn.Parameter(module.weight.detach().clone())
        if module.bias is not None:
            self.conv.bias = nn.Parameter(module.bias.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.quantize_activation(x)
        ch_axis = 0 if self.config.weight_per_channel else None
        w_q = self.quantize_weight(self.conv.weight, ch_axis=ch_axis)
        return F.conv2d(
            x_q,
            w_q,
            self.conv.bias,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
