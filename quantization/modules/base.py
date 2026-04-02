from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from ..config import QuantConfig
from ..observers import MinMaxObserver
from ..quantizers import compute_qparams, fake_quantize


class QuantMixin(nn.Module):
    """Shared quant behavior for wrapped modules."""

    def __init__(self, config: QuantConfig) -> None:
        super().__init__()
        self.config = config
        self.weight_observer = MinMaxObserver(momentum=config.calibration_momentum)
        self.act_observer = MinMaxObserver(momentum=config.calibration_momentum)
        self.calibration_enabled = False

    def enable_calibration(self, enabled: bool = True) -> None:
        self.calibration_enabled = enabled
        self.weight_observer.set_enabled(enabled)
        self.act_observer.set_enabled(enabled)

    def set_mode(self, mode: str) -> None:
        if mode not in {"float", "fake_quant"}:
            raise ValueError(f"Unsupported mode: {mode}")
        self.config.mode = mode

    def quantize_weight(
        self,
        weight: torch.Tensor,
        ch_axis: Optional[int] = None,
    ) -> torch.Tensor:
        if self.config.mode == "float":
            return weight
        w_min = torch.amin(weight.detach(), dim=tuple(i for i in range(weight.ndim) if i != ch_axis)) if ch_axis is not None else torch.amin(weight.detach())
        w_max = torch.amax(weight.detach(), dim=tuple(i for i in range(weight.ndim) if i != ch_axis)) if ch_axis is not None else torch.amax(weight.detach())
        scale, zp = compute_qparams(
            w_min,
            w_max,
            bits=self.config.weight_bits,
            symmetric=self.config.symmetric,
            eps=self.config.eps,
        )
        return fake_quantize(
            weight,
            scale=scale,
            zero_point=zp,
            bits=self.config.weight_bits,
            symmetric=self.config.symmetric,
            ch_axis=ch_axis,
        )

    def quantize_activation(self, x: torch.Tensor) -> torch.Tensor:
        if self.calibration_enabled:
            self.act_observer(x)
        if self.config.mode == "float":
            return x
        if not bool(self.act_observer.initialized.item()):
            return x
        scale, zp = compute_qparams(
            self.act_observer.min_val,
            self.act_observer.max_val,
            bits=self.config.act_bits,
            symmetric=self.config.symmetric,
            eps=self.config.eps,
        )
        return fake_quantize(
            x,
            scale=scale,
            zero_point=zp,
            bits=self.config.act_bits,
            symmetric=self.config.symmetric,
            ch_axis=None,
        )
