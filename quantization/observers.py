from __future__ import annotations

import torch
from torch import nn


class MinMaxObserver(nn.Module):
    """Tracks running min/max for calibration."""

    def __init__(self, momentum: float = 0.95) -> None:
        super().__init__()
        self.momentum = momentum
        self.register_buffer("min_val", torch.tensor(float("inf")))
        self.register_buffer("max_val", torch.tensor(float("-inf")))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))
        self.enabled = True

    def reset(self) -> None:
        self.min_val.fill_(float("inf"))
        self.max_val.fill_(float("-inf"))
        self.initialized.fill_(False)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.enabled:
            x_detached = x.detach()
            cur_min = torch.amin(x_detached)
            cur_max = torch.amax(x_detached)
            if bool(self.initialized.item()):
                new_min = self.min_val * self.momentum + cur_min * (1.0 - self.momentum)
                new_max = self.max_val * self.momentum + cur_max * (1.0 - self.momentum)
                self.min_val.copy_(new_min)
                self.max_val.copy_(new_max)
            else:
                self.min_val.copy_(cur_min)
                self.max_val.copy_(cur_max)
                self.initialized.fill_(True)
        return x
