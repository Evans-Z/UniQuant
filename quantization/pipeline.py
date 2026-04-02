from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn

from .config import QuantConfig
from .modules.base import QuantMixin
from .replace import replace_modules
from .replace_policy import ReplacePolicy, default_replace_policy


def _iter_quant_modules(model: nn.Module) -> Iterable[QuantMixin]:
    for m in model.modules():
        if isinstance(m, QuantMixin):
            yield m


def prepare(
    model: nn.Module,
    config: QuantConfig,
    policy: ReplacePolicy | None = None,
) -> nn.Module:
    policy = policy if policy is not None else default_replace_policy()
    model = replace_modules(model, config=config, policy=policy)
    for qm in _iter_quant_modules(model):
        qm.set_mode(config.mode)
        qm.enable_calibration(False)
    return model


@torch.no_grad()
def calibrate(
    model: nn.Module,
    calibration_data: Iterable[Any],
    forward_fn: Callable[[nn.Module, Any], Any] | None = None,
) -> nn.Module:
    model.eval()
    for qm in _iter_quant_modules(model):
        qm.enable_calibration(True)
    for batch in calibration_data:
        if forward_fn is not None:
            forward_fn(model, batch)
        elif isinstance(batch, dict):
            model(**batch)
        elif isinstance(batch, (tuple, list)):
            model(*batch)
        else:
            model(batch)
    for qm in _iter_quant_modules(model):
        qm.enable_calibration(False)
    return model


def convert(model: nn.Module) -> nn.Module:
    for qm in _iter_quant_modules(model):
        qm.enable_calibration(False)
    return model
