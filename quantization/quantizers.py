from __future__ import annotations

from typing import Optional

import torch


def _qrange(bits: int, symmetric: bool) -> tuple[int, int]:
    if symmetric:
        qmax = (1 << (bits - 1)) - 1
        qmin = -qmax
    else:
        qmin = 0
        qmax = (1 << bits) - 1
    return qmin, qmax


def compute_qparams(
    min_val: torch.Tensor,
    max_val: torch.Tensor,
    bits: int,
    symmetric: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    qmin, qmax = _qrange(bits, symmetric)
    min_val = torch.minimum(min_val, torch.zeros_like(min_val))
    max_val = torch.maximum(max_val, torch.zeros_like(max_val))

    if symmetric:
        max_abs = torch.maximum(min_val.abs(), max_val.abs())
        scale = max_abs / float(qmax)
        scale = torch.clamp(scale, min=eps)
        zero_point = torch.zeros_like(scale)
    else:
        scale = (max_val - min_val) / float(qmax - qmin)
        scale = torch.clamp(scale, min=eps)
        zero_point = qmin - torch.round(min_val / scale)
        zero_point = torch.clamp(zero_point, qmin, qmax)
    return scale, zero_point


def fake_quantize(
    x: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    bits: int,
    symmetric: bool,
    ch_axis: Optional[int] = None,
) -> torch.Tensor:
    qmin, qmax = _qrange(bits, symmetric)
    if ch_axis is not None:
        shape = [1] * x.ndim
        shape[ch_axis] = -1
        scale = scale.view(*shape)
        zero_point = zero_point.view(*shape)
    q = torch.round(x / scale + zero_point)
    q = torch.clamp(q, qmin, qmax)
    return (q - zero_point) * scale
