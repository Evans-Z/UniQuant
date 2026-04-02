from __future__ import annotations

from collections.abc import Iterator

from torch import nn

from .config import QuantConfig
from .modules import QuantConv1d, QuantConv2d, QuantLinear
from .replace_policy import ReplacePolicy, default_replace_policy, fqn_join


def iter_leaf_quantizable_modules(
    module: nn.Module,
    policy: ReplacePolicy | None = None,
    *,
    _parent_fqn: str = "",
) -> Iterator[tuple[nn.Module, str, nn.Module, str]]:
    """
    Walk the tree the same way as ``replace_modules`` (skip ``policy.skip_types`` subtrees).

    Yields ``(parent_module, child_attr_name, child_module, qualified_name)`` for each
    direct child that is ``Linear`` / ``Conv1d`` / ``Conv2d``; recurses into other modules.
    """
    policy = policy if policy is not None else default_replace_policy()
    skip_types = policy.skip_types

    for name, child in list(module.named_children()):
        qualified_name = fqn_join(_parent_fqn, name)

        if isinstance(child, skip_types):
            continue

        if isinstance(child, nn.Linear):
            yield module, name, child, qualified_name
            continue

        if isinstance(child, nn.Conv1d):
            yield module, name, child, qualified_name
            continue

        if isinstance(child, nn.Conv2d):
            yield module, name, child, qualified_name
            continue

        yield from iter_leaf_quantizable_modules(
            child, policy=policy, _parent_fqn=qualified_name
        )


def replace_modules(
    module: nn.Module,
    config: QuantConfig,
    policy: ReplacePolicy | None = None,
) -> nn.Module:
    policy = policy if policy is not None else default_replace_policy()

    for parent, name, child, qualified_name in iter_leaf_quantizable_modules(
        module, policy=policy
    ):
        if not policy.allows_replace(qualified_name, child):
            continue
        if isinstance(child, nn.Linear):
            setattr(parent, name, QuantLinear.from_float(child, config))
        elif isinstance(child, nn.Conv1d):
            setattr(parent, name, QuantConv1d(child, config))
        elif isinstance(child, nn.Conv2d):
            setattr(parent, name, QuantConv2d(child, config))

    return module
