from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import IO, Iterator

from torch import nn

from .replace_policy import ReplacePolicy, default_replace_policy, layer_index_from_fqn
from .replace import iter_leaf_quantizable_modules


QUANTIZABLE_TYPES: tuple[type[nn.Module], ...] = (nn.Linear, nn.Conv1d, nn.Conv2d)


def iter_quantization_targets(
    model: nn.Module,
    policy: ReplacePolicy | None = None,
) -> Iterator[tuple[str, nn.Module]]:
    """
    Yield ``(qualified_name, module)`` for modules that ``prepare()`` would swap
    under the given policy (same traversal and rules as ``replace_modules``).
    """
    policy = policy if policy is not None else default_replace_policy()
    for _parent, _name, child, qualified_name in iter_leaf_quantizable_modules(
        model, policy=policy
    ):
        if policy.allows_replace(qualified_name, child):
            yield qualified_name, child


@dataclass
class QuantizableModuleInfo:
    qualified_name: str
    kind: str
    num_parameters: int
    layer_index: int | None
    """Parsed block index when the name matches a known transformer layout."""
    selected: bool
    """True if this module would be replaced under the policy used for analysis."""


@dataclass
class ArchitectureReport:
    """Summary of module types and quantizable layers for policy design."""

    type_counts: dict[str, int]
    quantizable: list[QuantizableModuleInfo] = field(default_factory=list)

    @property
    def selected_count(self) -> int:
        return sum(1 for q in self.quantizable if q.selected)

    @property
    def quantizable_count(self) -> int:
        return len(self.quantizable)


def analyze_architecture(
    model: nn.Module,
    policy: ReplacePolicy | None = None,
) -> ArchitectureReport:
    """
    Build type histograms and a per-layer list of Linear / Conv1d / Conv2d modules.

    ``selected`` on each row reflects ``iter_quantization_targets`` for the same policy.
    """
    policy = policy if policy is not None else default_replace_policy()
    selected: set[str] = {fqn for fqn, _ in iter_quantization_targets(model, policy)}

    type_counts: Counter[str] = Counter()
    quantizable: list[QuantizableModuleInfo] = []

    for name, mod in model.named_modules():
        if not name:
            continue
        type_counts[type(mod).__name__] += 1
        if isinstance(mod, QUANTIZABLE_TYPES):
            npar = sum(p.numel() for p in mod.parameters(recurse=False))
            quantizable.append(
                QuantizableModuleInfo(
                    qualified_name=name,
                    kind=type(mod).__name__,
                    num_parameters=npar,
                    layer_index=layer_index_from_fqn(name),
                    selected=name in selected,
                )
            )

    return ArchitectureReport(
        type_counts=dict(sorted(type_counts.items(), key=lambda x: (-x[1], x[0]))),
        quantizable=sorted(quantizable, key=lambda q: q.qualified_name),
    )


def format_architecture_report(
    report: ArchitectureReport,
    *,
    list_all_quantizable: bool = True,
    max_type_counts: int = 40,
) -> str:
    lines: list[str] = []
    lines.append("=== Module type counts (all named submodules) ===")
    for i, (cls_name, cnt) in enumerate(report.type_counts.items()):
        if i >= max_type_counts:
            lines.append(f"... ({len(report.type_counts) - max_type_counts} more types)")
            break
        lines.append(f"  {cnt:6d}  {cls_name}")
    lines.append("")
    lines.append(
        f"=== Quantizable (Linear / Conv1d / Conv2d): "
        f"{report.quantizable_count} total, {report.selected_count} selected under policy ==="
    )
    if list_all_quantizable:
        for q in report.quantizable:
            idx = "" if q.layer_index is None else f" layer={q.layer_index}"
            sel = "Y" if q.selected else "N"
            lines.append(
                f"  [{sel}] {q.kind:8s}  params={q.num_parameters:10d}{idx}  {q.qualified_name}"
            )
    return "\n".join(lines)


def print_architecture_analysis(
    model: nn.Module,
    policy: ReplacePolicy | None = None,
    *,
    file: IO[str] | None = None,
    list_all_quantizable: bool = True,
    max_type_counts: int = 40,
) -> ArchitectureReport:
    file = file or sys.stdout
    report = analyze_architecture(model, policy=policy)
    print(
        format_architecture_report(
            report,
            list_all_quantizable=list_all_quantizable,
            max_type_counts=max_type_counts,
        ),
        file=file,
    )
    return report
