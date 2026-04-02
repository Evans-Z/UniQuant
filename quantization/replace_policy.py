from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from typing import Callable, Optional

from torch import nn

DEFAULT_SKIP_TYPES: tuple[type[nn.Module], ...] = (
    nn.LayerNorm,
    nn.Embedding,
)


def fqn_join(parent: str, name: str) -> str:
    return f"{parent}.{name}" if parent else name


def matches_name_patterns(qualified_name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(qualified_name, p) for p in patterns)


# Common Hugging Face / PyTorch stack block paths (layer index = transformer depth).
_LAYER_INDEX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\.layers\.(\d+)\."),
    re.compile(r"\.encoder\.layer\.(\d+)\."),
    re.compile(r"\.transformer\.h\.(\d+)\."),
    re.compile(r"\.h\.(\d+)\."),
)


def layer_index_from_fqn(qualified_name: str) -> Optional[int]:
    """
    Best-effort layer depth index from a module's qualified name.

    Covers common layouts: LLaMA/Mistral ``.layers.N.``, BERT ``encoder.layer.N.``,
    GPT-2 ``transformer.h.N`` / ``h.N``. Returns None if no pattern matches.
    """
    for pat in _LAYER_INDEX_PATTERNS:
        m = pat.search(qualified_name)
        if m:
            return int(m.group(1))
    return None


@dataclass
class ReplacePolicy:
    """
    Fine-grained control for which modules are swapped for quantized wrappers.

    Qualified names use dots (e.g. ``model.layers.3.mlp.down_proj``), same as
    ``dict(model.named_modules())`` keys without the empty root.

    - ``skip_types``: never replace or recurse into these (same as before).
    - ``include_name_patterns``: if non-empty, only names matching at least one
      fnmatch pattern (``*``, ``?``) are eligible.
    - ``exclude_name_patterns``: names matching any pattern are never replaced.
    - ``should_replace``: optional ``(qualified_name, module) -> bool``; must
      return True to replace (combined with patterns; exclude wins first).

    Evaluation order: skip_types → exclude patterns → include patterns → should_replace.
    """

    skip_types: tuple[type[nn.Module], ...] = DEFAULT_SKIP_TYPES
    include_name_patterns: tuple[str, ...] = ()
    exclude_name_patterns: tuple[str, ...] = ()
    should_replace: Optional[Callable[[str, nn.Module], bool]] = None

    def allows_replace(self, qualified_name: str, module: nn.Module) -> bool:
        if self.exclude_name_patterns and matches_name_patterns(
            qualified_name, self.exclude_name_patterns
        ):
            return False
        if self.include_name_patterns:
            if not matches_name_patterns(qualified_name, self.include_name_patterns):
                return False
        if self.should_replace is not None and not self.should_replace(qualified_name, module):
            return False
        return True


def default_replace_policy() -> ReplacePolicy:
    return ReplacePolicy()
