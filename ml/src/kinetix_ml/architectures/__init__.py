"""Pluggable model architectures for the Kinetix hillclimb.

Every architecture registers itself via `@register_architecture("name")` and takes raw `[B, 9, 128]`
canonical wrist-IMU tensors, returning `EncoderOutput(class_logits, embedding, active_prob)` from
`forward()` and `(class_logits, embedding, active_logit)` from `logits()`.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path
from typing import Any

from torch import nn

ARCHITECTURES: dict[str, type[nn.Module]] = {}
_DISCOVERED = False


def register_architecture(name: str):
    def decorator(cls: type[nn.Module]) -> type[nn.Module]:
        ARCHITECTURES[name] = cls
        return cls

    return decorator


def discover_architectures() -> None:
    global _DISCOVERED
    if _DISCOVERED:
        return
    _DISCOVERED = True
    pkg_dir = Path(__file__).resolve().parent
    for info in pkgutil.iter_modules([str(pkg_dir)]):
        if not info.name.startswith("_"):
            importlib.import_module(f"{__name__}.{info.name}")


def build_architecture(name: str = "tcn_v1", **kwargs: Any) -> nn.Module:
    from ..model import ExerciseEncoder

    if name == "tcn_v1":
        return ExerciseEncoder(**kwargs)
    discover_architectures()
    if name not in ARCHITECTURES:
        # Try importing module of same name in case it was added after first discovery
        try:
            importlib.import_module(f"{__name__}.{name}")
        except ModuleNotFoundError:
            pass
    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {name!r}. Registered: {sorted(['tcn_v1', *ARCHITECTURES])}")
    return ARCHITECTURES[name](**kwargs)
