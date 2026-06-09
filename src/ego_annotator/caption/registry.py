"""Provider registry + factory — the hot-swap mechanism.

Providers register themselves with `@register("name")`; the pipeline builds one
by name from config. Built-ins are loaded in `caption/__init__.py` so importing
the package populates the registry.
"""

from __future__ import annotations

from typing import Any, Callable, Type

from .base import BaseCaptioner

_REGISTRY: dict[str, Type[BaseCaptioner]] = {}


def register(name: str) -> Callable[[Type[BaseCaptioner]], Type[BaseCaptioner]]:
    def deco(cls: Type[BaseCaptioner]) -> Type[BaseCaptioner]:
        if name in _REGISTRY:
            raise ValueError(f"Captioner '{name}' already registered")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def available() -> list[str]:
    return sorted(_REGISTRY)


def build_captioner(name: str, **kwargs: Any) -> BaseCaptioner:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown captioner '{name}'. Available: {available()}")
    return _REGISTRY[name](**kwargs)
