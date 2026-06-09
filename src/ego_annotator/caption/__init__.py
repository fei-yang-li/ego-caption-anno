"""Caption providers package.

Importing this package registers all built-in providers (dummy, qwen7b,
qwen32b, gemini) into the registry.
"""

from .base import BaseCaptioner
from .registry import available, build_captioner, register

# Side-effect imports: register built-in providers.
from . import dummy as _dummy  # noqa: F401
from . import qwen_local as _qwen_local  # noqa: F401
from . import gemini_api as _gemini_api  # noqa: F401

__all__ = ["BaseCaptioner", "available", "build_captioner", "register"]
