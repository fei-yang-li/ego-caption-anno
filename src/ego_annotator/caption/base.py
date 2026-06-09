"""The single abstraction that makes captioners hot-swappable.

Every backend (local 7B/32B, remote API, or the cascade router itself)
implements `caption(clip, ctx) -> CaptionResult`. The pipeline only ever talks
to this interface, so swapping 7B for 32B or Gemini is a one-line config change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import Clip, Context, CaptionResult


class BaseCaptioner(ABC):
    name: str = "base"

    @abstractmethod
    def caption(self, clip: Clip, ctx: Context) -> CaptionResult:
        """Produce a caption + confidence for a single short clip."""
        raise NotImplementedError

    def close(self) -> None:
        """Release any heavy resources (engines, sessions). Optional."""
        return None
